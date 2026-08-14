"""Raster DeepIST datasets: inode-efficient HDF5 plus legacy PNG compatibility."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class DeepISTPNGTrips(Dataset):
    """Legacy reader for train.txt/val.txt + images/*.png datasets."""

    def __init__(
        self,
        index_path: Path,
        images_dir: Path,
        max_len: int,
        disable_speed: bool = True,
        image_cache_items: int = 256,
    ):
        self.images_dir = Path(images_dir)
        self.max_len = int(max_len)
        self.disable_speed = bool(disable_speed)
        self.image_cache_items = max(0, int(image_cache_items))
        self._image_cache = OrderedDict()
        self.rows = []
        with Path(index_path).open(encoding="utf-8") as handle:
            for line in handle:
                filenames, sub_times, total_time = line.split()
                self.rows.append(
                    (filenames.split(","), [float(v) for v in sub_times.split(",")], float(total_time))
                )

    def __len__(self) -> int:
        return len(self.rows)

    def _load_chw_u8(self, filename: str) -> np.ndarray:
        if filename in self._image_cache:
            arr = self._image_cache.pop(filename)
            self._image_cache[filename] = arr
            return arr
        with Image.open(self.images_dir / filename) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8).transpose(2, 0, 1).copy()
        if self.image_cache_items > 0:
            self._image_cache[filename] = arr
            while len(self._image_cache) > self.image_cache_items:
                self._image_cache.popitem(last=False)
        return arr

    def __getitem__(self, index: int):
        filenames, sub_times, total_time = self.rows[index]
        length = min(len(filenames), self.max_len)
        images = torch.zeros(self.max_len, 3, 100, 100, dtype=torch.uint8)
        for step, filename in enumerate(filenames[:length]):
            images[step] = torch.from_numpy(self._load_chw_u8(filename))
        if self.disable_speed:
            images[:, 1].zero_()
        targets = torch.zeros(self.max_len, dtype=torch.float32)
        targets[:length] = torch.tensor(sub_times[:length], dtype=torch.float32)
        return images, length, targets, torch.tensor(total_time, dtype=torch.float32)


class DeepISTHDF5Trips(Dataset):
    """Random-access reader for the compact train.h5/val.h5/test.h5 format.

    New datasets store only two uint8 channels per frame:
      channel 0 = R/path geometry
      channel 1 = B/raster map context
    The old speed channel is reconstructed as exact zeros in CPU memory and is never
    stored on disk, so it cannot leak target-derived speed information.
    """

    def __init__(self, path: Path, max_len: int, disable_speed: bool = True, hdf5_cache_mb: int = 32):
        self.path = Path(path)
        self.max_len = int(max_len)
        self.disable_speed = bool(disable_speed)
        self.hdf5_cache_mb = max(1, int(hdf5_cache_mb))
        if not self.path.exists():
            raise FileNotFoundError(self.path)

        with h5py.File(self.path, "r") as h5:
            required = {"frames", "sub_times", "sample_offsets", "path_times"}
            missing = sorted(required.difference(h5.keys()))
            if missing:
                raise ValueError(f"Invalid DeepIST HDF5 {self.path}: missing datasets {missing}")
            self.image_size = int(h5.attrs.get("image_size", 100))
            self.channels = int(h5.attrs.get("channels", h5["frames"].shape[-1]))
            self.channel_layout = str(h5.attrs.get("channel_layout", "RGB" if self.channels == 3 else "RB"))
            self.offsets = np.asarray(h5["sample_offsets"], dtype=np.int64)
            self.path_times_cache = np.asarray(h5["path_times"], dtype=np.float32)
            self.lengths_cache = np.diff(self.offsets).astype(np.int64, copy=False)

        if self.image_size != 100:
            raise ValueError(f"DeepIST model expects 100x100 frames, got {self.image_size} in {self.path}")
        if self.channels not in (2, 3):
            raise ValueError(f"Expected 2-channel RB or 3-channel RGB HDF5 frames, got {self.channels}")
        if len(self.offsets) != len(self.path_times_cache) + 1:
            raise ValueError("sample_offsets/path_times length mismatch")
        if not self.disable_speed and self.channels == 2:
            raise ValueError(
                "This HDF5 dataset intentionally does not store the speed channel. "
                "Keep dataset.disable_speed_channel=true."
            )
        self._h5: Optional[h5py.File] = None

    def __len__(self) -> int:
        return int(self.path_times_cache.shape[0])

    def _file(self) -> h5py.File:
        # DataLoader workers must never inherit/share one live h5py handle.
        if self._h5 is None:
            self._h5 = h5py.File(
                self.path, "r", swmr=True,
                rdcc_nbytes=self.hdf5_cache_mb * 1024 * 1024,
                rdcc_nslots=10007,
            )
        return self._h5

    def __getitem__(self, index: int):
        start = int(self.offsets[index])
        stored_end = int(self.offsets[index + 1])
        length = min(stored_end - start, self.max_len)
        if length <= 0:
            raise ValueError(f"Trip {index} in {self.path} has no frames")

        h5 = self._file()
        frames = np.asarray(h5["frames"][start:start + length], dtype=np.uint8)
        sub_times = np.asarray(h5["sub_times"][start:start + length], dtype=np.float32)

        # Model-facing layout remains exactly [T,3,100,100].
        images = torch.zeros(self.max_len, 3, self.image_size, self.image_size, dtype=torch.uint8)
        chw = torch.from_numpy(frames).permute(0, 3, 1, 2)
        if self.channels == 2:
            images[:length, 0] = chw[:, 0]  # R/path
            images[:length, 2] = chw[:, 1]  # B/map
        else:
            images[:length] = chw
            if self.disable_speed:
                images[:, 1].zero_()

        targets = torch.zeros(self.max_len, dtype=torch.float32)
        targets[:length] = torch.from_numpy(sub_times)
        total_time = torch.tensor(float(self.path_times_cache[index]), dtype=torch.float32)
        return images, length, targets, total_time

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def __del__(self):
        try:
            if self._h5 is not None:
                self._h5.close()
        except Exception:
            pass


# Backward-compatible import name used by older code.
DeepISTTrips = DeepISTPNGTrips
