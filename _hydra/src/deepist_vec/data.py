"""HDF5 data layer for the vector-source DeepIST dataset.

The builder stores the original DeepIST 100x100x3 generalized-image tensors in
HDF5.  Hydra never rebuilds them; it only reads train/val/test splits.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class DeepISTH5Dataset(Dataset):
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        with h5py.File(self.path, "r") as h5:
            self.size = int(h5["path_times"].shape[0])
            self.max_len = int(h5.attrs["max_len"])
            self.image_size = int(h5.attrs["image_size"])
            self.channels = int(h5.attrs["channels"])
        self._h5: Optional[h5py.File] = None

    def __len__(self) -> int:
        return self.size

    def _file(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.path, "r", swmr=True)
        return self._h5

    def __getitem__(self, index: int) -> Dict[str, object]:
        h5 = self._file()
        start = int(h5["sample_offsets"][index])
        end = int(h5["sample_offsets"][index + 1])
        trip_id_raw = h5["trip_ids"][index]
        trip_id = trip_id_raw.decode("utf-8") if isinstance(trip_id_raw, bytes) else str(trip_id_raw)
        return {
            "frames": np.asarray(h5["frames"][start:end], dtype=np.uint8),
            "sub_times": np.asarray(h5["sub_times"][start:end], dtype=np.float32),
            "path_time": np.float32(h5["path_times"][index]),
            "length": int(h5["lengths"][index]),
            "trip_id": trip_id,
        }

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


class IndexedDataset(Dataset):
    """A deterministic subset that preserves DeepIST dataset metadata."""

    def __init__(self, base: DeepISTH5Dataset, indices: Sequence[int]) -> None:
        self.base = base
        self.indices = np.asarray(indices, dtype=np.int64)
        self.max_len = base.max_len
        self.image_size = base.image_size
        self.channels = base.channels

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, index: int):
        return self.base[int(self.indices[index])]


def deterministic_train_val_split(
    dataset: DeepISTH5Dataset,
    val_ratio: float,
    seed: int,
) -> tuple[IndexedDataset, IndexedDataset]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0,1), got {val_ratio}")
    n = len(dataset)
    if n < 2:
        raise ValueError("Need at least two samples to create train/validation split")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_val = max(1, int(round(n * val_ratio)))
    n_val = min(n - 1, n_val)
    val_idx = order[:n_val]
    train_idx = order[n_val:]
    return IndexedDataset(dataset, train_idx), IndexedDataset(dataset, val_idx)


def collate_deepist(samples: Sequence[Dict[str, object]], fixed_max_len: int) -> Dict[str, object]:
    if not samples:
        raise ValueError("Empty batch")
    image_size = int(np.asarray(samples[0]["frames"]).shape[1])
    images = np.zeros((len(samples), fixed_max_len, image_size, image_size, 3), dtype=np.uint8)
    lengths = np.zeros((len(samples),), dtype=np.int64)
    path_targets = np.zeros((len(samples), 1), dtype=np.float32)
    sub_targets: List[np.ndarray] = []
    trip_ids: List[str] = []

    for i, sample in enumerate(samples):
        frames = np.asarray(sample["frames"], dtype=np.uint8)
        sub = np.asarray(sample["sub_times"], dtype=np.float32)
        length = min(len(frames), fixed_max_len)
        if length <= 0:
            raise ValueError("Sample has no valid frames")
        images[i, :length] = frames[:length]
        lengths[i] = length
        path_targets[i, 0] = float(sample["path_time"])
        sub_targets.append(sub[:length, None])
        trip_ids.append(str(sample["trip_id"]))

    return {
        "images": torch.from_numpy(images),
        "lengths": torch.from_numpy(lengths),
        "path_targets": torch.from_numpy(path_targets),
        "sub_targets": torch.from_numpy(np.concatenate(sub_targets, axis=0)),
        "trip_ids": trip_ids,
    }


class CollateWithMaxLen:
    def __init__(self, max_len: int) -> None:
        self.max_len = int(max_len)

    def __call__(self, samples: Sequence[Dict[str, object]]) -> Dict[str, object]:
        return collate_deepist(samples, self.max_len)


def make_loader(
    dataset: Dataset,
    *,
    max_len: int,
    batch_size: int,
    shuffle: bool,
    workers: int,
    drop_last: bool,
    pin_memory: bool,
) -> DataLoader:
    kwargs = {}
    if workers > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=CollateWithMaxLen(max_len),
        **kwargs,
    )
