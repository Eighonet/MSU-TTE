from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


SPLIT_CODES = {"train": 0, "valid": 1, "test": 2}


class DeepI2TDataset(Dataset):
    """Memory-mapped reader for datasets produced by deepi2t_abakan builder."""

    def __init__(self, data_dir: str | Path, split: str):
        self.data_dir = Path(data_dir)
        if split not in SPLIT_CODES:
            raise ValueError(f"split must be one of {list(SPLIT_CODES)}")
        self.offsets = np.load(self.data_dir / "trip_offsets.npy", mmap_mode="r", allow_pickle=False)
        self.grid = np.load(self.data_dir / "grid_ids.npy", mmap_mode="r", allow_pickle=False)
        self.direction = np.load(self.data_dir / "direction_ids.npy", mmap_mode="r", allow_pickle=False)
        self.flow = np.load(self.data_dir / "flow_ids.npy", mmap_mode="r", allow_pickle=False)
        self.targets = np.load(self.data_dir / "targets.npy", mmap_mode="r", allow_pickle=False)
        self.start_time = np.load(self.data_dir / "start_time_ids.npy", mmap_mode="r", allow_pickle=False)
        self.driver = np.load(self.data_dir / "driver_ids.npy", mmap_mode="r", allow_pickle=False)
        self.weather = np.load(self.data_dir / "weather_ids.npy", mmap_mode="r", allow_pickle=False)
        split_arr = np.load(self.data_dir / "split.npy", mmap_mode="r", allow_pickle=False)
        self.indices = np.flatnonzero(split_arr == SPLIT_CODES[split]).astype(np.int64)
        if len(self.indices) == 0:
            raise ValueError(f"No trips in split={split}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        i = int(self.indices[item])
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return {
            "trip_index": i,
            "grid_ids": np.asarray(self.grid[a:b], dtype=np.int64),
            "direction_ids": np.asarray(self.direction[a:b], dtype=np.int64),
            "flow_ids": np.asarray(self.flow[a:b], dtype=np.int64),
            "targets": np.asarray(self.targets[a:b], dtype=np.float32),
            "start_time_id": int(self.start_time[i]),
            "driver_id": int(self.driver[i]),
            "weather_id": int(self.weather[i]),
        }


class DeepI2TCollate:
    """Deduplicate grids per batch and load their pre-rendered raster PNGs.

    The small LRU is process-local. With persistent DataLoader workers, images
    reused across nearby batches avoid repeated PNG decode without changing data.
    """

    def __init__(self, data_dir: str | Path, image_cache_items: int = 256):
        self.data_dir = Path(data_dir)
        self.image_dir = self.data_dir / "images"
        self.image_cache_items = max(0, int(image_cache_items))
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def _load_image(self, gid: int) -> np.ndarray:
        gid = int(gid)
        if self.image_cache_items > 0 and gid in self._cache:
            arr = self._cache.pop(gid)
            self._cache[gid] = arr
            return arr

        path = self.image_dir / f"{gid}.png"
        if not path.is_file():
            raise FileNotFoundError(f"Missing grid image: {path}")
        with Image.open(path) as im:
            im = im.convert("RGB")
            if im.size != (373, 436):
                raise ValueError(f"Grid image {path} has PIL size {im.size}, expected (373, 436)")
            arr = np.asarray(im, dtype=np.uint8)
        arr = np.transpose(arr, (2, 0, 1)).copy()

        if self.image_cache_items > 0:
            self._cache[gid] = arr
            while len(self._cache) > self.image_cache_items:
                self._cache.popitem(last=False)
        return arr

    def __call__(self, rows: List[Dict]):
        if not rows:
            raise ValueError("DeepI2T collate received an empty batch")
        b = len(rows)
        lengths = np.asarray([len(r["grid_ids"]) for r in rows], dtype=np.int64)
        if np.any(lengths < 2):
            raise ValueError("DeepI2T requires at least two grid steps per trip")
        max_l = int(lengths.max())
        all_gids = np.concatenate([r["grid_ids"] for r in rows])
        unique_gids = np.unique(all_gids)
        gid_to_image = {int(g): i for i, g in enumerate(unique_gids)}
        images = np.stack([self._load_image(int(g)) for g in unique_gids], axis=0)

        grid = np.zeros((b, max_l), dtype=np.int64)
        direction = np.zeros((b, max_l), dtype=np.int64)
        flow = np.zeros((b, max_l), dtype=np.int64)
        target = np.zeros((b, max_l), dtype=np.float32)
        image_idx = np.zeros((b, max_l), dtype=np.int64)
        mask = np.zeros((b, max_l), dtype=bool)
        for i, r in enumerate(rows):
            n = len(r["grid_ids"])
            grid[i, :n] = r["grid_ids"]
            direction[i, :n] = r["direction_ids"]
            flow[i, :n] = r["flow_ids"]
            target[i, :n] = r["targets"]
            image_idx[i, :n] = [gid_to_image[int(g)] for g in r["grid_ids"]]
            mask[i, :n] = True

        return {
            "trip_indices": torch.as_tensor([r["trip_index"] for r in rows], dtype=torch.long),
            "lengths": torch.from_numpy(lengths),
            "grid_ids": torch.from_numpy(grid),
            "direction_ids": torch.from_numpy(direction),
            "flow_ids": torch.from_numpy(flow),
            "targets": torch.from_numpy(target),
            "image_indices": torch.from_numpy(image_idx),
            "mask": torch.from_numpy(mask),
            "start_time_ids": torch.as_tensor([r["start_time_id"] for r in rows], dtype=torch.long),
            "driver_ids": torch.as_tensor([r["driver_id"] for r in rows], dtype=torch.long),
            "weather_ids": torch.as_tensor([r["weather_id"] for r in rows], dtype=torch.long),
            "unique_images": torch.from_numpy(images),
            "unique_grid_ids": torch.from_numpy(unique_gids.astype(np.int64)),
        }
