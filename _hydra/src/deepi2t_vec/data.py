from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset

from .vector_mbtiles import GridVectorMapProvider

SPLIT_CODES = {"train": 0, "valid": 1, "test": 2}


class DeepI2TDataset(Dataset):
    def __init__(self, data_dir: str | Path, split: str):
        self.data_dir = Path(data_dir)
        if split not in SPLIT_CODES:
            raise ValueError(f"split must be one of {list(SPLIT_CODES)}")
        self.offsets = np.load(self.data_dir/"trip_offsets.npy", mmap_mode="r", allow_pickle=False)
        self.grid = np.load(self.data_dir/"grid_ids.npy", mmap_mode="r", allow_pickle=False)
        self.direction = np.load(self.data_dir/"direction_ids.npy", mmap_mode="r", allow_pickle=False)
        self.flow = np.load(self.data_dir/"flow_ids.npy", mmap_mode="r", allow_pickle=False)
        self.targets = np.load(self.data_dir/"targets.npy", mmap_mode="r", allow_pickle=False)
        self.start_time = np.load(self.data_dir/"start_time_ids.npy", mmap_mode="r", allow_pickle=False)
        self.driver = np.load(self.data_dir/"driver_ids.npy", mmap_mode="r", allow_pickle=False)
        self.weather = np.load(self.data_dir/"weather_ids.npy", mmap_mode="r", allow_pickle=False)
        split_arr = np.load(self.data_dir/"split.npy", mmap_mode="r", allow_pickle=False)
        self.indices = np.flatnonzero(split_arr == SPLIT_CODES[split]).astype(np.int64)
        if not len(self.indices):
            raise ValueError(f"No trips in split={split}")

    def __len__(self): return len(self.indices)

    def __getitem__(self, item):
        i = int(self.indices[item]); a,b = int(self.offsets[i]), int(self.offsets[i+1])
        return {
            "trip_index": i,
            "grid_ids": np.asarray(self.grid[a:b],dtype=np.int64),
            "direction_ids": np.asarray(self.direction[a:b],dtype=np.int64),
            "flow_ids": np.asarray(self.flow[a:b],dtype=np.int64),
            "targets": np.asarray(self.targets[a:b],dtype=np.float32),
            "start_time_id": int(self.start_time[i]),
            "driver_id": int(self.driver[i]),
            "weather_id": int(self.weather[i]),
        }


class DeepI2TVectorCollate:
    """Render only the unique grid cells needed by a batch, in RAM."""
    def __init__(self, data_dir: str | Path, vector_mbtiles: str | Path, vector_map_cfg: Dict):
        self.data_dir = Path(data_dir)
        with (self.data_dir/"manifest.json").open("r",encoding="utf-8") as f:
            manifest = json.load(f)
        self.provider = GridVectorMapProvider(
            vector_mbtiles, manifest["grid"],
            zoom=vector_map_cfg.get("zoom"),
            width=int(vector_map_cfg.get("width",373)),
            height=int(vector_map_cfg.get("height",436)),
            allow_missing=bool(vector_map_cfg.get("allow_missing_tiles",True)),
            cache_grids=int(vector_map_cfg.get("ram_cache_grids",256)),
            cache_tiles=int(vector_map_cfg.get("ram_cache_tiles",64)),
            style_profile=vector_map_cfg.get("style_profile","osm_morphology"),
        )

    def __call__(self, rows: List[Dict]):
        b=len(rows); lengths=np.asarray([len(r["grid_ids"]) for r in rows],dtype=np.int64); max_l=int(lengths.max())
        all_gids=np.concatenate([r["grid_ids"] for r in rows]); unique_gids=np.unique(all_gids)
        gid_to_layout={int(g):i for i,g in enumerate(unique_gids)}
        layouts=np.stack([self.provider.get_chw_u8(int(g)) for g in unique_gids],axis=0)
        grid=np.zeros((b,max_l),dtype=np.int64); direction=np.zeros_like(grid); flow=np.zeros_like(grid)
        target=np.zeros((b,max_l),dtype=np.float32); layout_idx=np.zeros_like(grid); mask=np.zeros((b,max_l),dtype=bool)
        for i,r in enumerate(rows):
            n=len(r["grid_ids"]); grid[i,:n]=r["grid_ids"]; direction[i,:n]=r["direction_ids"]
            flow[i,:n]=r["flow_ids"]; target[i,:n]=r["targets"]
            layout_idx[i,:n]=[gid_to_layout[int(g)] for g in r["grid_ids"]]; mask[i,:n]=True
        return {
            "trip_indices":torch.as_tensor([r["trip_index"] for r in rows],dtype=torch.long),
            "lengths":torch.from_numpy(lengths),"grid_ids":torch.from_numpy(grid),
            "direction_ids":torch.from_numpy(direction),"flow_ids":torch.from_numpy(flow),
            "targets":torch.from_numpy(target),"layout_indices":torch.from_numpy(layout_idx),"mask":torch.from_numpy(mask),
            "start_time_ids":torch.as_tensor([r["start_time_id"] for r in rows],dtype=torch.long),
            "driver_ids":torch.as_tensor([r["driver_id"] for r in rows],dtype=torch.long),
            "weather_ids":torch.as_tensor([r["weather_id"] for r in rows],dtype=torch.long),
            "unique_layout_tensors":torch.from_numpy(layouts),  # uint8 CPU, transient; not image files
            "unique_grid_ids":torch.from_numpy(unique_gids.astype(np.int64)),
        }
