"""
src/murat/data.py
==================
Перенесено из murat_train.ipynb без изменений логики: load_murat_inputs,
TripDataset, collate_fn.
"""

import os

import torch
from torch.utils.data import Dataset


def load_murat_inputs(input_dir: str) -> dict:
    meta = torch.load(os.path.join(input_dir, "indices_and_meta.pt"), weights_only=False)

    data = {
        "link_embeddings": torch.load(os.path.join(input_dir, "link_embeddings.pt"), weights_only=True),
        "spatial_adj_matrix": torch.load(os.path.join(input_dir, "spatial_adj_matrix.pt"), weights_only=True),
        "temporal_adj_matrix": torch.load(os.path.join(input_dir, "temporal_adj_matrix.pt"), weights_only=True),
        "spatial_indices": meta["spatial_indices"],
        "temporal_indices": meta["temporal_indices"],
        "targets": meta["targets"],
        "_grid_bounds": meta["_grid_bounds"],
        "_grid_size": meta["_grid_size"],
    }

    print(f"Loaded from '{input_dir}/':")
    print(f"  link_embeddings    : {data['link_embeddings'].shape}")
    print(f"  spatial_adj_matrix : {data['spatial_adj_matrix'].shape}")
    print(f"  temporal_adj_matrix: {data['temporal_adj_matrix'].shape}")
    print(f"  targets            : {data['targets'].shape}")

    return data


class TripDataset(Dataset):
    def __init__(self, positions: list, targets: torch.Tensor):
        self.positions = positions
        self.targets = targets

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, i):
        pos = self.positions[i]
        return pos, self.targets[pos].item()


def collate_fn(batch):
    positions, targets = zip(*batch)
    return list(positions), torch.tensor(targets, dtype=torch.float32)
