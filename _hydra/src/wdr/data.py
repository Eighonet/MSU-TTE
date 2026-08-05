"""
src/wdr/data.py
================
Перенесено из wdr_train.ipynb без изменений логики: load_wdr_inputs,
TripDataset, collate_fn.
"""

import os

import numpy as np
import torch
from torch.utils.data import Dataset


def load_wdr_inputs(input_dir: str):
    graph_features = torch.load(os.path.join(input_dir, "graph_features.pt"), weights_only=False)
    deep_input = np.load(os.path.join(input_dir, "deep_input.npy"))
    wide_input = np.load(os.path.join(input_dir, "wide_input.npy"))
    targets = np.load(os.path.join(input_dir, "targets.npy"))

    print(f"Loaded from '{input_dir}/':")
    print(f"  graph_features : {len(graph_features)} tensors")
    print(f"  deep_input     : {deep_input.shape}")
    print(f"  wide_input     : {wide_input.shape}")
    print(f"  targets        : {targets.shape}")

    return graph_features, deep_input, wide_input, targets


class TripDataset(Dataset):
    def __init__(self, indices: list, targets: np.ndarray):
        self.indices = indices
        self.targets = targets

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        idx = self.indices[pos]
        return idx, float(self.targets[idx])


def collate_fn(batch):
    indices, targets = zip(*batch)
    return list(indices), torch.tensor(targets, dtype=torch.float32)
