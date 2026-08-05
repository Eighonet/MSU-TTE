"""
src/deeptte/data.py
====================
Перенесено из DeepTTE_train.ipynb без изменений логики:
DeepTTEDataset, collate_fn, normalize/denormalize.

NORM_STATS заполняется в engine.run() из config.json,
который создаёт deeptte_databuilder.py.
"""

import json

import numpy as np
import torch
from torch.utils.data import Dataset

NORM_STATS: dict = {}


def normalize(x, key: str):
    mean = NORM_STATS.get(f"{key}_mean")
    std = NORM_STATS.get(f"{key}_std")
    if mean is None or std is None:
        return x
    return (x - mean) / std


def denormalize(x, key: str):
    mean = NORM_STATS.get(f"{key}_mean")
    std = NORM_STATS.get(f"{key}_std")
    if mean is None or std is None:
        return x
    return x * std + mean


class DeepTTEDataset(Dataset):
    """Читает файл формата DeepTTE (одна JSON-строка на поездку)."""

    def __init__(self, file_path: str):
        self.records = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]


def collate_fn(data: list) -> tuple[dict, dict]:
    """
    Возвращает (attr, traj):
      attr: dist, time (нормализованы), driverID/dateID/weekID/timeID (LongTensor)
      traj: lngs/lats/time_gap/dist_gap (нормализованы, padded), states (без нормализации), lens
    """
    stat_attrs = ["dist", "time"]
    info_attrs = ["driverID", "dateID", "weekID", "timeID"]
    traj_attrs = ["lngs", "lats", "states", "time_gap", "dist_gap"]

    attr, traj = {}, {}
    lens = np.asarray([len(item["lngs"]) for item in data])

    for key in stat_attrs:
        x = torch.FloatTensor([item[key] for item in data])
        attr[key] = normalize(x, key)

    for key in info_attrs:
        attr[key] = torch.LongTensor([item[key] for item in data])

    max_len = int(lens.max())
    for key in traj_attrs:
        mask = np.arange(max_len) < lens[:, None]
        padded = np.zeros((len(data), max_len), dtype=np.float32)
        seqs = np.concatenate([item[key] for item in data])
        padded[mask] = seqs

        if key in ["lngs", "lats", "time_gap", "dist_gap"]:
            padded = normalize(padded, key)

        traj[key] = torch.from_numpy(padded).float()

    traj["lens"] = lens.tolist()

    return attr, traj
