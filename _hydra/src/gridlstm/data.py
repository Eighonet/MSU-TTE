"""
src/gridlstm/data.py
=====================
Перенесено из GridLSTM.ipynb без изменений логики: parse_coords,
parse_timestamps, build_features, TTEDataset, collate_fn, load_data,
train_test_split_data, compute_normalization.
"""

import ast

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

INPUT_DIM = 4  # lats, lons, dlat, dlon — держите в синхроне с model.input_dim в конфиге


def parse_coords(s: str):
    """Парсит строку вида "[(-8.618, 41.14), ...]" → list of (lon, lat)."""
    try:
        return ast.literal_eval(s)
    except Exception:
        return []


def parse_timestamps(s: str):
    """Парсит строку вида "[1372636858, ...]" → list of int."""
    try:
        return ast.literal_eval(s)
    except Exception:
        return []


def build_features(coords, timestamps):
    """
    Строит матрицу признаков (T, 4) для одного трека: lats, lons, delta_lat, delta_lon.
    speed и cum_dist намеренно не включены — тривиально восстанавливают Total_time (leakage).
    """
    T = len(coords)
    if T < 2:
        return None

    lons = np.array([c[0] for c in coords], dtype=np.float32)
    lats = np.array([c[1] for c in coords], dtype=np.float32)

    dlat = np.zeros(T, dtype=np.float32)
    dlon = np.zeros(T, dtype=np.float32)
    dlat[1:] = np.diff(lats)
    dlon[1:] = np.diff(lons)

    feat = np.stack([lats, lons, dlat, dlon], axis=1)
    return feat.astype(np.float32)


class TTEDataset(Dataset):
    def __init__(self, features: list, targets: list,
                 feat_mean: np.ndarray, feat_std: np.ndarray,
                 target_mean: float, target_std: float,
                 max_seq_len: int):
        self.features = features
        self.targets = targets
        self.feat_mean = feat_mean
        self.feat_std = feat_std
        self.target_mean = target_mean
        self.target_std = target_std
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        feat = self.features[idx]
        tgt = self.targets[idx]

        if feat.shape[0] > self.max_seq_len:
            feat = feat[:self.max_seq_len]

        feat = (feat - self.feat_mean) / (self.feat_std + 1e-8)
        tgt_norm = (tgt - self.target_mean) / (self.target_std + 1e-8)

        return (
            torch.tensor(feat, dtype=torch.float32),
            torch.tensor(tgt_norm, dtype=torch.float32),
        )


def collate_fn(batch):
    """Паддинг до длины самой длинной последовательности в батче."""
    feats, tgts = zip(*batch)
    lengths = [f.shape[0] for f in feats]
    max_len = max(lengths)
    B, D = len(feats), feats[0].shape[1]

    padded = torch.zeros(B, max_len, D)
    mask = torch.zeros(B, max_len, dtype=torch.bool)

    for i, (f, l) in enumerate(zip(feats, lengths)):
        padded[i, :l, :] = f
        mask[i, :l] = True

    tgts_tensor = torch.stack(tgts)
    lengths_t = torch.tensor(lengths, dtype=torch.long)
    return padded, tgts_tensor, mask, lengths_t


def load_data(path: str):
    print(f"Загрузка данных из {path} ...")
    df = pd.read_csv(path)

    df = df.dropna(subset=["Coordinates", "Timestamps", "Total_time"])
    df = df[df["Total_time"] > 0].reset_index(drop=True)

    IQR = df["Total_time"].quantile(0.75) - df["Total_time"].quantile(0.25)
    lower = max(df["Total_time"].quantile(0.25) - 1.5 * IQR, 0.0)
    upper = df["Total_time"].quantile(0.75) + 1.5 * IQR
    df = df[df["Total_time"].between(lower, upper)]

    features, targets = [], []
    skipped = 0
    for _, row in df.iterrows():
        coords = parse_coords(row["Coordinates"])
        ts = parse_timestamps(row["Timestamps"])
        tgt = float(row["Total_time"])

        if len(coords) < 2 or len(ts) < 2 or len(coords) != len(ts):
            skipped += 1
            continue

        feat = build_features(coords, ts)
        if feat is None:
            skipped += 1
            continue

        features.append(feat)
        targets.append(tgt)

    print(f"  Загружено: {len(targets)}  |  Пропущено: {skipped}")
    return features, np.array(targets, dtype=np.float32)


def train_test_split_data(features, targets, train_ratio: float, seed: int):
    N = len(targets)
    idx = np.arange(N)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    split = int(N * train_ratio)
    tr_idx, te_idx = idx[:split], idx[split:]
    tr_feat = [features[i] for i in tr_idx]
    te_feat = [features[i] for i in te_idx]
    return tr_feat, targets[tr_idx], te_feat, targets[te_idx]


def compute_normalization(features, targets):
    all_feat = np.concatenate(features, axis=0)
    feat_mean = all_feat.mean(axis=0)
    feat_std = all_feat.std(axis=0)
    tgt_mean = targets.mean()
    tgt_std = targets.std()
    return feat_mean, feat_std, float(tgt_mean), float(tgt_std)
