"""
src/giftte/utils.py
===================
Скейлеры и энкодеры GIF-TTE.

Скейлеры считают среднее/дисперсию **потоково** (алгоритм Чана): раньше
``FeatureScaler.fit`` делал ``np.concatenate`` по всем train-поездкам сразу и
держал в памяти все сырые матрицы тайлов одновременно — на десятках тысяч
поездок это гигабайты.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- Скейлеры ----------
class _RunningMoments:
    """Потоковое среднее/дисперсия по колонкам (Chan et al., parallel variance)."""

    def __init__(self, eps: float = 1e-6):
        self.eps = eps
        self.count = 0
        self._mean = None
        self._m2 = None
        self.mean = None
        self.std = None

    def partial_fit(self, batch: np.ndarray) -> None:
        batch = np.asarray(batch, dtype=np.float64)
        if batch.ndim == 1:
            batch = batch[None, :]
        n = batch.shape[0]
        if n == 0:
            return
        batch_mean = batch.mean(axis=0)
        batch_m2 = ((batch - batch_mean) ** 2).sum(axis=0)

        if self._mean is None:
            self.count, self._mean, self._m2 = n, batch_mean, batch_m2
            return

        delta = batch_mean - self._mean
        total = self.count + n
        self._mean = self._mean + delta * (n / total)
        self._m2 = self._m2 + batch_m2 + (delta ** 2) * (self.count * n / total)
        self.count = total

    def finalize(self) -> None:
        if self._mean is None or self.count == 0:
            raise ValueError("Скейлер не видел ни одной строки")
        self.mean = self._mean.astype(np.float32)
        var = self._m2 / max(self.count, 1)
        std = np.sqrt(np.maximum(var, 0.0)).astype(np.float32)
        std[std < self.eps] = 1.0
        self.std = std

    def transform(self, x):
        if self.mean is None:
            raise RuntimeError("Сначала вызовите fit()/finalize()")
        return ((x - self.mean) / self.std).astype(np.float32)


class FeatureScaler(_RunningMoments):
    """Z-нормировка последовательностей (n_tiles, n_features)."""

    def fit(self, arrays) -> "FeatureScaler":
        for array in arrays:
            self.partial_fit(array)
        self.finalize()
        return self


class VectorScaler(_RunningMoments):
    """Z-нормировка векторов поездки (n_features,)."""

    def fit(self, vectors) -> "VectorScaler":
        for vector in vectors:
            self.partial_fit(np.asarray(vector)[None, :])
        self.finalize()
        return self


# ---------- Энкодеры ----------
def lengths_to_mask(lengths, max_len, device=None):
    if device is None:
        device = lengths.device
    arange = torch.arange(max_len, device=device).unsqueeze(0)
    return arange < lengths.unsqueeze(1)


class TileEncoder(nn.Module):
    """Потайловый MLP: input_dim -> hidden_dim -> embedding_dim."""

    def __init__(self, input_dim, embedding_dim=512, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class TripFeatureEncoder(nn.Module):
    """MLP по агрегированным признакам поездки: input_dim -> hidden_dim -> out_dim.

    hidden_dim задаётся явно (``model.trip_hidden_dim``). Раньше он вычислялся
    как ``max(64, trip_emb_dim)``: для всех реально перебираемых значений
    trip_emb_dim (64/128/256) это давало hidden == out, то есть первый слой
    переставал быть проекцией, а сама величина была скрытым гиперпараметром.
    """

    def __init__(self, input_dim, hidden_dim=128, out_dim=128, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class TempLayerMasked(nn.Module):
    """Свёрточный агрегатор последовательности тайлов с честным маскированием."""

    def __init__(self, emb_dim=512, dropout=0.1):
        super().__init__()
        self.input_norm = nn.Identity()
        self.conv1 = nn.Conv1d(emb_dim, emb_dim, kernel_size=3, padding=1)
        self.pool1 = nn.AvgPool1d(2, stride=2, ceil_mode=True)
        self.conv2 = nn.Conv1d(emb_dim, emb_dim, kernel_size=3, padding=1)
        self.pool2 = nn.AvgPool1d(2, stride=2, ceil_mode=True)
        self.conv3 = nn.Conv1d(emb_dim, emb_dim, kernel_size=3, padding=1)
        self.pool3 = nn.Identity()
        self.conv4 = nn.Conv1d(emb_dim, emb_dim, kernel_size=3, padding=1)
        self.dropout1 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(emb_dim * 2, emb_dim)
        self.dropout2 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(emb_dim, emb_dim)

    def _pool_with_mask(self, x, mask, pool_layer):
        if isinstance(pool_layer, nn.Identity):
            return x, mask
        mask_f = mask.float()
        x_num = pool_layer(x * mask_f)
        x_den = pool_layer(mask_f)
        pooled_mask = x_den > 0
        x = torch.where(pooled_mask, x_num / x_den.clamp(min=1e-6), torch.zeros_like(x_num))
        return x, pooled_mask

    def masked_global_max(self, x, mask):
        neg_inf = torch.finfo(x.dtype).min
        x_masked = x.masked_fill(~mask, neg_inf)
        x_max = x_masked.max(dim=-1).values
        valid_any = mask.any(dim=-1).squeeze(1)
        return torch.where(valid_any.unsqueeze(1), x_max, torch.zeros_like(x_max))

    def masked_global_mean(self, x, mask):
        mask_f = mask.float()
        denom = mask_f.sum(dim=-1).clamp(min=1.0)
        x_sum = (x * mask_f).sum(dim=-1)
        return x_sum / denom

    def forward(self, x, mask):
        mask = mask.unsqueeze(1)
        x = self.input_norm(x)
        x = F.relu(self.conv1(x))
        x = x * mask.float()
        x, mask = self._pool_with_mask(x, mask, self.pool1)
        x = F.relu(self.conv2(x))
        x = x * mask.float()
        x, mask = self._pool_with_mask(x, mask, self.pool2)
        x = F.relu(self.conv3(x))
        x = x * mask.float()
        x, mask = self._pool_with_mask(x, mask, self.pool3)
        x = F.relu(self.conv4(x))
        x = x * mask.float()
        x = torch.cat([self.masked_global_max(x, mask), self.masked_global_mean(x, mask)], dim=1)
        x = F.relu(self.fc1(self.dropout1(x)))
        x = F.relu(self.fc2(self.dropout2(x)))
        return x
