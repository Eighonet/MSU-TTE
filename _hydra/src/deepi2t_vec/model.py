from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class DeepI2TConvNet(nn.Module):
    """DeepI2T IJCAI-2019 Table-1 ConvNet.

    The source of the tensor may be vector MBTiles, but the network itself is
    unchanged: N x 3 x 436 x 373 -> 200-D.
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True),
            nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=3, ceil_mode=True),
            nn.Conv2d(16, 8, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=3, ceil_mode=True),
        )
        self.fc = nn.Linear(8 * 25 * 21, 200)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 436, 373):
            raise ValueError(f"Expected N x 3 x 436 x 373, got {tuple(x.shape)}")
        x = self.net(x)
        if tuple(x.shape[1:]) != (8, 25, 21):
            raise RuntimeError(f"DeepI2T CNN geometry drifted: {tuple(x.shape[1:])} != (8,25,21)")
        return self.fc(torch.flatten(x, 1))


class ResidualLinearBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim, bias=False)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim, bias=False)
        self.bn2 = nn.BatchNorm1d(dim)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.relu(self.bn2(self.fc2(x)))
        return residual + x


class DeepI2T(nn.Module):
    """Paper-faithful DeepI2T fusion and multitask sequence predictor.

    Vector MBTiles do NOT add a vector encoder. They are transformed by the
    data loader to transient morphological-layout tensors before this module.
    Thus the learned architecture remains the same DeepI2T architecture.
    """
    def __init__(self, num_grids: int, line_init: np.ndarray | torch.Tensor,
                 lstm_hidden: int = 512, residual_blocks: int = 3,
                 layout_chunk_size: int = 32):
        super().__init__()
        self.convnet = DeepI2TConvNet()
        self.direction_embedding = nn.Embedding(12, 200)
        if isinstance(line_init, np.ndarray):
            line_init = torch.from_numpy(line_init.astype(np.float32, copy=False))
        if tuple(line_init.shape) != (num_grids, 100):
            raise ValueError(f"LINE init must be ({num_grids},100), got {tuple(line_init.shape)}")
        self.line_embedding = nn.Embedding.from_pretrained(line_init, freeze=False)
        self.flow_embedding = nn.Embedding(1000, 50)
        self.start_time_embedding = nn.Embedding(10080, 30)
        self.driver_embedding = nn.Embedding(25000, 10)
        self.weather_embedding = nn.Embedding(400, 10)

        # 200 image-direction + 100 LINE + 50 flow + 50 attributes = 400.
        self.lstm = nn.LSTM(input_size=400, hidden_size=lstm_hidden,
                            batch_first=True, bidirectional=True)
        predictor_dim = lstm_hidden * 2
        self.residual = nn.Sequential(*[ResidualLinearBlock(predictor_dim) for _ in range(residual_blocks)])
        self.output = nn.Linear(predictor_dim, 1)
        self.output_relu = nn.ReLU(inplace=False)
        self.layout_chunk_size = int(layout_chunk_size)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _encode_unique_layouts(self, layouts_u8: torch.Tensor) -> torch.Tensor:
        parts = []
        for i in range(0, layouts_u8.shape[0], self.layout_chunk_size):
            chunk = layouts_u8[i:i+self.layout_chunk_size]
            chunk = chunk.to(self.device, non_blocking=True).float().div_(255.0)
            parts.append(self.convnet(chunk))
        return torch.cat(parts, dim=0)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        mask = batch["mask"].to(self.device, non_blocking=True)
        lengths = batch["lengths"].to("cpu")
        grid_ids = batch["grid_ids"].to(self.device, non_blocking=True)
        direction_ids = batch["direction_ids"].to(self.device, non_blocking=True)
        flow_ids = batch["flow_ids"].to(self.device, non_blocking=True)
        layout_indices = batch["layout_indices"].to(self.device, non_blocking=True)
        start_time_ids = batch["start_time_ids"].to(self.device, non_blocking=True)
        driver_ids = batch["driver_ids"].to(self.device, non_blocking=True)
        weather_ids = batch["weather_ids"].to(self.device, non_blocking=True)

        layout_repr = self._encode_unique_layouts(batch["unique_layout_tensors"])
        image = layout_repr[layout_indices.clamp_min(0)]
        direction = self.direction_embedding(direction_ids.clamp_min(0))
        image_direction = image * direction  # DeepI2T: element-wise multiplication
        line = self.line_embedding(grid_ids.clamp_min(0))
        flow = self.flow_embedding(flow_ids.clamp_min(0))

        b, l = grid_ids.shape
        attrs = torch.cat([
            self.start_time_embedding(start_time_ids),
            self.driver_embedding(driver_ids),
            self.weather_embedding(weather_ids),
        ], dim=-1).unsqueeze(1).expand(b, l, -1)
        x = torch.cat([image_direction, line, flow, attrs], dim=-1)
        if x.shape[-1] != 400:
            raise RuntimeError(f"DeepI2T fused feature must be 400-D, got {x.shape[-1]}")
        x = x * mask.unsqueeze(-1)

        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=l)
        valid_h = h[mask]
        if self.training and valid_h.shape[0] < 2:
            raise RuntimeError("BatchNorm residual predictor requires >=2 valid grid steps")
        y_valid = self.residual(valid_h)
        y_valid = self.output_relu(self.output(y_valid)).squeeze(-1)
        y = torch.zeros((b, l), dtype=y_valid.dtype, device=self.device)
        y[mask] = y_valid
        return y


def load_line_init(data_dir: str | Path) -> np.ndarray:
    arr = np.load(Path(data_dir)/"line_init.npy", allow_pickle=False)
    if arr.ndim != 2 or arr.shape[1] != 100:
        raise ValueError(f"Bad line_init.npy shape: {arr.shape}")
    return arr.astype(np.float32, copy=False)
