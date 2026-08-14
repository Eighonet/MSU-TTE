"""Self-contained DeepIST-style network. No torch.hub or remote imports."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class SpatialBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.avg_conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.max_conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = F.avg_pool2d(F.relu(self.avg_conv(x)), 2, ceil_mode=True)
        maximum = F.max_pool2d(F.relu(self.max_conv(x)), 2, ceil_mode=True)
        return torch.cat((avg, maximum), dim=1)


class SpatialEncoder(nn.Module):
    def __init__(self, embedding_dim: int = 1024) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            SpatialBlock(3, 16),
            SpatialBlock(32, 32),
            SpatialBlock(64, 64),
            SpatialBlock(128, 128),
        )
        # 100x100 -> 50 -> 25 -> 13 -> 7; two branches give 256 channels.
        self.projection = nn.Linear(256 * 7 * 7, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.projection(self.blocks(x).flatten(1)))


class DeepISTBaseline(nn.Module):
    def __init__(self, max_len: int, embedding_dim: int = 1024) -> None:
        super().__init__()
        self.max_len = max_len
        self.embedding_dim = embedding_dim
        self.spatial = SpatialEncoder(embedding_dim)
        self.temporal1 = nn.Conv1d(embedding_dim, embedding_dim, 3, padding=1)
        self.temporal2 = nn.Conv1d(embedding_dim, embedding_dim, 3, padding=1)
        reduced_len = math.ceil(math.ceil(max_len / 2) / 2)
        self.trip_hidden = nn.Linear(reduced_len * embedding_dim, embedding_dim)
        self.trip_output = nn.Linear(embedding_dim, 1)
        self.sub_hidden = nn.Linear(embedding_dim, embedding_dim)
        self.sub_output = nn.Linear(embedding_dim, 1)

    def forward(self, images: torch.Tensor, lengths: torch.Tensor):
        if images.dtype == torch.uint8:
            images = images.float().div_(255.0)
        batch, steps, _, _, _ = images.shape
        valid_mask = torch.arange(steps, device=images.device)[None] < lengths[:, None]
        valid_embeddings = self.spatial(images[valid_mask])
        # Under AMP the CNN output may be float16/bfloat16 while ``images`` is
        # float32.  Allocate the temporal buffer from the embeddings so indexed
        # assignment is dtype-safe both with and without autocast.
        sequence = valid_embeddings.new_zeros(batch, steps, self.embedding_dim)
        sequence[valid_mask] = valid_embeddings

        temporal = F.max_pool1d(F.relu(self.temporal1(sequence.transpose(1, 2))), 2, ceil_mode=True)
        temporal = F.max_pool1d(F.relu(self.temporal2(temporal)), 2, ceil_mode=True)
        trip = self.trip_output(F.relu(self.trip_hidden(temporal.flatten(1)))).squeeze(1)
        subpaths = self.sub_output(F.relu(self.sub_hidden(valid_embeddings))).squeeze(1)
        return trip, subpaths, valid_mask

