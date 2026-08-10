#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PyTorch reproduction of the public csiesheep/deepist model.py architecture."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _repo_init(module: nn.Module) -> None:
    """TensorFlow truncated_normal(stddev=0.001) used throughout the repository."""
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
        nn.init.trunc_normal_(module.weight, mean=0.0, std=0.001, a=-0.002, b=0.002)
        if module.bias is not None:
            nn.init.trunc_normal_(module.bias, mean=0.0, std=0.001, a=-0.002, b=0.002)


class MaxAvgBlock(nn.Module):
    """Two independent conv branches followed by average/max pooling and concat."""

    def __init__(self, in_channels: int, branch_channels: int, filter_size: int = 3) -> None:
        super().__init__()
        padding = filter_size // 2
        self.conv_avg = nn.Conv2d(in_channels, branch_channels, filter_size, stride=1, padding=padding, bias=True)
        self.conv_max = nn.Conv2d(in_channels, branch_channels, filter_size, stride=1, padding=padding, bias=True)
        self.avg_pool = nn.AvgPool2d(kernel_size=2, stride=2, ceil_mode=True)
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True)

    def forward(self, x: Tensor) -> Tensor:
        avg = self.avg_pool(F.relu(self.conv_avg(x)))
        mx = self.max_pool(F.relu(self.conv_max(x)))
        return torch.cat([avg, mx], dim=1)


class PathCNN(nn.Module):
    """Four max+avg layers and a 1024-D spatial embedding, as in the repository."""

    def __init__(
        self,
        image_size: int = 100,
        channels: int = 3,
        embedding_dim: int = 1024,
        convs: Sequence[int] = (16, 32, 64, 128),
        filter_size: int = 3,
    ) -> None:
        super().__init__()
        if len(convs) != 4:
            raise ValueError("Repository PathCNN has exactly four max+avg layers")
        blocks = []
        in_channels = channels
        for out_channels in convs:
            blocks.append(MaxAvgBlock(in_channels, int(out_channels), filter_size))
            in_channels = int(out_channels) * 2
        self.blocks = nn.Sequential(*blocks)

        spatial = image_size
        for _ in range(4):
            spatial = (spatial + 1) // 2
        if image_size == 100 and spatial != 7:
            raise AssertionError("100x100 must become 7x7 after four SAME/ceil pools")
        self.flatten_dim = spatial * spatial * int(convs[-1]) * 2
        self.fc6 = nn.Linear(self.flatten_dim, embedding_dim)
        self.embedding_dim = embedding_dim
        self.apply(_repo_init)

    def forward(self, images: Tensor) -> Tensor:
        # Accept NHWC to mirror the stored/original representation, or NCHW.
        if images.ndim != 4:
            raise ValueError(f"PathCNN expects rank-4 input, got {tuple(images.shape)}")
        if images.shape[-1] == 3:
            images = images.permute(0, 3, 1, 2)
        x = images.to(dtype=torch.float32)
        x = self.blocks(x)
        x = x.flatten(1)
        return F.relu(self.fc6(x))


class Simple1dCNN(nn.Module):
    """Two Conv1d+ReLU+max-pool layers followed by FC 1024."""

    def __init__(self, max_len: int = 53, input_dim: int = 1024, output_dim: int = 1024, filter_size: int = 3) -> None:
        super().__init__()
        padding = filter_size // 2
        self.conv1_1 = nn.Conv1d(input_dim, input_dim, filter_size, stride=1, padding=padding, bias=True)
        self.conv2_1 = nn.Conv1d(input_dim, input_dim, filter_size, stride=1, padding=padding, bias=True)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True)
        temporal_len = (max_len + 1) // 2
        temporal_len = (temporal_len + 1) // 2
        self.temporal_len = temporal_len
        self.fc6 = nn.Linear(temporal_len * input_dim, output_dim)
        self.apply(_repo_init)

    def forward(self, embeddings: Tensor) -> Tensor:
        if embeddings.ndim != 3:
            raise ValueError(f"Simple1dCNN expects [B,L,D], got {tuple(embeddings.shape)}")
        x = embeddings.transpose(1, 2)
        x = self.pool1(F.relu(self.conv1_1(x)))
        x = self.pool2(F.relu(self.conv2_1(x)))
        x = x.flatten(1)
        return F.relu(self.fc6(x))


@dataclass
class DeepISTOutput:
    path_prediction: Tensor
    subpath_predictions: Tensor
    spatial_embeddings: Tensor
    temporal_embedding: Tensor
    valid_mask: Tensor


class DeepIST(nn.Module):
    """Repository-faithful DeepIST.

    Important fidelity details:
      * no BatchNorm;
      * no global mean/max pooling;
      * no handcrafted trip-feature branch;
      * sub-path auxiliary head is retained;
      * padded spatial embeddings are scattered as zeros before 1D-CNN;
      * dropout is not applied because the public repository never passes
        ``train_mode`` into its build methods.
    """

    def __init__(
        self,
        max_len: int = 53,
        image_size: int = 100,
        channels: int = 3,
        cnn2d_dim: int = 1024,
        cnn1d_dim: int = 1024,
        cnn2d_convs: Sequence[int] = (16, 32, 64, 128),
        filter_size: int = 3,
    ) -> None:
        super().__init__()
        self.max_len = int(max_len)
        self.image_size = int(image_size)
        self.channels = int(channels)
        self.cnn2d_dim = int(cnn2d_dim)
        self.cnn1d_dim = int(cnn1d_dim)

        self.cnn2d = PathCNN(image_size, channels, cnn2d_dim, cnn2d_convs, filter_size)
        self.cnn1d = Simple1dCNN(max_len, cnn2d_dim, cnn1d_dim, filter_size)
        self.sub_fc1 = nn.Linear(cnn2d_dim, cnn2d_dim)
        self.sub_fc2 = nn.Linear(cnn2d_dim, 1)
        self.fc1 = nn.Linear(cnn1d_dim, cnn1d_dim)
        self.fc2 = nn.Linear(cnn1d_dim, 1)
        _repo_init(self.sub_fc1)
        _repo_init(self.sub_fc2)
        _repo_init(self.fc1)
        _repo_init(self.fc2)

    def forward(self, images: Tensor, lengths: Tensor) -> DeepISTOutput:
        if images.ndim != 5:
            raise ValueError(f"Expected [B,L,H,W,C] or [B,L,C,H,W], got {tuple(images.shape)}")
        batch_size, sequence_len = images.shape[:2]
        if sequence_len != self.max_len:
            raise ValueError(f"Expected fixed max_len={self.max_len}, got {sequence_len}")
        lengths = lengths.to(device=images.device, dtype=torch.long).clamp(min=0, max=self.max_len)
        positions = torch.arange(self.max_len, device=images.device).unsqueeze(0)
        valid_mask = positions < lengths.unsqueeze(1)
        if not bool(valid_mask.any()):
            raise ValueError("Batch has no valid sub-paths")

        valid_images = images[valid_mask]
        valid_spatial = self.cnn2d(valid_images)

        padded_spatial = valid_spatial.new_zeros((batch_size, self.max_len, self.cnn2d_dim))
        padded_spatial[valid_mask] = valid_spatial
        temporal = self.cnn1d(padded_spatial)

        sub_hidden = F.relu(self.sub_fc1(valid_spatial))
        sub_predictions = self.sub_fc2(sub_hidden)
        path_hidden = F.relu(self.fc1(temporal))
        path_prediction = self.fc2(path_hidden)
        return DeepISTOutput(path_prediction, sub_predictions, valid_spatial, temporal, valid_mask)


def repository_mape(prediction: Tensor, target: Tensor) -> Tensor:
    """Exact public-repository formula: mean(abs((prediction-target)/(target+1e-10)))."""
    return torch.mean(torch.abs((prediction - target) / (target + 1e-10)))


def repository_total_loss(output: DeepISTOutput, path_targets: Tensor, subpath_targets: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    path_loss = repository_mape(output.path_prediction, path_targets)
    sub_loss = repository_mape(output.subpath_predictions, subpath_targets)
    return path_loss + sub_loss, path_loss, sub_loss


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
