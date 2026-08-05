"""
src/murat/model.py
===================
Логика идентична murat_train.ipynb, но размеры сетки, embedding_size,
hidden_dim и число res-блоков вынесены в аргументы конструктора вместо
хардкода (30*30, 20, 1024, 4 res_block_N) — иначе их некуда положить
в Hydra конфиг.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LaplacianEmbedding(nn.Module):
    def __init__(self, vertexes_number: int, embedding_size: int = 20):
        super().__init__()
        self.vertexes_number, self.embedding_size = vertexes_number, embedding_size
        self.weights = nn.Parameter(torch.empty(vertexes_number, embedding_size))
        nn.init.kaiming_uniform_(self.weights, a=math.sqrt(5))

    def forward(self, A):
        diff = self.weights.unsqueeze(0) - self.weights.unsqueeze(1)  # [N, N, D]
        norms = torch.norm(diff, dim=-1)                              # [N, N]
        result = (A * norms).sum()
        return result, self.weights


class ResLinearBlock(nn.Module):
    def __init__(self, hidden_dim: int = 1024):
        super().__init__()
        self.linear_1 = nn.Linear(hidden_dim, hidden_dim)
        self.linear_2 = nn.Linear(hidden_dim, hidden_dim)
        self.batch_norm_1 = nn.BatchNorm1d(hidden_dim)
        self.batch_norm_2 = nn.BatchNorm1d(hidden_dim)

    def forward(self, x):
        result = self.linear_1(x)
        result = F.relu(self.batch_norm_1(result))
        result = self.linear_2(result)
        result = F.relu(self.batch_norm_2(result))
        return x + result


class MURAT(nn.Module):
    def __init__(self, link_emb_dim: int, spatial_grid: int = 30, temporal_width: int = 7,
                 temporal_vertexes: int = 31, embedding_size: int = 20,
                 hidden_dim: int = 1024, num_res_blocks: int = 4):
        super().__init__()
        self.spatial_grid = spatial_grid
        self.temporal_width = temporal_width

        self.spatial_emb = LaplacianEmbedding(spatial_grid * spatial_grid, embedding_size)
        self.temporal_emb = LaplacianEmbedding(temporal_vertexes, embedding_size)

        self.linear_0 = nn.Linear(embedding_size * 2 + link_emb_dim, hidden_dim)
        self.res_blocks = nn.ModuleList([ResLinearBlock(hidden_dim) for _ in range(num_res_blocks)])
        self.linear_1 = nn.Linear(hidden_dim, 1)

    def forward(self, link_embeddings, spatial_adj_matrix, spatial_indices,
                temporal_adj_matrix, temporal_indices):
        summ_s, spatial = self.spatial_emb(spatial_adj_matrix)
        summ_t, temporal = self.temporal_emb(temporal_adj_matrix)

        spatial_matrix = [
            spatial[spatial_indices[i][0] * self.spatial_grid + spatial_indices[i][1]]
            for i in range(len(spatial_indices))
        ]
        temporal_matrix = [
            temporal[temporal_indices[i][0] * self.temporal_width + temporal_indices[i][1]]
            for i in range(len(temporal_indices))
        ]

        spatial_tensor = torch.stack(spatial_matrix, dim=0)
        temporal_tensor = torch.stack(temporal_matrix, dim=0)

        resnet_input = torch.cat([link_embeddings, spatial_tensor, temporal_tensor], dim=1)
        out = self.linear_0(resnet_input)

        for block in self.res_blocks:
            out = block(out)

        final_output = F.relu(self.linear_1(out))
        return final_output.squeeze(1), summ_s, summ_t
