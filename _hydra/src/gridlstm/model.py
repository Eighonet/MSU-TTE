"""
src/gridlstm/model.py
======================
Перенесено из GridLSTM.ipynb без изменений логики.
Grid LSTM (Kalchbrenner et al., 2015, arXiv:1507.01526) для TTE.
"""

import torch
import torch.nn as nn


class GridLSTMCell(nn.Module):
    """
    Одна ячейка Grid LSTM.

    Реализует depth prioritization (Section 3.2 оригинальной статьи):
      1. Сначала depth LSTM: (x, h_d) → h_d', c_d'
      2. Затем temporal LSTM: (h_d', h_t) → h_t', c_t'
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.depth_lstm = nn.LSTMCell(input_dim + hidden_dim, hidden_dim)
        self.temporal_lstm = nn.LSTMCell(hidden_dim + hidden_dim, hidden_dim)

    def forward(self, x, h_t, c_t, h_d, c_d):
        depth_input = torch.cat([x, h_d], dim=-1)
        h_d_new, c_d_new = self.depth_lstm(depth_input, (h_d, c_d))

        temp_input = torch.cat([h_d_new, h_t], dim=-1)
        h_t_new, c_t_new = self.temporal_lstm(temp_input, (h_t, c_t))

        return h_t_new, c_t_new, h_d_new, c_d_new


class GridLSTM(nn.Module):
    """
    Многослойная Grid LSTM. Tied weights по depth dimension (Section 3.5):
    один и тот же GridLSTMCell разделяется по всем слоям depth.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float = 0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.cell = GridLSTMCell(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        """
        x    : (B, T, input_dim)
        mask : (B, T) — True для реальных токенов
        → last_hidden: (B, hidden_dim)
        """
        B, T, _ = x.shape

        x = self.input_proj(x)
        x = torch.tanh(x)

        h_t = [torch.zeros(B, self.hidden_dim, device=x.device) for _ in range(self.num_layers)]
        c_t = [torch.zeros(B, self.hidden_dim, device=x.device) for _ in range(self.num_layers)]

        for t in range(T):
            xt = x[:, t, :]
            m = mask[:, t].unsqueeze(-1).float()

            h_d = torch.zeros(B, self.hidden_dim, device=x.device)
            c_d = torch.zeros(B, self.hidden_dim, device=x.device)

            inp = xt
            for layer in range(self.num_layers):
                h_t_new, c_t_new, h_d, c_d = self.cell(inp, h_t[layer], c_t[layer], h_d, c_d)
                h_t_new = self.layer_norms[layer](h_t_new)

                h_t[layer] = m * h_t_new + (1 - m) * h_t[layer]
                c_t[layer] = m * c_t_new + (1 - m) * c_t[layer]

                inp = self.dropout(h_t[layer])

        return h_t[-1][:, 0:1].expand(-1, self.hidden_dim)


class GridLSTMTTE(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float = 0.2):
        super().__init__()
        self.encoder = GridLSTM(input_dim, hidden_dim, num_layers, dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x, mask)
        return self.head(h).squeeze(-1)
