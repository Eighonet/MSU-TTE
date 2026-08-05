"""
src/wdr/model.py
=================
Перенесено из wdr_train.ipynb без изменений логики. Конструктор уже
был параметризован в исходнике, поэтому идеально ложится на cfg.model.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence


class WDR(nn.Module):
    def __init__(self, recurrent_input_size, wide_input_size, deep_input_size,
                 lstm_hidden_size, lstm_num_layers, bidirectional, device):
        super(WDR, self).__init__()

        self.device = device
        self.num_layers = lstm_num_layers
        self.hidden_size = lstm_hidden_size
        self.bidirectional = 2 if bidirectional else 1

        # Recurrent part
        self.linear_preprocess_lstm = nn.Linear(recurrent_input_size, 256)
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )

        # Deep part
        self.linear_1 = nn.Linear(deep_input_size, 256)
        self.linear_2 = nn.Linear(256, 256)
        self.linear_2_1 = nn.Linear(256, 256)

        # Wide part
        self.linear_3 = nn.Linear(wide_input_size, 256)

        # Final regression
        self.linear_4 = nn.Linear(512 + 100, 256)
        self.linear_5 = nn.Linear(256, 1)

    def forward(self, graph_features, deep_input, wide_input, indices):

        def merge_deep_branch(h_out, indices):
            deep_output = torch.as_tensor(deep_input[indices], dtype=torch.float32, device=self.device)
            deep_output = F.relu(self.linear_1(deep_output))
            deep_output = F.relu(self.linear_2(deep_output))
            deep_output = F.relu(self.linear_2_1(deep_output))
            return torch.cat((h_out, deep_output), 1)

        def merge_wide_branch(final_input, indices):
            wide_output = torch.as_tensor(wide_input[indices], dtype=torch.float32, device=self.device)
            wide_output = F.relu(self.linear_3(wide_output))
            return torch.cat((final_input, wide_output), 1)

        seqs = [graph_features[i] for i in indices]
        lengths = torch.tensor([s.shape[0] for s in seqs], dtype=torch.long)
        padded = pad_sequence(seqs, batch_first=True).to(self.device, dtype=torch.float)
        padded = F.relu(self.linear_preprocess_lstm(padded))

        h_0 = torch.zeros(self.bidirectional * self.num_layers, padded.size(0),
                           self.hidden_size, device=self.device)
        c_0 = torch.zeros(self.bidirectional * self.num_layers, padded.size(0),
                           self.hidden_size, device=self.device)

        packed = pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
        out_packed, _ = self.lstm(packed, (h_0, c_0))
        out, _ = pad_packed_sequence(out_packed, batch_first=True)

        h_out = out[:, 0, :]

        final_input = merge_deep_branch(h_out, indices)
        final_input = merge_wide_branch(final_input, indices)

        linear_out = F.relu(self.linear_4(final_input))
        linear_out = self.linear_5(linear_out)
        return linear_out
