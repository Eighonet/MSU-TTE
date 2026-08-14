import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.autograd import Variable


def get_local_seq(full_seq, kernel_size, mean, std):
    seq_len = full_seq.size()[1]
    if torch.cuda.is_available():
        indices = torch.cuda.LongTensor(seq_len)
    else:
        indices = torch.LongTensor(seq_len)
    torch.arange(0, seq_len, out=indices)
    indices = Variable(indices, requires_grad=False)

    first_seq  = torch.index_select(full_seq, dim=1, index=indices[kernel_size - 1:])
    second_seq = torch.index_select(full_seq, dim=1, index=indices[:-kernel_size + 1])

    local_seq = first_seq - second_seq
    local_seq = (local_seq - mean) / std
    return local_seq


class Net(nn.Module):
    def __init__(self, kernel_size, num_filter):
        super(Net, self).__init__()
        self.kernel_size = kernel_size
        self.num_filter  = num_filter
        self.build()

    def build(self):
        self.state_em       = nn.Embedding(2, 2)
        self.process_coords = nn.Linear(4, 16)
        self.conv           = nn.Conv1d(16, self.num_filter, self.kernel_size)

    def forward(self, traj, config):
        lngs   = torch.unsqueeze(traj['lngs'], dim=2)
        lats   = torch.unsqueeze(traj['lats'], dim=2)
        states = self.state_em(traj['states'].long())

        locs = torch.cat((lngs, lats, states), dim=2)
        locs = F.tanh(self.process_coords(locs))
        locs = locs.permute(0, 2, 1)
        conv_locs = F.elu(self.conv(locs)).permute(0, 2, 1)
        # статистики приходят аргументом — никаких модульных глобалов
        local_dist = get_local_seq(
            traj['dist_gap'], self.kernel_size,
            config['dist_gap_mean'], config['dist_gap_std'],
        )
        local_dist = torch.unsqueeze(local_dist, dim=2)
        return torch.cat((conv_locs, local_dist), dim=2)