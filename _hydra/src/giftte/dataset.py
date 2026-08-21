# _hydra/src/giftte/dataset.py

import torch
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path
import config as global_config  # глобальный конфиг с PAD_VALUE
from vec_npz import compress_sequence   # если нужно сжатие


class GIFTTEDataset(Dataset):
    """
    Объединяет графовый и тайловый датасеты по индексу.
    """
    def __init__(self, graph_dataset, tile_dataset, tile_scaler, trip_scaler,
                 max_seq_len=256, selected_trip_index=None):
        self.graph_ds = graph_dataset
        self.tile_ds = tile_dataset
        self.tile_scaler = tile_scaler
        self.trip_scaler = trip_scaler
        self.max_seq_len = max_seq_len
        self.selected_trip_index = selected_trip_index

        assert len(self.graph_ds) == len(self.tile_ds), \
            f"Graph length {len(self.graph_ds)} != Tile length {len(self.tile_ds)}"

    def __len__(self):
        return len(self.graph_ds)

    def __getitem__(self, idx):
        # Графовая часть
        (subgraph_ids, cc_ids, N_border, sim, _, _, idx_tensor, label) = self.graph_ds[idx]

        # Тайловая часть
        tile_sample = self.tile_ds[idx]
        x_raw = tile_sample['x'].numpy()
        trip_raw = tile_sample['trip_features'].numpy()

        # Сжатие последовательности
        if hasattr(x_raw, 'shape'):
            x_compressed = compress_sequence(x_raw, self.max_seq_len)
        else:
            x_compressed = x_raw

        # Применяем скейлеры
        if self.tile_scaler is not None:
            x_compressed = self.tile_scaler.transform(x_compressed)
        if self.trip_scaler is not None:
            trip_raw = self.trip_scaler.transform(trip_raw)

        seq_tensor = torch.tensor(x_compressed, dtype=torch.float32)
        seq_len = torch.tensor(x_compressed.shape[0], dtype=torch.long)
        trip_tensor = torch.tensor(trip_raw, dtype=torch.float32)
        y_log = tile_sample['y'].clone().detach()   # (1,)

        return {
            'subgraph_ids': subgraph_ids,
            'cc_ids': cc_ids,
            'N_border': N_border,
            'NP_sim': sim,
            'I_S_sim': None,
            'B_S_sim': None,
            'subgraph_idx': idx_tensor,
            'label': label,
            'seq': seq_tensor,
            'lengths': seq_len,
            'trip_features': trip_tensor,
            'y_log': y_log,
        }


def giftte_collate(batch):
    """
    Коллация для GIFTTEDataset.
    """
    subgraph_ids_list = [item['subgraph_ids'] for item in batch]
    cc_ids_list = [item['cc_ids'] for item in batch]
    N_border_list = [item['N_border'] for item in batch]
    NP_sim_list = [item['NP_sim'] for item in batch]
    I_S_sim_list = [item['I_S_sim'] for item in batch]
    B_S_sim_list = [item['B_S_sim'] for item in batch]
    subgraph_idx_list = [item['subgraph_idx'] for item in batch]
    label_list = [item['label'] for item in batch]

    seq_list = [item['seq'] for item in batch]
    lengths_list = [item['lengths'] for item in batch]
    trip_list = [item['trip_features'] for item in batch]
    y_log_list = [item['y_log'] for item in batch]

    # Графовые поля
    subgraph_ids_pad = torch.nn.utils.rnn.pad_sequence(
        subgraph_ids_list, batch_first=True, padding_value=global_config.PAD_VALUE
    )

    NP_sim_stack = torch.stack(NP_sim_list) if NP_sim_list[0] is not None else None
    I_S_sim_stack = torch.stack(I_S_sim_list) if I_S_sim_list[0] is not None else None
    B_S_sim_stack = torch.stack(B_S_sim_list) if B_S_sim_list[0] is not None else None

    cc_ids_stack = torch.stack(cc_ids_list)
    B, max_n_cc, _ = cc_ids_stack.shape
    cc_ids_reshaped = cc_ids_stack.view(B * max_n_cc, -1)
    ind_cc = (torch.sum(torch.abs(cc_ids_reshaped), dim=0) != 0)
    cc_ids_trimmed = cc_ids_reshaped[:, ind_cc].view(B, max_n_cc, -1)

    if N_border_list[0] is not None:
        N_border_stack = torch.stack(N_border_list)
        nb_reshaped = N_border_stack.view(B * max_n_cc, -1)
        ind_nb = (torch.sum(torch.abs(nb_reshaped), dim=0) != 0)
        N_border_trimmed = nb_reshaped[:, ind_nb].view(B, max_n_cc, -1)
    else:
        N_border_trimmed = None

    idx_tensor = torch.stack(subgraph_idx_list)
    label_tensor = torch.stack(label_list).squeeze()

    graph_batch = {
        'subgraph_ids': subgraph_ids_pad,
        'cc_ids': cc_ids_trimmed,
        'N_border': N_border_trimmed,
        'NP_sim': NP_sim_stack,
        'I_S_sim': I_S_sim_stack,
        'B_S_sim': B_S_sim_stack,
        'subgraph_idx': idx_tensor,
        'label': label_tensor,
    }

    # Тайловые поля – паддинг последовательностей
    max_len = max(s.shape[0] for s in seq_list)
    feat_dim = seq_list[0].shape[1]
    padded_seq = torch.zeros(len(seq_list), max_len, feat_dim, dtype=torch.float32)
    for i, s in enumerate(seq_list):
        if s.shape[0] > 0:
            padded_seq[i, :s.shape[0], :] = s

    lengths_tensor = torch.stack(lengths_list)
    trip_tensor = torch.stack(trip_list)
    y_log_tensor = torch.stack(y_log_list)

    return {
        'graph': graph_batch,
        'seq': padded_seq,
        'lengths': lengths_tensor,
        'trip_features': trip_tensor,
        'y_log': y_log_tensor,
    }