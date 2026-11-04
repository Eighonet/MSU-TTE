"""
src/giftte/dataset.py
=====================
Датасет и коллация GIF-TTE: одна поездка = один подграф + одна последовательность
тайлов + вектор агрегированных признаков.

"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
from torch.utils.data import Dataset

from .subgnn.config import PAD_VALUE as DEFAULT_PAD_VALUE
from .tile_data import compress_sequence


class GIFTTEDataset(Dataset):
    """Склейка графовой и тайловой веток по согласованным позициям.

    ``graph_dataset`` и ``tile_dataset`` уже обрезаны до согласованных пар
    (обычно ``torch.utils.data.Subset``), поэтому здесь достаточно позиционного
    доступа — но соответствие всё равно проверяется по ``trip_ids``, если они
    известны.
    """

    def __init__(self, graph_dataset, tile_dataset=None, tile_scaler=None,
                 trip_scaler=None, max_seq_len: int = 256,
                 trip_ids: Optional[Sequence[str]] = None):
        self.graph_ds = graph_dataset
        self.tile_ds = tile_dataset
        self.tile_scaler = tile_scaler
        self.trip_scaler = trip_scaler
        self.max_seq_len = int(max_seq_len)
        self.trip_ids: Optional[List[str]] = list(trip_ids) if trip_ids is not None else None

        # tile_dataset=None — графовый режим (model.use_tiles: false): работает только
        # ветка SubGNN, а цель берётся из метки подграфа в subgraphs.pth.
        self.use_tiles = tile_dataset is not None

        if self.use_tiles and len(self.graph_ds) != len(self.tile_ds):
            raise ValueError(
                f"Графовая часть ({len(self.graph_ds)}) и тайловая ({len(self.tile_ds)}) "
                "имеют разную длину — стыковка сломана"
            )
        if self.trip_ids is not None and len(self.trip_ids) != len(self.graph_ds):
            raise ValueError(
                f"trip_ids ({len(self.trip_ids)}) не совпадает с размером датасета "
                f"({len(self.graph_ds)})"
            )

    def __len__(self) -> int:
        return len(self.graph_ds)

    def __getitem__(self, idx: int):
        subgraph_ids, cc_ids, _N_border, sim, _i_s, _b_s, idx_tensor, label = self.graph_ds[idx]

        item = {
            "subgraph_ids": subgraph_ids,
            "cc_ids": cc_ids,
            "NP_sim": sim,
            "I_S_sim": None,
            "B_S_sim": None,
            "subgraph_idx": idx_tensor,
        }

        if not self.use_tiles:
            # Цель — метка подграфа (время поездки в секундах) из subgraphs.pth.
            y_sec = label.reshape(1).float()
            item["y_sec"] = y_sec
            item["y_log"] = torch.log1p(y_sec)
            return item

        tile_sample = self.tile_ds[idx]
        if self.trip_ids is not None and tile_sample["name"] != self.trip_ids[idx]:
            raise RuntimeError(
                f"Рассинхрон на позиции {idx}: ожидалась поездка "
                f"{self.trip_ids[idx]!r}, тайловая часть отдала {tile_sample['name']!r}"
            )

        x = compress_sequence(tile_sample["x"].numpy(), self.max_seq_len)
        trip = tile_sample["trip_features"].numpy()
        if self.tile_scaler is not None:
            x = self.tile_scaler.transform(x)
        if self.trip_scaler is not None:
            trip = self.trip_scaler.transform(trip)

        item.update({
            "seq": torch.from_numpy(x),
            "lengths": torch.tensor(x.shape[0], dtype=torch.long),
            "trip_features": torch.from_numpy(trip),
            "y_log": tile_sample["y"].clone().detach(),
            "y_sec": tile_sample["y_sec"].clone().detach(),
        })
        return item


def giftte_collate(batch, pad_value: int = DEFAULT_PAD_VALUE):
    """Коллация GIFTTEDataset.

    ``pad_value`` передаётся аргументом (через ``functools.partial``), а не
    читается из глобального модуля ``config``: так коллация работает и в
    форк-воркерах DataLoader, не завися от порядка импортов.
    """
    subgraph_ids_pad = torch.nn.utils.rnn.pad_sequence(
        [item["subgraph_ids"] for item in batch], batch_first=True, padding_value=pad_value
    )

    def _stack_optional(key):
        values = [item[key] for item in batch]
        return torch.stack(values) if values[0] is not None else None

    cc_ids_stack = torch.stack([item["cc_ids"] for item in batch])
    B, max_n_cc, _ = cc_ids_stack.shape
    cc_ids_reshaped = cc_ids_stack.view(B * max_n_cc, -1)
    keep_cc = (torch.sum(torch.abs(cc_ids_reshaped), dim=0) != 0)
    cc_ids_trimmed = cc_ids_reshaped[:, keep_cc].view(B, max_n_cc, -1)

    # N_border в батч не кладём: SubGNN.encode_subgraph его не принимает и берёт
    # границы компонент из собственных self.{train,val,test}_N_border.
    graph_batch = {
        "subgraph_ids": subgraph_ids_pad,
        "cc_ids": cc_ids_trimmed,
        "NP_sim": _stack_optional("NP_sim"),
        "I_S_sim": _stack_optional("I_S_sim"),
        "B_S_sim": _stack_optional("B_S_sim"),
        "subgraph_idx": torch.stack([item["subgraph_idx"] for item in batch]),
    }

    out = {
        "graph": graph_batch,
        "y_log": torch.stack([item["y_log"] for item in batch]),
        "y_sec": torch.stack([item["y_sec"] for item in batch]),
    }

    # В графовом режиме тайловых полей в элементах просто нет.
    if "seq" not in batch[0]:
        return out

    seq_list = [item["seq"] for item in batch]
    max_len = max(s.shape[0] for s in seq_list)
    feat_dim = seq_list[0].shape[1]
    padded_seq = torch.zeros(len(seq_list), max_len, feat_dim, dtype=torch.float32)
    for i, s in enumerate(seq_list):
        if s.shape[0] > 0:
            padded_seq[i, :s.shape[0], :] = s

    out["seq"] = padded_seq
    out["lengths"] = torch.stack([item["lengths"] for item in batch])
    out["trip_features"] = torch.stack([item["trip_features"] for item in batch])
    return out
