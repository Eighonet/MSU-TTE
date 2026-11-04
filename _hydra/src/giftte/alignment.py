"""
src/giftte/alignment.py
=======================
Стыковка графовой и тайловой веток по одной и той же поездке.

Контракт
--------
Сплиты берутся из ``subgraphs.pth`` (у него уже есть колонка train/val/test)

Cтыковка возможна в двух режимах:

``by_id``
    В ``subgraphs.pth`` есть 4-я колонка с идентификатором поездки, совпадающим
    с ``file_name`` из ``index.csv``. Порядок строк не важен, лишние строки с
    любой стороны отбрасываются с явным логом. Это рекомендуемый режим.

``positional``
    4-й колонки нет. Тогда считаем, что строка i в ``subgraphs.pth`` — это
    строка i в ``index.csv`` (оба файла собраны одним билдером по одному и тому
    же списку поездок). Контракт проверяется жёстко: число строк обязано
    совпадать, иначе — ошибка с объяснением, а не молчаливое обрезание.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from typing import Dict, List, Optional, Sequence

SPLITS = ("train", "val", "test")


@dataclass
class SplitAlignment:
    """Согласованные позиции одной пары сплитов."""

    split: str
    graph_positions: List[int] = field(default_factory=list)
    tile_positions: List[int] = field(default_factory=list)
    trip_ids: Optional[List[str]] = None

    def __len__(self) -> int:
        return len(self.graph_positions)

    def filtered(self, keep_tile_positions) -> "SplitAlignment":
        """Оставляет только пары, чья тайловая строка попала в keep (отсев выбросов)."""
        keep = set(int(p) for p in keep_tile_positions)
        graph, tile, ids = [], [], [] if self.trip_ids is not None else None
        for k, (g, t) in enumerate(zip(self.graph_positions, self.tile_positions)):
            if t in keep:
                graph.append(g)
                tile.append(t)
                if ids is not None:
                    ids.append(self.trip_ids[k])
        return SplitAlignment(self.split, graph, tile, ids)


@dataclass
class SubgraphRow:
    nodes: List[int]
    label: float
    split: str
    position_in_split: int
    trip_id: Optional[str]


def parse_subgraph_lines(subgraphs_path) -> List[SubgraphRow]:
    """Единственный парсер ``subgraphs.pth`` в проекте.

    Формат строки: ``nodes \\t label \\t split[ \\t trip_id]``, где nodes — узлы через
    дефис, label — время поездки в секундах, split — train/val/test.

    Этим же парсером пользуется вендоренный ``subgraph_utils.read_subgraphs``:
    правила пропуска битых строк обязаны совпадать до строчки, иначе нумерация
    подграфов в SubGNN разъедется с нумерацией в стыковке.
    """
    path = Path(subgraphs_path)
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл подграфов: {path}")

    rows: List[SubgraphRow] = []
    counters = {split: 0 for split in SPLITS}
    with open(path) as fin:
        for line in fin:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            nodes = [int(n) for n in parts[0].split("-") if n != ""]
            if not nodes:
                continue
            split = parts[2].strip()
            if split not in counters:
                continue
            trip_id = parts[3].strip() if len(parts) > 3 and parts[3].strip() else None
            rows.append(SubgraphRow(nodes, float(parts[1]), split,
                                    counters[split], trip_id))
            counters[split] += 1
    if not rows:
        raise ValueError(f"{path}: не удалось прочитать ни одной строки подграфа")
    return rows


def read_subgraph_rows(subgraphs_path) -> List[SubgraphRow]:
    """Совместимое имя: строки ``subgraphs.pth`` в порядке файла."""
    return parse_subgraph_lines(subgraphs_path)


def build_graph_only_alignment(subgraphs_path, log=print):
    """Вырожденная «стыковка» для графового режима: стыковать не с чем.

    Возвращает ``(alignment, labels)``, где ``labels`` — метки всех строк
    ``subgraphs.pth`` в порядке файла, а ``tile_positions`` указывают на эти
    строки. Так отсев выбросов по IQR работает без изменений: ему нужен лишь
    массив целевых значений и позиции в нём.
    """
    rows = parse_subgraph_lines(subgraphs_path)
    alignment = {split: SplitAlignment(split) for split in SPLITS}
    labels = np.empty(len(rows), dtype=np.float64)
    for position, row in enumerate(rows):
        item = alignment[row.split]
        item.graph_positions.append(row.position_in_split)
        item.tile_positions.append(position)
        labels[position] = row.label

    log("[align] графовый режим (без тайлов): " + ", ".join(
        f"{split}={len(alignment[split])}" for split in SPLITS))
    return alignment, labels


def build_alignment(subgraphs_path, tile_file_names: Sequence[str],
                    log=print) -> Dict[str, SplitAlignment]:
    """Возвращает согласованные пары позиций для каждого сплита."""
    rows = read_subgraph_rows(subgraphs_path)
    has_ids = all(row.trip_id is not None for row in rows)

    if has_ids:
        return _align_by_id(rows, tile_file_names, log)
    return _align_positionally(rows, tile_file_names, log)


def _align_by_id(rows: List[SubgraphRow], tile_file_names: Sequence[str],
                 log) -> Dict[str, SplitAlignment]:
    tile_index: Dict[str, int] = {}
    duplicates = 0
    for pos, name in enumerate(tile_file_names):
        if name in tile_index:
            duplicates += 1
            continue
        tile_index[name] = pos
    if duplicates:
        log(f"[align] в index.csv {duplicates} повторяющихся file_name — взята первая строка")

    alignment = {split: SplitAlignment(split, trip_ids=[]) for split in SPLITS}
    missing: List[str] = []
    for row in rows:
        tile_pos = tile_index.get(row.trip_id)
        if tile_pos is None:
            missing.append(row.trip_id)
            continue
        item = alignment[row.split]
        item.graph_positions.append(row.position_in_split)
        item.tile_positions.append(tile_pos)
        item.trip_ids.append(row.trip_id)

    if missing:
        log(f"[align] {len(missing)} подграфов без пары в index.csv "
            f"(первый: {missing[0]}) — отброшены")
    unused = len(tile_file_names) - sum(len(a) for a in alignment.values())
    if unused > 0:
        log(f"[align] {unused} поездок из index.csv не имеют подграфа — отброшены")

    log("[align] режим by_id: " + ", ".join(
        f"{split}={len(alignment[split])}" for split in SPLITS))
    return alignment


def _align_positionally(rows: List[SubgraphRow], tile_file_names: Sequence[str],
                        log) -> Dict[str, SplitAlignment]:
    if len(rows) != len(tile_file_names):
        raise ValueError(
            "Не удалось состыковать графовую и тайловую ветки.\n"
            f"  строк в subgraphs.pth : {len(rows)}\n"
            f"  строк в index.csv     : {len(tile_file_names)}\n"
            "Без 4-й колонки с trip_id стыковка возможна только позиционно, а она "
            "требует, чтобы оба файла описывали один и тот же список поездок в одном "
            "порядке. Добавьте в subgraphs.pth 4-ю колонку с file_name из index.csv "
            "(формат: nodes\\tlabel\\tsplit\\ttrip_id) — тогда порядок и полнота "
            "перестанут иметь значение."
        )

    alignment = {split: SplitAlignment(split) for split in SPLITS}
    for tile_pos, row in enumerate(rows):
        item = alignment[row.split]
        item.graph_positions.append(row.position_in_split)
        item.tile_positions.append(tile_pos)

    log("[align] режим positional (в subgraphs.pth нет колонки trip_id): " + ", ".join(
        f"{split}={len(alignment[split])}" for split in SPLITS))
    log("[align] рекомендуется добавить trip_id 4-й колонкой — стыковка станет "
        "независимой от порядка строк")
    return alignment


def check_split_sizes(alignment: Dict[str, SplitAlignment], subgnn, log=print) -> None:
    """Сверяет размеры сплитов с тем, что реально прочитал SubGNN."""
    expected = {
        "train": len(getattr(subgnn, "train_sub_G", []) or []),
        "val": len(getattr(subgnn, "val_sub_G", []) or []),
        "test": len(getattr(subgnn, "test_sub_G", []) or []),
    }
    for split, size in expected.items():
        positions = alignment[split].graph_positions
        if positions and max(positions) >= size:
            raise ValueError(
                f"Сплит '{split}': subgraphs.pth даёт позицию {max(positions)}, "
                f"а SubGNN прочитал только {size} подграфов. Скорее всего, "
                f"SubGNN и движок читают разные файлы subgraphs.pth."
            )
        log(f"[align] {split}: пар {len(positions)} из {size} подграфов SubGNN")
