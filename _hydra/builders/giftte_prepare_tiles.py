#!/usr/bin/env python3
"""
builders/giftte_prepare_tiles.py
==============================
Добавляет ТАЙЛОВУЮ половину датасета поверх готового графового: ``index.csv`` и
по одному ``.npz`` на поездку с ``tile_features`` и ``trip_features``. Нужна для
полного GIF-TTE (``model.use_tiles: true``, ``experiment=giftte``).

Сначала соберите графовую часть — ``giftte_prepare_graph.py``: этот скрипт читает
``<out-dir>/graph/subgraphs.pth``, чтобы взять оттуда список поездок (колонка
trip_id) и выдать ``index.csv`` ровно по ним. Тогда стыковка в движке идёт по
trip_id, а не по порядку строк.

ВАЖНО про полноту признаков
---------------------------
Настоящие тайловые признаки GIF-TTE строит ``vec_npz.py`` из векторных тайлов
(``.mbtiles``): дорожная сеть, рельсы, переходы, здания, зелень по тайлам
маршрута. Это пример для выгрузки Rome, где тайлов нет, поэтому здесь доступен только источник
``geometry``: 12 базовых признаков, которые выводятся из самой траектории
(направление, длина шага, повороты, прогресс по маршруту). Картографических
слоёв в них нет.

Такой датасет годится для проверки пайплайна, но не для измерения качества
GIF-TTE: смысл модели — слияние графовой ветки с картографической, а она здесь
пустая.

Пример:
    python builders/giftte_prepare_tiles.py \\
        --raw-dir /path/to/rome --out-dir data/giftte_data_rome \\
        --city rome --source geometry
"""

from __future__ import annotations

import argparse
import ast
import csv
import sys
from pathlib import Path

import numpy as np

from giftte_common import add_graph_arguments, log, report, resolve_raw

BASE_FEATURE_NAMES = [
    "dir_x", "dir_y", "step_l1_log", "step_euclid_log", "repeated",
    "turn_cos", "turn_sin", "is_sharp_turn",
    "progress_idx", "remaining_idx", "progress_l1", "remaining_l1",
]


def geometry_tile_features(coords: np.ndarray) -> np.ndarray:
    """Геометрические признаки последовательности точек маршрута.

    Это подмножество SELECTED_BASE_FEATURES из vec_npz.py, которое выводится из самой
    траектории. Картографических слоёв (дороги/рельсы/здания/зелень) здесь нет — их
    даёт только разбор векторных тайлов.
    """
    n = len(coords)
    steps = np.zeros_like(coords)
    steps[1:] = coords[1:] - coords[:-1]
    step_l1 = np.abs(steps).sum(axis=1)
    step_euclid = np.linalg.norm(steps, axis=1)

    norm = np.linalg.norm(steps, axis=1, keepdims=True)
    direction = np.divide(steps, norm, out=np.zeros_like(steps), where=norm > 0)

    turn_cos = np.ones(n, dtype=np.float64)
    turn_sin = np.zeros(n, dtype=np.float64)
    for i in range(1, n - 1):
        a, b = direction[i], direction[i + 1]
        turn_cos[i] = float(np.clip(a @ b, -1.0, 1.0))
        turn_sin[i] = float(a[0] * b[1] - a[1] * b[0])

    progress_idx = np.arange(n, dtype=np.float64) / max(n - 1, 1)
    cum = np.cumsum(step_l1)
    total = cum[-1] if cum[-1] > 0 else 1.0

    features = np.stack([
        direction[:, 0], direction[:, 1],
        np.log1p(step_l1 * 1e5), np.log1p(step_euclid * 1e5),
        np.zeros(n),                                   # repeated
        turn_cos, turn_sin, (np.abs(turn_sin) > 0.7).astype(np.float64),
        progress_idx, 1.0 - progress_idx,
        cum / total, 1.0 - cum / total,
    ], axis=1)
    return features.astype(np.float32)


def write_geometry_tiles(out_dir: Path, trips_csv: Path, kept_trips):
    """index.csv + .npz только из геометрии маршрута (без картографических слоёв)."""
    npz_dir = out_dir / "npz"
    npz_dir.mkdir(parents=True, exist_ok=True)

    coords_by_id = {}
    with open(trips_csv) as fin:
        for row in csv.DictReader(fin):
            coords_by_id[str(row["Id"])] = np.asarray(
                ast.literal_eval(row["Coordinates"]), dtype=np.float64)

    rows = []
    for trip_id, _nodes, target in kept_trips:
        coords = coords_by_id.get(trip_id)
        if coords is None or len(coords) < 2:
            continue
        tiles = geometry_tile_features(coords)
        trip_vec = np.concatenate([
            tiles.mean(axis=0), tiles.std(axis=0), [len(tiles), np.log1p(len(tiles))],
        ]).astype(np.float32)
        path = npz_dir / f"{trip_id}.npz"
        np.savez_compressed(path, tile_features=tiles, trip_features=trip_vec)
        # В index.csv путь пишем относительно самого index.csv: PrecomputedTripDataset
        # резолвит такие пути от каталога индекса. Это делает датасет переносимым и
        # не ломается при относительном --out-dir (абсолютный путь из относительного
        # --out-dir резолвился бы повторно и удваивался).
        rows.append((trip_id, path.relative_to(out_dir), target))

    with open(out_dir / "index.csv", "w", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(["file_name", "npz_path", "target_sec"])
        for trip_id, path, target in rows:
            writer.writerow([trip_id, path, f"{target:.1f}"])
    log(f"[tiles] записано {len(rows)} .npz только из геометрии маршрута "
        f"({len(BASE_FEATURE_NAMES)} признаков на тайл, картографических слоёв нет)")


# --------------------------------------------------------------------------- main


def read_trip_ids(graph_dir: Path):
    """Поездки из subgraphs.pth: (trip_id, метка). Порядок — как в файле."""
    path = graph_dir / "subgraphs.pth"
    if not path.is_file():
        sys.exit(f"Не найден {path}. Сначала соберите графовую часть: "
                 f"builders/prepare_rome_graph.py")
    kept = []
    for line in open(path):
        parts = line.strip().split("\t")
        if len(parts) < 4:
            sys.exit(f"{path}: нет 4-й колонки trip_id. Пересоберите графовую часть "
                     f"свежим prepare_rome_graph.py — без trip_id стыковка пойдёт "
                     f"по порядку строк.")
        kept.append((parts[3], None, float(parts[1])))
    log(f"[tiles] поездок в subgraphs.pth: {len(kept)}")
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_graph_arguments(parser)
    parser.add_argument("--source", default="geometry", choices=["geometry"],
                        help="источник тайловых признаков. geometry — только геометрия "
                             "маршрута, без картографических слоёв (тайлов в выгрузке нет)")
    args = parser.parse_args()

    graph_dir = args.out_dir / "graph"
    kept = read_trip_ids(graph_dir)

    log("[tiles] ВНИМАНИЕ: source=geometry — картографических слоёв в признаках нет. "
        "Для оценки качества GIF-TTE нужны векторные тайлы (vec_npz.py); без них "
        "используйте experiment=giftte_graph.")
    write_geometry_tiles(
        args.out_dir,
        resolve_raw(args.raw_dir, "trips", args.city, args.trips),
        kept)

    report(args.out_dir, graph_dir, needs_tiles=True, log=log)
    log(f"\nЗапуск: python train.py experiment=giftte city={args.city} "
        f"dataset.base_dir={args.out_dir.parent.resolve()}")


if __name__ == "__main__":
    main()
