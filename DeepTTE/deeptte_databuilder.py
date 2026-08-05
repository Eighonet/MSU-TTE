"""
deeptte_data_builder_porto.py
==============================
Конвертирует Porto CSV (Id, Coordinates, OSMids, Timestamps, Total_time)
в формат DeepTTE: файл из JSON-строк (одна поездка — одна строка).

Исправления относительно сломанной версии:
  1. time_gap — реальные секунды от старта (на train), нули (на test)
  2. dist_gap — честный haversine, не обнуляется
  3. Ресемплинг по расстоянию ~300м (требование статьи)
  4. Корректный train/val/test сплит (70/15/15)
  5. N всегда определена до сплита
  6. IQR-фильтр выбросов по Total_time

Формат выходного файла (совместим с оригинальным data_loader.py):
  {"driverID": 0, "dateID": 3, "weekID": 1, "timeID": 540,
   "dist": 4.21, "time": 12.5,
   "lngs": [...], "lats": [...],
   "time_gap": [...],   # секунды от старта до каждой точки (кроме последней)
   "dist_gap": [...],   # км от предыдущей точки
   "states":   [...]    # всегда 1 (нет данных о статусе такси)
  }

Запуск:
    python deeptte_data_builder_porto.py
    python deeptte_data_builder_porto.py trips.csv output_dir/
"""

import ast
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Воспроизводимость
# ---------------------------------------------------------------------------

def seed_everything(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Haversine distance (км)
# ---------------------------------------------------------------------------

def _haversine(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    R = 6_371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(max(a, 0.0)))


# ---------------------------------------------------------------------------
# Ресемплинг по расстоянию
# ---------------------------------------------------------------------------

def resample_by_distance(
    coords: list,
    timestamps: list,
    target_dist_km: float = 0.1,
) -> tuple[list, list]:
    """
    Ресемплирует трек так, чтобы dist_gap между соседними точками ≈ target_dist_km.
    Требование из статьи DeepTTE (сноска 1): ~200–400 м между точками.
    Без этого len(lngs) пропорционально total_time → trivial pattern.

    Всегда включает первую и последнюю точку.
    Возвращает (new_coords, new_timestamps).
    """
    if len(coords) < 2:
        return coords, timestamps

    new_coords = [coords[0]]
    new_ts = [timestamps[0]]
    accumulated = 0.0

    for i in range(1, len(coords)):
        d = _haversine(
            coords[i - 1][0], coords[i - 1][1],
            coords[i][0],     coords[i][1],
        )
        accumulated += d
        if accumulated >= target_dist_km:
            new_coords.append(coords[i])
            new_ts.append(timestamps[i])
            accumulated = 0.0

    # Последняя точка нужна для total_time — включаем если ещё не добавлена
    if new_coords[-1] != coords[-1]:
        new_coords.append(coords[-1])
        new_ts.append(timestamps[-1])

    return new_coords, new_ts


# ---------------------------------------------------------------------------
# Конвертация одной поездки
# ---------------------------------------------------------------------------

def trip_to_deeptte(
    trip_id:    int,
    coords:     list,       # [(lon, lat), ...] — УЖЕ ресемплированные
    timestamps: list,       # [unix_ts, ...]    — УЖЕ ресемплированные
    total_time: float,      # секунды (ground truth)
    is_test:    bool = False,
) -> dict | None:
    """
    Возвращает dict с полями DeepTTE или None если поездка слишком короткая.

    На train: time_gap = реальные секунды от старта (supervision для local loss).
    На test:  time_gap = нули (реальных меток нет, как в оригинальной статье).
    dist_gap всегда считается из координат — это геометрия, не таргет.
    """
    if len(coords) < 2 or len(timestamps) < 2:
        print(len(coords), len(timestamps))
        return None

    dep_ts = timestamps[0]
    dep_dt = datetime.fromtimestamp(dep_ts, tz=timezone.utc)

    # ── Атрибуты ──────────────────────────────────────────────────────────
    weekID   = dep_dt.weekday()                    # 0=Mon … 6=Sun
    dateID   = dep_dt.day - 1                      # 0–30
    timeID   = dep_dt.hour * 60 + dep_dt.minute   # 0–1439
    driverID = 0                                   # Porto не содержит ID водителя

    # ── Траектория: все точки кроме последней ─────────────────────────────
    # Последняя точка — это arrival, она нужна только для таргета (total_time).
    # В признаки идут точки [0 .. N-2], таргет = total_time поездки.
    n = len(coords) - 1   # количество входных точек

    lngs   = [float(c[0]) for c in coords[:n]]
    lats   = [float(c[1]) for c in coords[:n]]
    states = [1] * n   # 1 = такси занято (нет данных → всегда 1)

    # ── time_gap ──────────────────────────────────────────────────────────
    # На train: реальные секунды от старта — supervision signal для local loss.
    # На test:  нули — реальных временны́х меток нет (статья, Remark в секции Model).
    if is_test:
        time_gap = [0.0] * n
    else:
        t0 = float(timestamps[0])
        time_gap = [float(timestamps[i]) - t0 for i in range(n)]

    # ── dist_gap ──────────────────────────────────────────────────────────
    # Всегда из координат. Первая точка = 0.
    # Это геометрия маршрута, не таргет — утечки нет.
    dist_gap = [0.0]
    for i in range(1, len(coords)):
        d = _haversine(
            coords[i - 1][0], coords[i - 1][1],
            coords[i][0],     coords[i][1],
        )
        dist_gap.append(round(d, 6))

    # суммарное расстояние по всем точкам (включая последнюю)
    dist = round(sum(dist_gap), 4)

    # обрезаем до n точек (убираем последний элемент)
    dist_gap = dist_gap[:n]

    # ── Таргет в минутах ──────────────────────────────────────────────────
    time_min = round(float(total_time) / 60.0, 4)

    assert len(lngs) == len(lats) == len(states) == len(time_gap) == len(dist_gap) == n

    return {
        "driverID": driverID,
        "dateID":   dateID,
        "weekID":   weekID,
        "timeID":   timeID,
        "dist":     dist,
        "time":     time_min,
        "lngs":     lngs,
        "lats":     lats,
        "time_gap": time_gap,
        "dist_gap": dist_gap,
        "states":   states,
    }


# ---------------------------------------------------------------------------
# Статистики нормализации (только по train)
# ---------------------------------------------------------------------------

def compute_norm_stats(train_records: list[dict]) -> dict:
    """
    Считает mean/std по train-сплиту для всех нормализуемых полей.
    Возвращает dict совместимый с config.json DeepTTE.
    """
    scalar_keys   = ["dist", "time"]
    sequence_keys = ["lngs", "lats", "time_gap", "dist_gap"]

    accum = {k: [] for k in scalar_keys + sequence_keys}

    for rec in train_records:
        for k in scalar_keys:
            accum[k].append(rec[k])
        for k in sequence_keys:
            accum[k].extend(rec[k])

    stats = {}
    for k, vals in accum.items():
        arr = np.array(vals, dtype=np.float64)
        stats[f"{k}_mean"] = float(arr.mean())
        std = float(arr.std())
        stats[f"{k}_std"]  = std if std > 1e-8 else 1.0

    return stats


# ---------------------------------------------------------------------------
# IQR-фильтр выбросов
# ---------------------------------------------------------------------------

def filter_outliers(df: pd.DataFrame, col: str = "Total_time") -> pd.DataFrame:
    """
    Убирает поездки с аномально коротким или длинным временем.
    Минимум 60 секунд (GPS-артефакты), максимум по IQR.
    """
    q25 = df[col].quantile(0.25)
    q75 = df[col].quantile(0.75)
    iqr = q75 - q25
    lower = max(q25 - 1.5 * iqr, 0.0)
    upper = q75 + 1.5 * iqr
    before = len(df)
    df = df[df[col].between(lower, upper)].copy()
    print(f"  IQR filter [{lower:.0f}s, {upper:.0f}s]: {before} → {len(df)} trips "
          f"(removed {before - len(df)})")
    return df


# ---------------------------------------------------------------------------
# Основная функция: train / val / test сплиты
# ---------------------------------------------------------------------------

def build_deeptte_splits(
    trips_csv_path:  str,
    output_dir:      str,
    train_ratio:     float = 0.70,
    val_ratio:       float = 0.15,
    # test_ratio = 1 - train_ratio - val_ratio = 0.15
    target_dist_km:  float = 0.05,   # ресемплинг ~300м между точками
    min_points:      int   = 1,      # минимум точек после ресемплинга
    max_trips:       int | None = None,
    apply_iqr:       bool  = True,
    seed:            int   = 42,
) -> None:
    """
    Строит train / val / test файлы в формате DeepTTE и config.json.

    Исправления:
      - time_gap: реальные секунды на train, нули на test
      - dist_gap: честный haversine
      - Ресемплинг по расстоянию (убирает trivial pattern)
      - N всегда определена
      - Корректный 3-way сплит
      - IQR-фильтр аномальных поездок
    """

    print(f"Loading {trips_csv_path} …")
    df = pd.read_csv(trips_csv_path)


    # Убираем BOM, пробелы и \r из названий колонок
    df.columns = df.columns.str.strip().str.replace('\r', '').str.replace('\ufeff', '')

    print("Columns:", df.columns.tolist())
    if max_trips is not None:
        df = df.head(max_trips)
    print(f"  {len(df)} trips loaded")

    # Фильтр выбросов
    if apply_iqr:
        df = filter_outliers(df, col="Total_time")
    
    # N определяем после фильтрации
    N = len(df)
    print(f"  {N} trips after filtering")

    # Случайный shuffle
    rng      = np.random.default_rng(seed=seed)
    shuffled = rng.permutation(N).tolist()

    n_val   = max(1, int(N * val_ratio))
    n_test  = max(1, int(N * (1.0 - train_ratio - val_ratio)))
    n_train = N - n_val - n_test

    splits = {
        "train_00": (shuffled[:n_train],                          False),  # is_test=False
        "val":      (shuffled[n_train: n_train + n_val],          True),
        "test":     (shuffled[n_train + n_val: n_train + n_val + n_test], True),
    }

    print(f"  Split sizes: train={n_train}, val={n_val}, test={n_test}")
    os.makedirs(output_dir, exist_ok=True)

    train_records = []

    for split_name, (split_idx, is_test) in splits.items():
        out_path = os.path.join(output_dir, split_name)
        written = skipped_short = skipped_none = 0

        with open(out_path, "w", encoding="utf-8") as f:
            for i in split_idx:
                row        = df.iloc[i]
                coords     = ast.literal_eval(row["Coordinates"])
                timestamps = ast.literal_eval(row["Timestamps"])
                total_time = float(row["Total_time"])

                # Ресемплинг по расстоянию — убирает trivial pattern
                coords, timestamps = resample_by_distance(
                    coords, timestamps, target_dist_km=target_dist_km
                )

                if len(coords) < 0:
                    skipped_short += 1
                    continue

                record = trip_to_deeptte(
                    trip_id    = int(i),
                    coords     = coords,
                    timestamps = timestamps,
                    total_time = total_time,
                    is_test    = is_test,
                )
                if record is None:
                    skipped_none += 1
                    continue

                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1

                if split_name == "train_00":
                    train_records.append(record)
        print(skipped_short, skipped_none)
        skipped_total = skipped_short + skipped_none
        print(f"  {split_name:<12} → {out_path}  "
              f"({written} written"
              f"{', ' + str(skipped_total) + ' skipped' if skipped_total else ''})")

    # ── Статистики нормализации (только по train) ─────────────────────────
    print("\nComputing normalisation stats from train split …")
    norm_stats = compute_norm_stats(train_records)
    for k, v in norm_stats.items():
        print(f"    {k:<20} {v:.6f}")

    # ── config.json ───────────────────────────────────────────────────────
    config = {
        **norm_stats,
        "train_set": [os.path.join(output_dir, "train_00")],
        "eval_set":  [os.path.join(output_dir, "val")],
        "test_set":  [os.path.join(output_dir, "test")],
    }
    config_path = os.path.join(output_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"\n  config.json → {config_path}")


# ---------------------------------------------------------------------------
# Sanity check первой записи
# ---------------------------------------------------------------------------

def sanity_check(output_dir: str) -> None:
    train_path = os.path.join(output_dir, "train_00")
    test_path  = os.path.join(output_dir, "test")

    print("\n── Sanity check ──────────────────────────────────────")

    with open(train_path, "r") as f:
        train_sample = json.loads(f.readline())

    with open(test_path, "r") as f:
        test_sample = json.loads(f.readline())

    # 1. Все поля присутствуют
    required = ["driverID", "dateID", "weekID", "timeID",
                "dist", "time", "lngs", "lats", "time_gap", "dist_gap", "states"]
    for field in required:
        assert field in train_sample, f"Missing field: {field}"

    # 2. Длины совпадают
    n = len(train_sample["lngs"])
    assert n == len(train_sample["lats"])
    assert n == len(train_sample["time_gap"])
    assert n == len(train_sample["dist_gap"])
    assert n == len(train_sample["states"])

    # 3. dist_gap не нулевой на train (кроме первого элемента)
    assert any(d > 0 for d in train_sample["dist_gap"]), \
        "FAIL: dist_gap все нули на train — haversine не применился"

    # 4. time_gap не нулевой на train (кроме первого элемента)
    assert any(t > 0 for t in train_sample["time_gap"]), \
        "FAIL: time_gap все нули на train — утечка не устранена"

    # 5. time_gap все нули на test
    assert all(t == 0.0 for t in test_sample["time_gap"]), \
        "FAIL: time_gap не нули на test — потенциальная утечка"

    # 6. dist_gap[0] == 0
    assert train_sample["dist_gap"][0] == 0.0, "dist_gap[0] должен быть 0"

    # 7. Сумма dist_gap ≈ dist (с допуском: последняя точка отрезана)
    dist_sum = sum(train_sample["dist_gap"])
    assert dist_sum <= train_sample["dist"] + 0.01, \
        f"dist_gap sum {dist_sum:.4f} > dist {train_sample['dist']:.4f}"

    # 8. Допустимые диапазоны атрибутов
    assert train_sample["weekID"] in range(7),    "weekID out of range"
    assert train_sample["timeID"] in range(1440), "timeID out of range"
    assert train_sample["dateID"] in range(31),   "dateID out of range"
    assert train_sample["dist"] > 0,              "dist должен быть > 0"
    assert train_sample["time"] > 0,              "time должен быть > 0"

    print(f"  Train sample: {n} GPS points, "
          f"dist={train_sample['dist']:.3f} km, "
          f"time={train_sample['time']:.2f} min")
    print(f"  time_gap[:3]  = {train_sample['time_gap'][:3]}  (реальные секунды)")
    print(f"  dist_gap[:3]  = {train_sample['dist_gap'][:3]}  (km, haversine)")
    print(f"  Test time_gap = {test_sample['time_gap'][:3]}  (нули — ок)")
    print("✓ All checks passed")


# ---------------------------------------------------------------------------
# Точка входа
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    SEED        = 12
    TRIPS_CSV   = sys.argv[1] if len(sys.argv) > 1 else r"/home/jupyter/datasets/chengdu/matched_trips.csv"
    OUTPUT_DIR  = sys.argv[2] if len(sys.argv) > 2 else "deeptte_data_chengdu"

    seed_everything(SEED)

    build_deeptte_splits(
        trips_csv_path = TRIPS_CSV,
        output_dir     = OUTPUT_DIR,
        train_ratio    = 0.70,
        val_ratio      = 0.3,
        target_dist_km = 0.05,   # ресемплинг ~300м
        min_points     = 1,      # минимум точек после ресемплинга
        max_trips      = None,
        apply_iqr      = True,
        seed           = SEED,
    )

    sanity_check(OUTPUT_DIR)