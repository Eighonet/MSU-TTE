"""
WDR Data Builder
================
Converts raw trip CSV + road graph GeoJSON into the three input tensors
expected by the WDR model:

  graph_features  – dict[trip_idx -> torch.Tensor shape (seq_len, 73)]
                    Sequential (Recurrent branch): one vector per link in trip
  deep_input      – np.ndarray shape (N, 20)
                    Dense (Deep branch): trip-level real-valued features
                    [0:16]  trip features
                    [16:20] weather features (zeros if weather_csv_path=None)
  wide_input      – np.ndarray shape (N, 532)
                    Sparse (Wide branch): trip-level categorical one-hot features

Model dimensions:
  recurrent_input_size = 73
  deep_input_size      = 20
  wide_input_size      = 532   ← было 528, +64 origin zone, +64 dest zone (−4 padding)

Weather features (dims 16-19):
  [16] temperature_2m  (°C,  нормализовано / 40)
  [17] precipitation   (mm,  log1p / 3)
  [18] cloud_cover     (%,   / 100)
  [19] wind_speed_10m  (km/h / 100)
"""

import ast
import json
import math
import random
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch

try:
    from weather_lookup import WeatherLookup
    _WEATHER_AVAILABLE = True
except ImportError:
    _WEATHER_AVAILABLE = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

N_TIME_SLOTS  = 48
N_WEEKDAYS    = 7
N_HIGHWAY     = 8
N_LANES_BINS  = 5

# Пространственная сетка для origin/destination зон (Харбин)
LON_MIN, LON_MAX = 116.04, 116.90
LAT_MIN, LAT_MAX = 39.54, 40.3



PORTO_LON_MIN, PORTO_LON_MAX = -8.75, -8.50
PORTO_LAT_MIN, PORTO_LAT_MAX = 41.10, 41.25
N_ZONES_SIDE = 8                          # 8×8 = 64 зоны
N_ZONES      = N_ZONES_SIDE * N_ZONES_SIDE  # 64

# Wide layout:
#   [0:48]    time_slot one-hot        (48)
#   [48:55]   day_of_week one-hot      (7)
#   [55:63]   highway placeholder      (8)
#   [63:68]   lanes placeholder        (5)
#   [68:404]  cross time_slot×weekday  (336)
#   [404:468] origin_zone one-hot      (64)
#   [468:532] dest_zone one-hot        (64)
WIDE_DIM = 532

DEEP_DIM = 20
SEQ_DIM  = 73

HIGHWAY_TYPES = [
    "motorway", "trunk", "primary", "secondary",
    "tertiary", "residential", "service", "unclassified",
]

def seed_basic(seed=12):
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)


# torch random seed
def seed_everything(seed=12):
    # Добавить:
    random.seed(seed)  # ← пропущено!
    
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # ← добавить для multi-GPU
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Опционально: для полной воспроизводимости (может замедлить)
    # torch.use_deterministic_algorithms(True)  # ← агрессивная детерминированность
    
    # Для DataLoader workers:
    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)
    
    g = torch.Generator()
    g.manual_seed(seed)
    return seed_worker, g

# ---------------------------------------------------------------------------
# Road graph helpers
# ---------------------------------------------------------------------------

def load_road_graph(geojson_path: str) -> dict:
    with open(geojson_path, "r", encoding="utf-8") as f:
        gj = json.load(f)

    lookup = {}
    for feat in gj["features"]:
        p      = feat["properties"]
        coords = feat["geometry"]["coordinates"]
        p["_coords"]        = coords
        p["_length_coords"] = _haversine_path_length(coords)

        osmid  = str(p.get("osmid", ""))
        u      = str(p.get("u", ""))
        v      = str(p.get("v", ""))

        if osmid and osmid not in lookup:
            lookup[osmid] = p
        uv_key = f"{u}_{v}"
        if uv_key not in lookup:
            lookup[uv_key] = p

    return lookup


def _haversine(lon1, lat1, lon2, lat2) -> float:
    R = 6_371_000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return 2 * R * math.asin(math.sqrt(max(a, 0.0)))


def _haversine_path_length(coords: list) -> float:
    total = 0.0
    for i in range(len(coords) - 1):
        total += _haversine(coords[i][0], coords[i][1],
                            coords[i+1][0], coords[i+1][1])
    return total


def _resolve_edge(osm_id_field: str, lookup: dict) -> dict | None:
    key = osm_id_field.strip("'\" ")
    if key in lookup:
        return lookup[key]
    base = key.rsplit("_", 1)[0]
    if base in lookup:
        return lookup[base]
    return None


def _zone_index(lon: float, lat: float) -> int:
    """Возвращает индекс зоны [0, N_ZONES) для заданной точки."""
    col = int((lon - LON_MIN) / (LON_MAX - LON_MIN) * N_ZONES_SIDE)
    row = int((lat - LAT_MIN) / (LAT_MAX - LAT_MIN) * N_ZONES_SIDE)
    col = max(0, min(col, N_ZONES_SIDE - 1))
    row = max(0, min(row, N_ZONES_SIDE - 1))
    return row * N_ZONES_SIDE + col

# ---------------------------------------------------------------------------
# Feature extractors
# ---------------------------------------------------------------------------

def _highway_onehot(highway_val) -> np.ndarray:
    vec = np.zeros(N_HIGHWAY, dtype=np.float32)
    if isinstance(highway_val, list):
        highway_val = highway_val[0]
    htype = str(highway_val).lower() if highway_val else "unclassified"
    idx = HIGHWAY_TYPES.index(htype) if htype in HIGHWAY_TYPES else N_HIGHWAY - 1
    vec[idx] = 1.0
    return vec


def _lanes_onehot(lanes_val) -> np.ndarray:
    vec = np.zeros(N_LANES_BINS, dtype=np.float32)
    try:
        n = int(str(lanes_val).strip().split()[0])
    except Exception:
        n = 1
    idx = min(n - 1, N_LANES_BINS - 1)
    vec[idx] = 1.0
    return vec

def _parse_maxspeed(maxspeed_val) -> float:
    """
    Парсит maxspeed из OSM (может быть строкой '60', 'RU:urban', None).
    Возвращает значение в км/ч, нормализованное на 130.0.
    Если не удалось — возвращает 0.0 (нет данных).
    """
    if maxspeed_val is None:
        return 0.0
    s = str(maxspeed_val).strip().lower()
    # Стандартные теги OSM
    presets = {
        "ru:urban": 60, "ru:rural": 90, "ru:motorway": 110,
        "ru:living_zone": 20,
        "walk": 7, "none": 130,
    }
    if s in presets:
        return presets[s] / 130.0
    try:
        return float(s.split()[0]) / 130.0
    except (ValueError, IndexError):
        return 0.0

def _edge_sequential_features(edge_props: dict | None,
                               pos_norm: float = 0.0) -> np.ndarray:
    """
    Build a SEQ_DIM=73 vector for one link.
    Observed speed убран — используются только статические атрибуты ребра.
 
    Layout (73 dims):
      [0]     length_m        (log-norm: log1p(m) / 10)
      [1]     maxspeed        (км/ч / 130, 0 если нет данных)
      [2]     is_bridge
      [3]     is_oneway
      [4]     is_reversed
      [5:13]  highway one-hot (8)
      [13:18] lanes one-hot   (5)
      [18]    position_norm   (порядковый номер ребра / длина маршрута)
      [19:73] zeros (reserved)
    """
    vec = np.zeros(SEQ_DIM, dtype=np.float32)
    if edge_props is None:
        return vec
 
    length = edge_props.get("length") or edge_props.get("_length_coords") or 1.0
    vec[0] = 0.0
    vec[1] = _parse_maxspeed(edge_props.get("maxspeed"))
    vec[2] = 1.0 if str(edge_props.get("bridge", "")).lower() == "yes" else 0.0
    vec[3] = 1.0 if edge_props.get("oneway", False) else 0.0
    vec[4] = 1.0 if str(edge_props.get("reversed", "False")).lower() != "false" else 0.0
    vec[5:13]  = _highway_onehot(edge_props.get("highway"))
    vec[13:18] = _lanes_onehot(edge_props.get("lanes"))
    vec[18]    = 0.0 # позиция ребра в маршруте
 
    return vec


# ---------------------------------------------------------------------------
# Per-trip builders
# ---------------------------------------------------------------------------

def build_sequential_features(
    osm_ids: list[str],
    timestamps: list[int],
    lookup: dict,
) -> torch.Tensor:
    """
    Returns Tensor of shape (seq_len, SEQ_DIM=73).
 
    Observed speed убран — только статические атрибуты рёбер из дорожного графа:
      length, maxspeed, bridge, oneway, reversed, highway type, lanes, position.
    timestamps передаётся для совместимости сигнатуры, не используется.
    """
    link_features = []
    n = len(osm_ids)
 
    for i, osm_id in enumerate(osm_ids):
        edge = _resolve_edge(osm_id, lookup)
        # Позиция ребра в маршруте: 0.0 (старт) … 1.0 (финиш)
        pos_norm = i / max(n - 1, 1)
        link_features.append(_edge_sequential_features(edge, pos_norm))
 
    if not link_features:
        link_features = [np.zeros(SEQ_DIM, dtype=np.float32)]
 
    return torch.tensor(np.stack(link_features), dtype=torch.float32)


def build_deep_features(
    coords:        list[tuple],
    timestamps:    list[int],
    total_time:    float,
    osm_ids:       list[str],
    lookup:        dict,
    weather_lookup = None,
) -> np.ndarray:
    """
    Returns ndarray of shape (DEEP_DIM=20,).

    Layout:
      [0]   origin_zone_norm   (zone_index / N_ZONES, грубое пространственное положение старта)
      [1]   dest_zone_norm     (zone_index / N_ZONES, грубое пространственное положение финиша)
      [2]   delta_lon_norm     ((end_lon - start_lon) / lon_range, направление поездки)
      [3]   delta_lat_norm     ((end_lat - start_lat) / lat_range, направление поездки)
      [4]   crow_fly_distance_km
      [5]   total_route_length_km
      [6]   num_links               (norm / 100)
      [7]   log1p(crow_fly_m) / 10
      [8]   month_norm              (month / 12)
      [9]   num_coords_norm         (len(coords) / 100)
      [10]  hour_of_day             (norm 0-1)
      [11]  day_of_week             (norm 0-1)
      [12]  departure_unix_normalised
      [13]  straightness_ratio
      [14]  start_end_bearing_sin
      [15]  start_end_bearing_cos
      ── weather (zeros if weather_lookup=None) ──
      [16]  temperature_2m          (°C / 40)
      [17]  precipitation           (log1p(mm) / 3)
      [18]  cloud_cover             (% / 100)
      [19]  wind_speed_10m          (km/h / 100)
    """
    vec = np.zeros(DEEP_DIM, dtype=np.float32)

    if not coords:
        return vec

    start_lon, start_lat = coords[0]
    end_lon,   end_lat   = coords[-1]

    crow_fly_m = _haversine(start_lon, start_lat, end_lon, end_lat)

    route_length_m = 0.0
    for oid in osm_ids:
        edge = _resolve_edge(oid, lookup)
        if edge:
            route_length_m += float(edge.get("length") or edge.get("_length_coords") or 0.0)

    if route_length_m == 0.0:
        for i in range(len(coords) - 1):
            route_length_m += _haversine(coords[i][0], coords[i][1],
                                         coords[i+1][0], coords[i+1][1])

    dep_ts = timestamps[0]
    dep_dt = datetime.utcfromtimestamp(dep_ts)
    hour   = dep_dt.hour + dep_dt.minute / 60.0
    dow    = dep_dt.weekday()

    straightness = (crow_fly_m / route_length_m) if route_length_m > 0 else 1.0

    bearing = math.atan2(
        math.sin(math.radians(end_lon - start_lon)) * math.cos(math.radians(end_lat)),
        math.cos(math.radians(start_lat)) * math.sin(math.radians(end_lat))
        - math.sin(math.radians(start_lat)) * math.cos(math.radians(end_lat))
        * math.cos(math.radians(end_lon - start_lon))
    )

    lon_range = LON_MAX - LON_MIN  # 0.5 deg
    lat_range = LAT_MAX - LAT_MIN  # 0.45 deg

    # ── Trip features [0:16] ──────────────────────────────────────────────
    vec[0]  = _zone_index(start_lon, start_lat) / N_ZONES        # грубый индекс зоны старта
    vec[1]  = _zone_index(end_lon,   end_lat)   / N_ZONES        # грубый индекс зоны финиша
    vec[2]  = (end_lon - start_lon) / lon_range                  # delta lon (направление)
    vec[3]  = (end_lat - start_lat) / lat_range                  # delta lat (направление)
    vec[4]  = crow_fly_m / 1000.0
    vec[5]  = 0.0
    vec[6]  = 0.0
    vec[7]  = math.log1p(crow_fly_m) / 10.0
    vec[8]  = dep_dt.month / 12.0
    vec[9]  = 0.0
    vec[10] = hour / 24.0
    vec[11] = dow / 6.0
    vec[12] = (dep_ts % 86400) / 86400.0
    vec[13] = min(straightness, 1.0)
    vec[14] = math.sin(bearing)
    vec[15] = math.cos(bearing)

    # ── Weather features [16:20] ──────────────────────────────────────────
    if weather_lookup is not None:
        mid_lon = (start_lon + end_lon) / 2.0
        mid_lat = (start_lat + end_lat) / 2.0
        w = weather_lookup.get_normalized(mid_lon, mid_lat, int(dep_ts))
        n = min(len(w), 4)
        vec[16: 16 + n] = w[:n]

    return vec


def build_wide_features(
    timestamps: list[int],
    start_lon: float,
    start_lat: float,
    end_lon: float,
    end_lat: float,
) -> np.ndarray:
    """
    Returns ndarray of shape (WIDE_DIM=532,).

    Layout:
      [0:48]    time_slot one-hot        (30-min buckets, 48)
      [48:55]   day_of_week one-hot      (7)
      [55:63]   highway type placeholder (8, zeros)
      [63:68]   lanes placeholder        (5, zeros)
      [68:404]  cross: time_slot×weekday (48×7 = 336)
      [404:468] origin_zone one-hot      (N_ZONES = 64)
      [468:532] dest_zone one-hot        (N_ZONES = 64)
    """
    vec = np.zeros(WIDE_DIM, dtype=np.float32)

    dep_ts = timestamps[0]
    dep_dt = datetime.utcfromtimestamp(dep_ts)
    slot   = (dep_dt.hour * 60 + dep_dt.minute) // 30
    dow    = dep_dt.weekday()

    vec[slot]                              = 1.0   # time_slot
    vec[48 + dow]                          = 1.0   # day_of_week
    vec[68 + slot * N_WEEKDAYS + dow]      = 1.0   # cross time×dow

    origin_zone = _zone_index(start_lon, start_lat)
    dest_zone   = _zone_index(end_lon,   end_lat)
    vec[404 + origin_zone] = 1.0                   # origin_zone
    vec[468 + dest_zone]   = 1.0                   # dest_zone

    return vec


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_wdr_inputs(
    trips_csv_path:          str,
    road_graph_geojson_path: str,
    weather_csv_path:        str | None = None,
    max_trips:               int | None = None,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    print("Loading road graph …")
    lookup = load_road_graph(road_graph_geojson_path)
    print(f"  {len(lookup)} edge keys indexed")

    print("Loading trips …")
    df = pd.read_csv(trips_csv_path, nrows=max_trips)
    N  = len(df)
    print(f"  {N} trips found")
    IQR = df['Total_time'].quantile(0.75) - df['Total_time'].quantile(0.25)
    lower = max(df['Total_time'].quantile(0.25) - 1.5 * IQR, 0.0)
    upper = df['Total_time'].quantile(0.75) + 1.5 * IQR
    df = df[df['Total_time'].between(lower, upper)]
    N = len(df)
    print(f"  {N} trips left after filtering")
    weather_lookup = None
    if weather_csv_path is not None:
        if not _WEATHER_AVAILABLE:
            print("  WARNING: weather_lookup.py not found — weather features will be zeros")
        else:
            print("Loading weather data …")
            weather_lookup = WeatherLookup(weather_csv_path)
            weather_lookup.fit_normalization()

    graph_features = {}
    deep_rows      = []
    wide_rows      = []
    targets        = []

    for i, (_, row) in enumerate(df.iterrows()):
        coords     = ast.literal_eval(row["Coordinates"])
        osm_ids    = ast.literal_eval(row["OSMids"])
        timestamps = ast.literal_eval(row["Timestamps"])
        total_time = float(row["Total_time"])

        start_lon, start_lat = coords[0]
        end_lon,   end_lat   = coords[-1]

        graph_features[i] = build_sequential_features(osm_ids, timestamps, lookup)

        deep_rows.append(build_deep_features(
            coords, timestamps, total_time, osm_ids, lookup,
            weather_lookup=weather_lookup,
        ))

        wide_rows.append(build_wide_features(
            timestamps, start_lon, start_lat, end_lon, end_lat,
        ))

        targets.append(total_time)

    deep_input = np.stack(deep_rows).astype(np.float32)
    wide_input = np.stack(wide_rows).astype(np.float32)
    targets    = np.array(targets, dtype=np.float32)

    print(f"\nBuilt inputs:")
    print(f"  graph_features : {N} tensors, each (seq_len, {SEQ_DIM})")
    print(f"  deep_input     : {deep_input.shape}")
    print(f"  wide_input     : {wide_input.shape}")
    print(f"  targets        : {targets.shape}")
    if weather_lookup is not None:
        print(f"  weather        : {weather_lookup.feature_dim} features used")
    else:
        print(f"  weather        : disabled (vec[16:20] = 0)")

    return graph_features, deep_input, wide_input, targets


# ---------------------------------------------------------------------------
# Save / Load helpers
# ---------------------------------------------------------------------------

def save_wdr_inputs(
    graph_features: dict,
    deep_input: np.ndarray,
    wide_input: np.ndarray,
    targets: np.ndarray,
    output_dir: str = ".",
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    torch.save(graph_features, os.path.join(output_dir, "graph_features.pt"))
    np.save(os.path.join(output_dir, "deep_input.npy"),  deep_input)
    np.save(os.path.join(output_dir, "wide_input.npy"),  wide_input)
    np.save(os.path.join(output_dir, "targets.npy"),     targets)

    print(f"\nSaved to '{output_dir}/':")
    print(f"  graph_features.pt  ({len(graph_features)} tensors)")
    print(f"  deep_input.npy     {deep_input.shape}")
    print(f"  wide_input.npy     {wide_input.shape}")
    print(f"  targets.npy        {targets.shape}")


def load_wdr_inputs(
    input_dir: str = ".",
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    graph_features = torch.load(os.path.join(input_dir, "graph_features.pt"), weights_only=False)
    deep_input     = np.load(os.path.join(input_dir, "deep_input.npy"))
    wide_input     = np.load(os.path.join(input_dir, "wide_input.npy"))
    targets        = np.load(os.path.join(input_dir, "targets.npy"))

    print(f"Loaded from '{input_dir}/':")
    print(f"  graph_features : {len(graph_features)} tensors")
    print(f"  deep_input     : {deep_input.shape}")
    print(f"  wide_input     : {wide_input.shape}")
    print(f"  targets        : {targets.shape}")

    return graph_features, deep_input, wide_input, targets


# ---------------------------------------------------------------------------
# Quick sanity check (run as script)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    graph_path=r"/home/jupyter/datasets/abakan/road_network_unique_osmids_abakan.geojson"
    trips_path=r"/home/jupyter/datasets/abakan/matched_trips_abakan.csv"
    seed_everything(12)

    weather_path = sys.argv[1] if len(sys.argv) > 1 else None
    output_dir   = sys.argv[2] if len(sys.argv) > 2 else "wdr_data_abakan"

    graph_features, deep_input, wide_input, targets = build_wdr_inputs(
        trips_path, graph_path,
        weather_csv_path=weather_path,
    )

    assert deep_input.shape[1]  == DEEP_DIM, f"deep mismatch: {deep_input.shape[1]} != {DEEP_DIM}"
    assert wide_input.shape[1]  == WIDE_DIM, f"wide mismatch: {wide_input.shape[1]} != {WIDE_DIM}"
    sample = graph_features[0]
    assert sample.shape[1] == SEQ_DIM, f"seq mismatch: {sample.shape[1]} != {SEQ_DIM}"

    print("\n✓ All dimension checks passed")
    print(f"  deep_input[0]  : {deep_input[0]}")
    print(f"  wide_input nnz : {(wide_input[0] != 0).sum()} non-zero elements")
    print(f"  target[0]      : {targets[0]} sec")
    print(np.corrcoef(deep_input[:, 5], targets))
    save_wdr_inputs(graph_features, deep_input, wide_input, targets, output_dir)

    gf2, deep2, wide2, tgt2 = load_wdr_inputs(output_dir)
    assert np.allclose(deep2, deep_input), "deep round-trip mismatch"
    assert np.allclose(wide2, wide_input), "wide round-trip mismatch"
    assert np.allclose(tgt2,  targets),    "targets round-trip mismatch"
    assert torch.allclose(gf2[0], graph_features[0]), "graph_features round-trip mismatch"
    print("\n✓ Round-trip save/load check passed")