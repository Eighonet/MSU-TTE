"""
MURAT Data Builder
==================
Готовит 5 входов для модели MURAT (Li et al., KDD 2018):

  forward(link_embeddings, spatial_adj_matrix, spatial_indices,
          temporal_adj_matrix, temporal_indices)

Архитектура модели (из кода):
  - spatial_emb  : LaplacianEmbedding(30*30=900 узлов, emb=20)
                   → сетка 30×30 над городом, узел = ячейка
  - temporal_emb : LaplacianEmbedding(31 узлов, emb=20)
                   → 31 временной узел (дни месяца + периодика по неделям)
  - link_embeddings : Tensor (B, 40) — числовые признаки поездки

Входы forward():
  link_embeddings    (B, 40)          — признаки поездки
  spatial_adj_matrix (900, 900)       — матрица смежности пространственного графа
  spatial_indices    list[(row, col)]  len=B
  temporal_adj_matrix(31, 31)         — матрица смежности временного графа
  temporal_indices   list[(row, col)]  len=B

Как индексируются узлы в forward():
  spatial:  spatial[spatial_indices[i][0] * 30 + spatial_indices[i][1]]
  temporal: temporal[temporal_indices[i][0] * 7 + temporal_indices[i][1]]
"""

import ast
import json
import math
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

# ---------------------------------------------------------------------------
# Константы (жёстко заданы архитектурой модели)
# ---------------------------------------------------------------------------

GRID_SIZE         = 30        # пространственная сетка 30×30 = 900 узлов
N_TEMPORAL_NODES  = 31        # временных узлов
LINK_EMB_DIM      = 40        # размерность link_embeddings (linear_0 ждёт 20+20+40=80)
TIME_SLOT_MINUTES = 30        # размер временного слота

HIGHWAY_ORDER = [
    "motorway", "trunk", "primary", "secondary",
    "tertiary", "residential", "service", "unclassified", "unknown",
]

def seed_basic(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)


# torch random seed
def seed_torch(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def seed_everything(seed=42):
    seed_basic(seed)
    seed_torch(seed)


# ---------------------------------------------------------------------------
# 1. Загрузка дорожного графа
# ---------------------------------------------------------------------------

def load_road_graph(geojson_path: str) -> dict:
    """
    Возвращает словарь:  base_osmid (str) -> properties dict
    Ключи нормализованы — суффиксы вида '_7' отброшены.
    """
    with open(geojson_path, "r", encoding="utf-8") as f:
        gj = json.load(f)

    lookup = {}
    for feat in gj["features"]:
        p      = feat["properties"]
        osmid  = str(p.get("osmid", "")).split("_")[0]
        coords = feat["geometry"]["coordinates"]

        highway = p.get("highway", "unknown")
        if isinstance(highway, list):
            highway = highway[0]

        lanes = p.get("lanes", 1) or 1
        if isinstance(lanes, list):
            try:    lanes = int(lanes[0])
            except: lanes = 1
        else:
            try:    lanes = int(lanes)
            except: lanes = 1

        p["_highway_str"] = str(highway).lower()
        p["_lanes_int"]   = lanes
        p["_length"]      = float(p.get("length") or _path_length_m(coords))

        if osmid and osmid not in lookup:
            lookup[osmid] = p

    return lookup


def _path_length_m(coords: list) -> float:
    total = 0.0
    for i in range(len(coords) - 1):
        total += _haversine(coords[i][0], coords[i][1],
                            coords[i+1][0], coords[i+1][1])
    return total


def _haversine(lon1, lat1, lon2, lat2) -> float:
    R = 6_371_000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return 2 * R * math.asin(math.sqrt(max(a, 0)))


# ---------------------------------------------------------------------------
# 2. Пространственный граф (spatial adjacency matrix)
# ---------------------------------------------------------------------------

def build_spatial_adj(grid_size: int = GRID_SIZE) -> torch.Tensor:
    """
    Матрица смежности для сетки grid_size × grid_size.

    Статья: "Each node represents an equal-sized grid/region and is connected
    to adjacent ones (nearby regions)." → 4-связность (N/S/W/E).

    Возвращает FloatTensor (grid_size^2, grid_size^2).
    """
    N   = grid_size * grid_size
    adj = torch.zeros(N, N)

    for r in range(grid_size):
        for c in range(grid_size):
            node = r * grid_size + c
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < grid_size and 0 <= nc < grid_size:
                    adj[node][nr * grid_size + nc] = 1.0

    return adj


# ---------------------------------------------------------------------------
# 3. Временной граф (temporal adjacency matrix)
# ---------------------------------------------------------------------------

def build_temporal_adj(n_nodes: int = N_TEMPORAL_NODES) -> torch.Tensor:
    """
    Матрица смежности для n_nodes временных узлов (дней).

    Статья: "Each node is connected to its two adjacent neighbors and its
    counterparts at the same time of the week." → соседние дни ±1 и ±7.

    Возвращает FloatTensor (n_nodes, n_nodes).
    """
    adj = torch.zeros(n_nodes, n_nodes)

    for i in range(n_nodes):
        for j in [i - 1, i + 1, i - 7, i + 7]:
            if 0 <= j < n_nodes:
                adj[i][j] = 1.0

    return adj


# ---------------------------------------------------------------------------
# 4. Вычисление границ сетки
# ---------------------------------------------------------------------------

def compute_grid_bounds(df: pd.DataFrame) -> tuple:
    """Возвращает (lon_min, lon_max, lat_min, lat_max) по всем поездкам."""
    all_lons, all_lats = [], []
    for _, row in df.iterrows():
        for lon, lat in ast.literal_eval(row["Coordinates"]):
            all_lons.append(lon)
            all_lats.append(lat)
    return min(all_lons), max(all_lons), min(all_lats), max(all_lats)


def coord_to_grid(lon, lat, lon_min, lon_max, lat_min, lat_max,
                  grid_size: int = GRID_SIZE) -> tuple[int, int]:
    """Координата → (row, col) в сетке grid_size × grid_size."""
    eps = 1e-9
    col = int((lon - lon_min) / (lon_max - lon_min + eps) * grid_size)
    row = int((lat - lat_min) / (lat_max - lat_min + eps) * grid_size)
    col = min(max(col, 0), grid_size - 1)
    row = min(max(row, 0), grid_size - 1)
    return row, col


# ---------------------------------------------------------------------------
# 5. Link embeddings  (LINK_EMB_DIM = 40)
# ---------------------------------------------------------------------------

def _highway_onehot(h: str) -> list:
    vec = [0.0] * len(HIGHWAY_ORDER)
    h   = h.lower()
    idx = HIGHWAY_ORDER.index(h) if h in HIGHWAY_ORDER else len(HIGHWAY_ORDER) - 1
    vec[idx] = 1.0
    return vec   # 9 dims


def build_link_embedding(
    coords:     list,
    osm_ids:    list,
    timestamps: list,
    total_time: float,
    lookup:     dict,
) -> torch.Tensor:
    """
    Возвращает FloatTensor (LINK_EMB_DIM=40,) — признаки одной поездки.

    Layout (40 dims):
      [0]      start_lon
      [1]      start_lat
      [2]      end_lon
      [3]      end_lat
      [4]      crow_fly_km
      [5]      route_length_km
      [6]      total_time_sec  (log-norm)
      [7]      avg_speed_mps   (norm)
      [8]      num_links       (norm)
      [9]      straightness_ratio
      [10]     departure_hour  (norm 0-1)
      [11]     departure_dow   (norm 0-1)
      [12]     time_slot_norm  (30-мин слот / 48)
      [13]     bearing_sin
      [14]     bearing_cos
      [15]     mean_link_length_m (log-norm)
      [16]     std_link_length_m  (log-norm)
      [17]     bridge_ratio
      [18]     mean_lanes         (norm)
      [19:28]  dominant highway one-hot (9 dims)
      [28]     month_norm
      [29]     day_of_month_norm
      [30:40]  reserved zeros
    """
    vec = np.zeros(LINK_EMB_DIM, dtype=np.float32)

    if not coords or not timestamps:
        return torch.tensor(vec)

    start_lon, start_lat = coords[0]
    end_lon,   end_lat   = coords[-1]
    crow_fly_m = _haversine(start_lon, start_lat, end_lon, end_lat)

    dep_ts = timestamps[0]
    dep_dt = datetime.fromtimestamp(dep_ts, tz=timezone.utc)
    hour   = dep_dt.hour + dep_dt.minute / 60.0
    dow    = dep_dt.weekday()
    slot   = (dep_dt.hour * 60 + dep_dt.minute) // TIME_SLOT_MINUTES

    bearing = math.atan2(
        math.sin(math.radians(end_lon - start_lon)) * math.cos(math.radians(end_lat)),
        math.cos(math.radians(start_lat)) * math.sin(math.radians(end_lat))
        - math.sin(math.radians(start_lat)) * math.cos(math.radians(end_lat))
        * math.cos(math.radians(end_lon - start_lon)),
    )
    crow_fly_m = _haversine(start_lon, start_lat, end_lon, end_lat)


    # mean_len  = float(np.mean(link_lengths)) if link_lengths else 0.0
    # std_len   = float(np.std(link_lengths))  if link_lengths else 0.0
    # br_ratio  = float(np.mean(bridge_flags)) if bridge_flags else 0.0
    # mean_lane = float(np.mean(lanes_list))   if lanes_list   else 1.0
    # dom_hw    = max(highway_counts, key=highway_counts.get) if highway_counts else "unknown"

    vec[0]  = float(start_lon)
    vec[1]  = float(start_lat)
    vec[2]  = float(end_lon)
    vec[3]  = float(end_lat)
    vec[4]  = crow_fly_m / 1000.0
    vec[5]  = 0.0
    vec[6] = dep_dt.month / 12.0             
    vec[7] = 0.0
    vec[8]  = 0.0
    vec[9]  =(dep_ts % 86400) / 86400.0
    vec[10] = hour / 24.0
    vec[11] = dow  / 6.0
    vec[12] = slot / 48.0
    # [12:40] = 0 reserved

    return torch.tensor(vec, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 6. Temporal indices
# ---------------------------------------------------------------------------

def departure_to_temporal_indices(timestamp: int) -> tuple[int, int]:
    """
    Возвращает (row, col) для temporal_indices.

    В forward(): temporal[temporal_indices[i][0] * 7 + temporal_indices[i][1]]
    → линейный индекс = week_offset * 7 + dow, клипуется в [0, 30].

    row = week_offset (0..4), col = day_of_week (0..6).
    """
    dt          = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    week_offset = (dt.day - 1) // 7   # 0..4
    dow         = dt.weekday()        # 0..6
    flat        = min(week_offset * 7 + dow, N_TEMPORAL_NODES - 1)
    return flat // 7, flat % 7


# ---------------------------------------------------------------------------
# 7. Главный builder
# ---------------------------------------------------------------------------

def build_murat_inputs(
    trips_csv_path: str,
    road_graph_geojson_path: str,
    grid_size: int = GRID_SIZE,
) -> dict:
    """
    Строит все входы для MURAT.forward() из сырых данных.

    Возвращает dict:
      link_embeddings    : FloatTensor (N, 40)
      spatial_adj_matrix : FloatTensor (900, 900)
      spatial_indices    : list[(row, col)]  len=N
      temporal_adj_matrix: FloatTensor (31, 31)
      temporal_indices   : list[(row, col)]  len=N
      targets            : FloatTensor (N,)
      _grid_bounds       : (lon_min, lon_max, lat_min, lat_max)
      _grid_size         : int
    """
    print("Loading road graph …")
    lookup = load_road_graph(road_graph_geojson_path)
    print(f"  {len(lookup)} edges indexed")

    print("Loading trips …")
    df = pd.read_csv(trips_csv_path)
    print(f"  {len(df)} trips found")
    IQR = df['Total_time'].quantile(0.75) - df['Total_time'].quantile(0.25)
    lower = max(df['Total_time'].quantile(0.25) - 1.5 * IQR, 0.0)
    upper = df['Total_time'].quantile(0.75) + 1.5 * IQR
    df = df[df['Total_time'].between(lower, upper)]
    print(f"  {len(df)} trips left after filtering")
    print("Computing grid bounds …")
    lon_min, lon_max, lat_min, lat_max = compute_grid_bounds(df)
    print(f"  lon [{lon_min:.4f}, {lon_max:.4f}]  lat [{lat_min:.4f}, {lat_max:.4f}]")

    print("Building spatial adjacency matrix …")
    spatial_adj = build_spatial_adj(grid_size)

    print("Building temporal adjacency matrix …")
    temporal_adj = build_temporal_adj(N_TEMPORAL_NODES)

    link_embs, spatial_indices, temporal_indices, targets = [], [], [], []
    skipped = 0

    for _, row in df.iterrows():
        coords     = ast.literal_eval(row["Coordinates"])
        osm_ids    = ast.literal_eval(row["OSMids"])
        timestamps = ast.literal_eval(row["Timestamps"])
        total_time = float(row["Total_time"])

        if not coords or not timestamps:
            skipped += 1
            continue

        link_embs.append(
            build_link_embedding(coords, osm_ids, timestamps, total_time, lookup)
        )

        # Пространственный индекс — ячейка старта поездки
        s_row, s_col = coord_to_grid(
            coords[0][0], coords[0][1],
            lon_min, lon_max, lat_min, lat_max, grid_size,
        )
        spatial_indices.append((s_row, s_col))

        # Временной индекс — неделя и день отправления
        temporal_indices.append(departure_to_temporal_indices(timestamps[0]))

        targets.append(total_time)

    if skipped:
        print(f"  Skipped {skipped} empty trips")

    link_embeddings = torch.stack(link_embs)
    targets_tensor  = torch.tensor(targets, dtype=torch.float32)

    N = link_embeddings.shape[0]
    print(f"\nBuilt MURAT inputs:")
    print(f"  link_embeddings    : {link_embeddings.shape}")
    print(f"  spatial_adj_matrix : {spatial_adj.shape}")
    print(f"  spatial_indices    : {N} items, e.g. {spatial_indices[:2]}")
    print(f"  temporal_adj_matrix: {temporal_adj.shape}")
    print(f"  temporal_indices   : {N} items, e.g. {temporal_indices[:2]}")
    print(f"  targets            : {targets_tensor.shape}")

    return {
        "link_embeddings":     link_embeddings,
        "spatial_adj_matrix":  spatial_adj,
        "spatial_indices":     spatial_indices,
        "temporal_adj_matrix": temporal_adj,
        "temporal_indices":    temporal_indices,
        "targets":             targets_tensor,
        "_grid_bounds":        (lon_min, lon_max, lat_min, lat_max),
        "_grid_size":          grid_size,
    }


# ---------------------------------------------------------------------------
# 8. Сохранение / загрузка
# ---------------------------------------------------------------------------

def save_murat_inputs(data: dict, output_dir: str = "murat_data") -> None:
    """
    Сохраняет все входы в output_dir/:
      link_embeddings.pt       FloatTensor (N, 40)
      spatial_adj_matrix.pt    FloatTensor (900, 900)
      temporal_adj_matrix.pt   FloatTensor (31, 31)
      indices_and_meta.pt      dict с остальными полями
    """
    os.makedirs(output_dir, exist_ok=True)

    torch.save(data["link_embeddings"],     f"{output_dir}/link_embeddings.pt")
    torch.save(data["spatial_adj_matrix"],  f"{output_dir}/spatial_adj_matrix.pt")
    torch.save(data["temporal_adj_matrix"], f"{output_dir}/temporal_adj_matrix.pt")
    torch.save({
        "spatial_indices":  data["spatial_indices"],
        "temporal_indices": data["temporal_indices"],
        "targets":          data["targets"],
        "_grid_bounds":     data["_grid_bounds"],
        "_grid_size":       data["_grid_size"],
    }, f"{output_dir}/indices_and_meta.pt")

    print(f"\nSaved to '{output_dir}/':")
    print(f"  link_embeddings.pt      {data['link_embeddings'].shape}")
    print(f"  spatial_adj_matrix.pt   {data['spatial_adj_matrix'].shape}")
    print(f"  temporal_adj_matrix.pt  {data['temporal_adj_matrix'].shape}")
    print(f"  indices_and_meta.pt     (indices, targets, grid meta)")


def load_murat_inputs(input_dir: str = "murat_data") -> dict:
    """
    Загружает сохранённые входы. Используйте в начале murat_train.py:

        from murat_data_builder import load_murat_inputs
        data = load_murat_inputs("murat_data/")
    """
    meta = torch.load(f"{input_dir}/indices_and_meta.pt", weights_only=False)

    data = {
        "link_embeddings":     torch.load(f"{input_dir}/link_embeddings.pt",     weights_only=True),
        "spatial_adj_matrix":  torch.load(f"{input_dir}/spatial_adj_matrix.pt",  weights_only=True),
        "temporal_adj_matrix": torch.load(f"{input_dir}/temporal_adj_matrix.pt", weights_only=True),
        "spatial_indices":     meta["spatial_indices"],
        "temporal_indices":    meta["temporal_indices"],
        "targets":             meta["targets"],
        "_grid_bounds":        meta["_grid_bounds"],
        "_grid_size":          meta["_grid_size"],
    }

    print(f"Loaded from '{input_dir}/':")
    print(f"  link_embeddings    : {data['link_embeddings'].shape}")
    print(f"  spatial_adj_matrix : {data['spatial_adj_matrix'].shape}")
    print(f"  temporal_adj_matrix: {data['temporal_adj_matrix'].shape}")
    print(f"  targets            : {data['targets'].shape}")

    return data


# ---------------------------------------------------------------------------
# 9. Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    graph_path=r"/home/jupyter/datasets/chengdu/road_network.geojson"
    trips_path=r"/home/jupyter/datasets/chengdu/matched_trips.csv"

    out_dir    = sys.argv[3] if len(sys.argv) > 3 else "murat_data_chengdu"

    # Build & save
    data = build_murat_inputs(trips_path, graph_path)
    save_murat_inputs(data, out_dir)

#     # Round-trip load
#     data2 = load_murat_inputs(out_dir)
#     seed = 12
#     seed_everything(seed)
#     # Проверка размерностей
#     N = data["link_embeddings"].shape[0]
#     assert data["link_embeddings"].shape     == (N, LINK_EMB_DIM),      "link_embeddings dim"
#     assert data["spatial_adj_matrix"].shape  == (GRID_SIZE**2, GRID_SIZE**2), "spatial_adj dim"
#     assert data["temporal_adj_matrix"].shape == (N_TEMPORAL_NODES, N_TEMPORAL_NODES), "temporal_adj dim"
#     assert len(data["spatial_indices"])      == N, "spatial_indices len"
#     assert len(data["temporal_indices"])     == N, "temporal_indices len"

#     # Проверка допустимости индексов (как обращается forward())
#     for r, c in data["spatial_indices"]:
#         flat = r * GRID_SIZE + c
#         assert 0 <= flat < GRID_SIZE**2, f"spatial flat OOB: {flat}"

#     for r, c in data["temporal_indices"]:
#         flat = r * 7 + c
#         assert 0 <= flat < N_TEMPORAL_NODES, f"temporal flat OOB: {flat}"

#     print("\n✓ All dimension and index checks passed")
#     print(f"  N trips             : {N}")
#     print(f"  link_embeddings[0]  : {data['link_embeddings'][0].tolist()}")
#     print(f"  spatial_indices[0]  : {data['spatial_indices'][0]}")
#     print(f"  temporal_indices[0] : {data['temporal_indices'][0]}")
#     print(f"  target[0]           : {data['targets'][0].item():.1f} sec")

#     # Forward pass через модель (если MURAT.py рядом)
#     try:
#         import sys, os
#         sys.path.insert(0, os.path.dirname(__file__))
#         from MURAT import MURAT
#         device = "cpu"
#         model  = MURAT.to(device)
#         model.eval()
#         batch_idx = list(range(min(4, N)))
#         with torch.no_grad():
#             out, ss, st = model(
#                 data["link_embeddings"][batch_idx].to(device),
#                 data["spatial_adj_matrix"].to(device),
#                 [data["spatial_indices"][i]  for i in batch_idx],
#                 data["temporal_adj_matrix"].to(device),
#                 [data["temporal_indices"][i] for i in batch_idx],
#             )
#         print(f"\n✓ Forward pass OK — output shape: {out.shape}")
#     except ImportError:
#         print("\n(MURAT.py не найден — forward pass пропущен)")