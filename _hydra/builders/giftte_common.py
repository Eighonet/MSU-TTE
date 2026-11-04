"""
builders/rome_common.py
=======================
Общая часть сборщиков датасета Rome: разбор выгрузки и графовые артефакты.

Используется двумя точками входа:
  * ``giftte_prepare_graph.py`` — графовый датасет (для model.use_tiles: false);
  * ``giftte_prepare_tiles.py`` — тайловая половина поверх готового графового датасета.

Файлы выгрузки (имена содержат город, здесь и далее на примере Rome):
  * ``edge_list_directed_rome.csv`` — рёбра графа;
  * ``rome_resampled_500m.csv`` — поездки;
  * ``road_network_unique_osmids_rome.geojson`` — свойства сегментов дороги.
Город задаётся флагом ``--city``; если имя файла другое, его можно указать явно
(``--edge-list`` / ``--trips`` / ``--road-network``) — см. ``resolve_raw``.

Про формат выгрузки. ``edge_list_directed_rome.csv`` — это line graph: его узлы — не
перекрёстки, а ``unique_osmid`` сегментов дороги из geojson (пересечение
72255 из 72255), а рёбра — смежность сегментов. Колонка ``OSMids`` у поездки —
список тех же ``unique_osmid``, то есть поездка сразу задаёт подграф. Колонки
``u``/``v`` из geojson — OSM-идентификаторы перекрёстков, они в другом пространстве
идентификаторов и для графовой ветки не нужны.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np

SPLITS = ("train", "val", "test")


def log(msg: str) -> None:
    print(msg, flush=True)


# ------------------------------------------------- имена файлов выгрузки
# В выгрузке имена содержат город, например для Rome:
#     edge_list_directed_rome.csv
#     road_network_unique_osmids_rome.geojson
#     rome_resampled_500m.csv
# Первый вариант в каждом списке — то, как файлы называются в выгрузке;
# остальные оставлены для ранее переименованных копий. Регистр не важен,
# а если ни одно имя не подошло — пробуем glob и говорим, что нашли.
RAW_NAMES = {
    "edge_list": ("edge_list_directed_{city}.csv", "edge_list_{city}.csv",
                  "{city}_edge_list.csv", "edge_list.csv"),
    "trips": ("{city}_resampled_500m.csv", "resampled_500m_{city}.csv",
              "{city}_trips.csv", "resampled_500m.csv"),
    "road_network": ("road_network_unique_osmids_{city}.geojson",
                     "road_network_{city}.geojson", "{city}_road_network.geojson",
                     "road_network.geojson"),
}

RAW_GLOBS = {
    "edge_list": ("*edge_list*.csv",),
    "trips": ("*resampled*.csv", "*trips*.csv"),
    "road_network": ("*road_network*.geojson", "*.geojson"),
}

RAW_FLAGS = {"edge_list": "--edge-list", "trips": "--trips",
             "road_network": "--road-network"}


def resolve_raw(raw_dir: Path, kind: str, city: str, override: Path | None = None) -> Path:
    """Путь к файлу выгрузки: явный --<flag>, затем имя с городом, затем glob."""
    if override is not None:
        path = override if override.is_absolute() else raw_dir / override
        if not path.is_file():
            sys.exit(f"{RAW_FLAGS[kind]}: файл не найден: {path}")
        return path

    if not raw_dir.is_dir():
        sys.exit(f"--raw-dir: каталог не найден: {raw_dir}")
    by_lower = {p.name.lower(): p for p in raw_dir.iterdir() if p.is_file()}

    for template in RAW_NAMES[kind]:
        name = template.format(city=city)
        found = by_lower.get(name.lower())
        if found is not None:
            return found

    matches = sorted({p for pattern in RAW_GLOBS[kind] for p in raw_dir.glob(pattern)})
    if len(matches) == 1:
        log(f"[raw] {kind}: имя не стандартное, беру единственное подходящее: "
            f"{matches[0].name}")
        return matches[0]
    if len(matches) > 1:
        sys.exit(f"В {raw_dir} несколько файлов подходят под {kind}: "
                 + ", ".join(p.name for p in matches)
                 + f". Укажите нужный явно: {RAW_FLAGS[kind]} <имя>")

    expected = RAW_NAMES[kind][0].format(city=city)
    listing = ", ".join(sorted(by_lower)) or "каталог пуст"
    sys.exit(f"В {raw_dir} не найден файл {kind} (ожидалось {expected}).\n"
             f"Есть: {listing}.\n"
             f"Если имя другое — {RAW_FLAGS[kind]} <имя>, "
             f"а город задаётся через --city.")


# --------------------------------------------------------------------------- граф
EDGE_COLUMNS = (("osmid_u", "osmid_v"), ("u", "v"), ("source", "target"),
                ("from", "to"))


def read_edge_list(path: Path):
    """Рёбра line graph: узлы — unique_osmid сегментов.

    Файл выгрузки (``edge_list_directed_<city>.csv``) задаёт рёбра направленно, но
    SubGNN работает с неориентированным графом, поэтому читаем в ``nx.Graph``:
    пара (u, v) и (v, u) схлопывается в одно ребро.
    """
    with open(path) as fin:
        reader = csv.DictReader(fin)
        header = reader.fieldnames or []
        pair = next((p for p in EDGE_COLUMNS if p[0] in header and p[1] in header), None)
        if pair is None:
            sys.exit(f"{path}: не нашёл колонок с концами ребра. Есть: "
                     f"{', '.join(header) or 'пусто'}. Ожидалась одна из пар: "
                     + "; ".join(f"{a}/{b}" for a, b in EDGE_COLUMNS))
        if pair != EDGE_COLUMNS[0]:
            log(f"[graph] концы ребра читаю из колонок {pair[0]}/{pair[1]}")
        edges = [(row[pair[0]].strip(), row[pair[1]].strip()) for row in reader]

    graph = nx.Graph()
    graph.add_edges_from(edges)
    log(f"[graph] строк: {len(edges)}  рёбер: {graph.number_of_edges()}  "
        f"узлов: {graph.number_of_nodes()}")
    return graph


def read_trips(path: Path):
    """Поездки: (trip_id, список сегментов, время в секундах)."""
    trips = []
    with open(path) as fin:
        for row in csv.DictReader(fin):
            segments = [str(s) for s in ast.literal_eval(row["OSMids"])]
            trips.append((str(row["Id"]), segments, float(row["Total_time"])))
    log(f"[trips] поездок: {len(trips)}")
    return trips


def select_subgraph(graph: nx.Graph, trips, max_nodes: int | None):
    """Связный подграф из самых востребованных сегментов.

    Ограничение по размеру нужно только из-за матрицы кратчайших путей: она плотная
    и растёт как N^2. Отбираем узлы по частоте использования в поездках, затем берём
    наибольшую связную компоненту — так теряется меньше всего поездок.
    """
    if max_nodes is None or max_nodes >= graph.number_of_nodes():
        component = max(nx.connected_components(graph), key=len)
        sub = graph.subgraph(component).copy()
        log(f"[graph] наибольшая связная компонента: {sub.number_of_nodes()} узлов, "
            f"{sub.number_of_edges()} рёбер")
        return sub

    usage = Counter()
    for _trip_id, segments, _target in trips:
        usage.update(set(segments))
    ranked = [node for node, _count in usage.most_common() if node in graph]
    ranked += [n for n in graph.nodes() if n not in usage]
    keep = set(ranked[:max_nodes])

    sub = graph.subgraph(keep)
    component = max(nx.connected_components(sub), key=len)
    sub = graph.subgraph(component).copy()
    log(f"[graph] урезано до связного подграфа: {sub.number_of_nodes()} узлов, "
        f"{sub.number_of_edges()} рёбер (из {graph.number_of_nodes()})")
    return sub


def assign_splits(n: int, ratios, seed: int):
    """Детерминированное разбиение на train/val/test."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_train = int(ratios[0] * n)
    n_val = int(ratios[1] * n)
    splits = np.empty(n, dtype=object)
    splits[order[:n_train]] = "train"
    splits[order[n_train:n_train + n_val]] = "val"
    splits[order[n_train + n_val:]] = "test"
    return splits


def write_graph_side(out_dir: Path, graph: nx.Graph, trips, ratios, seed: int,
                     min_nodes_per_trip: int):
    graph_dir = out_dir / "graph"
    (graph_dir / "similarities").mkdir(parents=True, exist_ok=True)

    # SubGNN.read_data() делает mapping {n: int(n) + 1}, поэтому узлы обязаны быть
    # целыми и сплошными от 0.
    node_index = {node: i for i, node in enumerate(sorted(graph.nodes()))}
    relabelled = nx.relabel_nodes(graph, node_index)
    nx.write_edgelist(relabelled, graph_dir / "edge_list.txt", data=False)
    log(f"[graph] записан edge_list.txt ({relabelled.number_of_edges()} рёбер)")

    with open(graph_dir / "degree_sequence.txt", "w") as fout:
        json.dump({str(n): int(d) for n, d in relabelled.degree()}, fout)

    kept, dropped_small, dropped_outside = [], 0, 0
    for trip_id, segments, target in trips:
        nodes = {node_index[s] for s in segments if s in node_index}
        if len(nodes) < min_nodes_per_trip:
            if any(s in node_index for s in segments):
                dropped_small += 1
            else:
                dropped_outside += 1
            continue
        kept.append((trip_id, sorted(nodes), target))

    if not kept:
        sys.exit("Ни одна поездка не легла на граф — проверьте входные файлы.")

    splits = assign_splits(len(kept), ratios, seed)
    with open(graph_dir / "subgraphs.pth", "w") as fout:
        for (trip_id, nodes, target), split in zip(kept, splits):
            # Формат: nodes \t label \t split \t trip_id
            # 4-я колонка — ключ стыковки с index.csv тайловой ветки.
            fout.write(f"{'-'.join(str(n) for n in nodes)}\t{target:.1f}\t{split}\t{trip_id}\n")

    counts = Counter(splits)
    log(f"[trips] оставлено {len(kept)} из {len(trips)}: "
        f"train={counts['train']} val={counts['val']} test={counts['test']}")
    if dropped_small or dropped_outside:
        log(f"[trips] отброшено: слишком мало узлов — {dropped_small}, "
            f"вне подграфа — {dropped_outside}")
    return graph_dir, node_index, kept


def write_shortest_paths(graph_dir: Path, graph: nx.Graph, node_index, dtype: str,
                         limit_gb: float):
    """Плотная матрица кратчайших путей (в рёбрах), которую читает SubgraphDataset.

    Соглашения повторяют оригинальный precompute_graph_metrics.py:
      * строка i — расстояния от узла i, столбец j — до узла j, нумерация 0-based
        (там это ``paths = np.zeros(max(node_ids)+1)``, заполняемый по достижимым);
      * недостижимые пары остаются нулями. Это значимо: SubgraphDataset считает
        ``sim = 1/(min_sp+1)``, и ноль означал бы максимальное сходство, а не
        отсутствие пути. Поэтому граф обязан быть связным — проверяем явно,
        и тогда нули стоят только на диагонали, как и в оригинале.

    Оригинал сохранял float64. Здесь по умолчанию float32: значения — целые числа
    рёбер, представляются точно, а памяти вдвое меньше. uint8/uint16 экономят ещё,
    но torch.from_numpy понимает их только на свежих версиях PyTorch.
    """
    n = len(node_index)
    itemsize = np.dtype(dtype).itemsize
    size_gb = n * n * itemsize / 1e9
    if size_gb > limit_gb:
        sys.exit(
            f"shortest_path_matrix для {n} узлов в {dtype} занял бы {size_gb:.1f} ГБ "
            f"(лимит --sp-limit-gb={limit_gb}). Уменьшите граф через --max-nodes "
            f"или поднимите лимит осознанно."
        )

    relabelled = nx.relabel_nodes(graph, node_index)
    if not nx.is_connected(relabelled):
        sys.exit("Граф не связный: недостижимые пары получили бы расстояние 0, "
                 "то есть максимальное сходство в SubgraphDataset.")

    log(f"[sp] считаем матрицу {n}x{n} ({dtype}, {size_gb:.2f} ГБ)…")
    matrix = np.zeros((n, n), dtype=dtype)
    max_value = np.iinfo(dtype).max if np.issubdtype(np.dtype(dtype), np.integer) else None
    longest = 0
    for src, lengths in nx.all_pairs_shortest_path_length(relabelled):
        idx = np.fromiter(lengths.keys(), dtype=np.int64, count=len(lengths))
        val = np.fromiter(lengths.values(), dtype=np.int64, count=len(lengths))
        longest = max(longest, int(val.max()))
        matrix[src, idx] = val.astype(dtype)
    if max_value is not None and longest > max_value:
        sys.exit(f"Диаметр графа {longest} не помещается в {dtype} (max {max_value}). "
                 f"Возьмите --sp-dtype float32.")
    np.save(graph_dir / "shortest_path_matrix.npy", matrix)
    log(f"[sp] записан shortest_path_matrix.npy (диаметр {longest})")


def write_ego_graphs(graph_dir: Path, graph: nx.Graph, node_index, radius: int):
    """1-hop ego-графы — кэш для get_border_sets.

    ВАЖНО про формат. Потребитель (subgraph_utils.get_component_border_neighborhood_set)
    обращается как ``ego_graph_dict[node - 1]``, потому что в файле ключи 0-based, а узлы
    внутри SubGNN — 1-based. Но возвращённые соседи он использует как есть, то есть они
    ТОЖЕ обязаны быть 1-based.

    Оригинальный precompute_graph_metrics.py пишет и ключи, и значения 0-based, поэтому
    с его файлом границы компонент уезжают на единицу (а узел 0 ещё и совпадает с
    PAD_VALUE). Проверено: для пути 0-1-2-3-4-5 и компоненты {2,3} без кэша получается
    {1, 4}, а с оригинальным кэшем — {0, 1}. Здесь значения пишутся 1-based, и результат
    совпадает с веткой без кэша.
    """
    if radius != 1:
        sys.exit(f"ego_graphs.txt кэширует ровно 1 хоп, а neigh_sample_border_size={radius}. "
                 f"Не пишите кэш для другого радиуса — он будет молча неверным.")
    relabelled = nx.relabel_nodes(graph, node_index)
    ego = {int(node): sorted(int(nb) + 1 for nb in relabelled.neighbors(node))
           for node in relabelled.nodes()}
    with open(graph_dir / "ego_graphs.txt", "w") as fout:
        json.dump(ego, fout)
    log(f"[ego] записан ego_graphs.txt для {len(ego)} узлов (значения 1-based)")


HIGHWAY_CLASSES = [
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "residential", "unclassified", "service", "living_street",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
]


def _first_number(value):
    """lanes/maxspeed бывают строкой, списком или мусором вроде 'IT:urban'."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        numbers = [_first_number(v) for v in value]
        numbers = [v for v in numbers if v is not None]
        return max(numbers) if numbers else None
    try:
        return float(str(value).split()[0])
    except (ValueError, IndexError):
        return None


def write_node_features(graph_dir: Path, road_network: Path, graph: nx.Graph,
                        node_index, log):
    """node_features.npy — признаки сегмента дороги для каждого узла line graph.

    Именно их читает preprocess.read_graphs при обучении эмбеддингов; без файла он
    строит np.eye(N), что на 72 255 узлах нереально. Название исходного датасета
    (``my_tte_data_regr_osm_feat_...``) намекает, что там были ровно такие признаки.

    ``road_network`` — путь к geojson выгрузки (``road_network_unique_osmids_<city>.geojson``).

    Берём то, что есть в geojson: класс дороги (one-hot), длину, односторонность,
    мост/тоннель, полосы и ограничение скорости (с флагами пропуска — они заполнены
    на 60 % и 46 %), плюс степень узла в line graph.
    """
    with open(road_network) as fin:
        features = json.load(fin)["features"]
    by_segment = {str(f["properties"]["unique_osmid"]): f["properties"] for f in features}

    relabelled = nx.relabel_nodes(graph, node_index)
    degrees = dict(relabelled.degree())
    n_nodes = len(node_index)
    n_cols = len(HIGHWAY_CLASSES) + 1 + 7
    matrix = np.zeros((n_nodes, n_cols), dtype=np.float32)
    missing = 0

    for segment, idx in node_index.items():
        props = by_segment.get(str(segment))
        if props is None:
            missing += 1
            continue
        row = matrix[idx]
        highway = props.get("highway")
        if isinstance(highway, (list, tuple)):
            highway = highway[0] if highway else None
        row[HIGHWAY_CLASSES.index(highway) if highway in HIGHWAY_CLASSES
            else len(HIGHWAY_CLASSES)] = 1.0

        offset = len(HIGHWAY_CLASSES) + 1
        row[offset + 0] = np.log1p(float(props.get("length", 0.0) or 0.0))
        row[offset + 1] = 1.0 if props.get("oneway") else 0.0
        row[offset + 2] = 1.0 if props.get("bridge") else 0.0
        row[offset + 3] = 1.0 if props.get("tunnel") else 0.0

        lanes = _first_number(props.get("lanes"))
        row[offset + 4] = lanes if lanes is not None else 0.0
        maxspeed = _first_number(props.get("maxspeed"))
        row[offset + 5] = (maxspeed / 50.0) if maxspeed is not None else 0.0
        # один флаг на оба пропуска: 1, если известны и полосы, и скорость
        row[offset + 6] = float(lanes is not None and maxspeed is not None)

    # степень узла — уже в нормированном виде
    degree_column = np.array([np.log1p(degrees.get(i, 0)) for i in range(n_nodes)],
                             dtype=np.float32)
    matrix[:, len(HIGHWAY_CLASSES)] = degree_column

    np.save(graph_dir / "node_features.npy", matrix)
    log(f"[feat] записан node_features.npy {matrix.shape}"
        + (f" ({missing} узлов без свойств в geojson)" if missing else ""))


def add_graph_arguments(parser: argparse.ArgumentParser) -> None:
    """Аргументы, общие для сборщиков (нужны обоим, чтобы найти данные)."""
    parser.add_argument("--raw-dir", type=Path, required=True,
                        help="каталог выгрузки: edge_list_directed_<city>.csv, "
                             "<city>_resampled_500m.csv, "
                             "road_network_unique_osmids_<city>.geojson")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="каталог датасета, например data/giftte_data_rome")
    parser.add_argument("--city", default="rome",
                        help="город в именах файлов выгрузки (по умолчанию rome)")
    parser.add_argument("--edge-list", type=Path, default=None,
                        help="путь к csv рёбер, если имя не как в выгрузке")
    parser.add_argument("--trips", type=Path, default=None,
                        help="путь к csv поездок, если имя не как в выгрузке")
    parser.add_argument("--road-network", type=Path, default=None,
                        help="путь к geojson дорожной сети, если имя не как в выгрузке")
    parser.add_argument("--split-csv", type=Path, default=None,
                        help="общий для всех моделей список разбиения (Id,split) из "
                             "builders/make_splits.py. Без него сплиты нарезаются "
                             "случайно по --ratios, и сравнивать GIF-TTE с "
                             "бейзлайнами нельзя: у них будут другие поездки в test")


def report(out_dir: Path, graph_dir: Path, needs_tiles: bool, log) -> None:
    """Печатает, что готово и чего не хватает для запуска."""
    required = {
        "graph/edge_list.txt": graph_dir / "edge_list.txt",
        "graph/subgraphs.pth": graph_dir / "subgraphs.pth",
        "graph/shortest_path_matrix.npy": graph_dir / "shortest_path_matrix.npy",
        "graph/node_features.npy": graph_dir / "node_features.npy",
        "graph/graphsaint_gcn_embeddings.pth": graph_dir / "graphsaint_gcn_embeddings.pth",
    }
    if needs_tiles:
        required["index.csv"] = out_dir / "index.csv"

    log("\n--- что готово и чего не хватает ---")
    for name, path in required.items():
        log(f"  {'есть ' if path.exists() else 'НЕТ  '} {name}")

