#!/usr/bin/env python3
"""
builders/giftte_prepare_graph.py
==============================
Собирает ГРАФОВУЮ часть датасета — всё, что нужно для запуска GIF-TTE в
режиме только графа (``model.use_tiles: false``, он же ``experiment=giftte_graph``).

Вход — два файла выгрузки (имена содержат город, здесь --city rome):
    edge_list_directed_rome.csv   граф дорожной сети (line graph: узел = сегмент дороги)
    rome_resampled_500m.csv       поездки: Id, Coordinates, OSMids, Timestamps, Total_time
плюс ``road_network_unique_osmids_rome.geojson`` для ``--node-features``.
Если файлы названы иначе, путь можно задать явно: ``--edge-list`` / ``--trips`` /
``--road-network``.

Выход (в ``<out-dir>/graph/``):
    edge_list.txt             узлы перенумерованы в 0..N-1, наибольшая связная компонента
    subgraphs.pth             nodes \\t Total_time \\t split \\t trip_id
    degree_sequence.txt
    giftte_shortest_path_matrix.npy  по флагу --shortest-paths
    ego_graphs.txt            по флагу --ego-graphs (значения 1-based, см. ниже)
    node_features.npy         по флагу --node-features (вход для train_node_emb.py)

Дальше: ``builders/train_node_emb.py`` обучает эмбеддинги узлов, и датасет готов.
Тайловую половину, если она нужна, добавляет ``builders/giftte_prepare_tiles.py``.

Пример:
    python builders/giftte_prepare_graph.py \\
        --raw-dir /path/to/rome --out-dir data/giftte_data_rome \\
        --city rome --max-nodes 8000 --shortest-paths --node-features 
"""

from __future__ import annotations

import argparse

from giftte_common import (add_graph_arguments, log, read_edge_list, read_trips, report,
                         resolve_raw, select_subgraph, write_ego_graphs,
                         write_graph_side, write_node_features, write_shortest_paths)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_graph_arguments(parser)
    parser.add_argument("--max-nodes", type=int, default=None,
                        help="урезать граф до N самых используемых узлов (связная часть). "
                             "Нужно, если строите матрицу кратчайших путей: на полном "
                             "римском графе она весит 72255^2 * 4 B = 20.9 ГБ")
    parser.add_argument("--shortest-paths", action="store_true",
                        help="посчитать shortest_path_matrix.npy (память ~N^2)")
    parser.add_argument("--sp-dtype", default="float32",
                        choices=["uint8", "uint16", "float32", "float64"],
                        help="оригинал писал float64; float32 хранит те же значения точно. "
                             "uint8/uint16 экономят память, но требуют свежего PyTorch")
    parser.add_argument("--sp-limit-gb", type=float, default=4.0,
                        help="предохранитель по размеру матрицы")
    parser.add_argument("--node-features", action="store_true",
                        help="записать node_features.npy из свойств сегментов geojson "
                             "(вход для обучения эмбеддингов узлов)")
    parser.add_argument("--ego-graphs", action="store_true",
                        help="записать ego_graphs.txt (кэш 1-hop окрестностей). "
                             "Значения пишутся 1-based — в отличие от оригинального "
                             "precompute_graph_metrics.py, чей файл даёт границы со сдвигом на 1")
    parser.add_argument("--neigh-border-size", type=int, default=1,
                        help="должен совпадать с model.subgnn.hparams.neigh_sample_border_size")
    parser.add_argument("--min-nodes-per-trip", type=int, default=3)
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.15, 0.15),
                        metavar=("TRAIN", "VAL", "TEST"),
                        help="оригинальный prepare_dataset.generate_mask делил 80/10/10")
    parser.add_argument("--seed", type=int, default=12)
    args = parser.parse_args()

    graph = read_edge_list(
        resolve_raw(args.raw_dir, "edge_list", args.city, args.edge_list))
    trips = read_trips(
        resolve_raw(args.raw_dir, "trips", args.city, args.trips))
    graph = select_subgraph(graph, trips, args.max_nodes)


    graph_dir, node_index, _kept = write_graph_side(
        args.out_dir, graph, trips, args.ratios, args.seed, args.min_nodes_per_trip)

    if args.shortest_paths:
        write_shortest_paths(graph_dir, graph, node_index, args.sp_dtype, args.sp_limit_gb)
    if args.ego_graphs:
        write_ego_graphs(graph_dir, graph, node_index, args.neigh_border_size)
    if args.node_features:
        write_node_features(
            graph_dir,
            resolve_raw(args.raw_dir, "road_network", args.city, args.road_network),
            graph, node_index, log)

    report(args.out_dir, graph_dir, needs_tiles=False, log=log)
    log(f"\nЭмбеддинги узлов:  python builders/train_node_emb.py --graph-dir {graph_dir}")
    log(f"Запуск:            python train.py experiment=giftte_graph city={args.city} "
        f"dataset.base_dir={args.out_dir.parent.resolve()}")


if __name__ == "__main__":
    main()
