#!/usr/bin/env python3
"""
builders/make_shortest_paths.py
===============================
Строит ``shortest_path_matrix.npy`` для уже готового датасета — по существующему
``edge_list.txt``, ничего больше не трогая.

Это аналог оригинального ``precompute_graph_metrics.py`` (там тот же расчёт делался
через SNAP), пригодный для датасета, который собран не ``prepare_graph.py``:
нумерацию узлов, ``subgraphs.pth`` и эмбеддинги скрипт не меняет.

Что получается
--------------
Плотная матрица **(N, N)**: ``matrix[i, j]`` — расстояние от узла i до узла j
**в рёбрах** (число хопов). Диагональ нулевая, матрица симметрична, нумерация
0-based — ровно то, что индексирует ``SubgraphDataset``.

Недостижимые пары остаются нулями (соглашение оригинала), а ноль в
``sim = 1/(min_sp + 1)`` означает максимальную близость, а не отсутствие пути.
Поэтому граф обязан быть связным — проверяется явно.

Память
------
Матрица плотная: ``N² × размер_элемента``. Считается чанками прямо в файл через
``np.lib.format.open_memmap``, так что на сборку много RAM не нужно. Но обучение
грузит её целиком (``np.load`` + ``torch.from_numpy``), так что **на тренировке
потребуется примерно столько же RAM, сколько весит файл**:

    N = 5 000    float32 →  0.1 ГБ
    N = 20 000   float32 →  1.6 ГБ
    N = 72 000   float32 → 20.7 ГБ   (uint16 → 10.4 ГБ)

Если не влезает — не урезайте граф здесь: нумерация узлов должна остаться
согласованной с ``subgraphs.pth`` и файлом эмбеддингов. Пересоберите датасет
целиком: ``prepare_graph.py --max-nodes N`` перенумерует всё заодно.

Примеры
-------
    python builders/giftte_make_shortest_paths.py --graph-dir data/giftte_data_rome/graph
    python builders/giftte_make_shortest_paths.py --graph-dir <dir> --dtype uint16
    python builders/giftte_make_shortest_paths.py --graph-dir <dir> --limit-gb 24 --chunk 512
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np

DTYPES = ("uint8", "uint16", "float32", "float64")


def log(msg: str) -> None:
    print(msg, flush=True)


def human_size(num_bytes: float) -> str:
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if num_bytes < 1024 or unit == "ГБ":
            return f"{num_bytes:.2f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.2f} ГБ"


def read_graph(edge_list: Path) -> nx.Graph:
    if not edge_list.is_file():
        sys.exit(f"Не найден {edge_list}")
    # Без nodetype, как это делает SubGNN.read_data: метки приходят строками.
    graph = nx.read_edgelist(edge_list)
    try:
        nodes = sorted(int(n) for n in graph.nodes())
    except ValueError as exc:
        sys.exit(f"{edge_list}: метки узлов должны быть целыми числами ({exc})")

    if nodes != list(range(len(nodes))):
        sys.exit(
            f"{edge_list}: узлы обязаны быть целыми подряд от 0 до N-1 "
            f"(найдено {len(nodes)} узлов, min={nodes[0]}, max={nodes[-1]}).\n"
            f"SubGNN отображает узел n в n+1 и индексирует этим таблицу эмбеддингов "
            f"из ровно N+1 строк, поэтому пропуски и чужие идентификаторы (например "
            f"OSM id) ломают индексацию. Перенумеруйте граф и согласованно — "
            f"subgraphs.pth, эмбеддинги и node_features.npy."
        )

    graph = nx.relabel_nodes(graph, {n: int(n) for n in graph.nodes()})
    log(f"[graph] узлов {graph.number_of_nodes()}, рёбер {graph.number_of_edges()}")
    return graph


def check_connected(graph: nx.Graph) -> None:
    if nx.is_connected(graph):
        return
    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    sys.exit(
        f"Граф не связный: {len(components)} компонент, наибольшая — "
        f"{len(components[0])} из {graph.number_of_nodes()} узлов.\n"
        f"Недостижимые пары получили бы расстояние 0, то есть максимальную близость "
        f"в SubgraphDataset. Пересоберите датасет по наибольшей компоненте — "
        f"prepare_rome_graph.py делает это сам."
    )


def _rows_scipy(graph: nx.Graph, n: int, chunk: int):
    """Расстояния чанками строк: BFS из scipy, C-уровень."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path

    edges = np.asarray(graph.edges(), dtype=np.int64)
    data = np.ones(len(edges) * 2, dtype=np.int8)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    adjacency = csr_matrix((data, (rows, cols)), shape=(n, n))

    for start in range(0, n, chunk):
        indices = np.arange(start, min(start + chunk, n))
        distances = shortest_path(adjacency, method="D", unweighted=True,
                                  directed=False, indices=indices)
        yield start, distances


def _rows_networkx(graph: nx.Graph, n: int, chunk: int):
    """Запасной путь без scipy: BFS из networkx, заметно медленнее."""
    buffer = np.zeros((chunk, n), dtype=np.float64)
    filled, start = 0, 0
    for src in range(n):
        buffer[filled] = np.inf
        lengths = nx.single_source_shortest_path_length(graph, src)
        idx = np.fromiter(lengths.keys(), dtype=np.int64, count=len(lengths))
        val = np.fromiter(lengths.values(), dtype=np.float64, count=len(lengths))
        buffer[filled, idx] = val
        filled += 1
        if filled == chunk or src == n - 1:
            yield start, buffer[:filled].copy()
            start, filled = src + 1, 0


def build(graph: nx.Graph, out_path: Path, dtype: str, chunk: int, use_scipy: bool):
    n = graph.number_of_nodes()
    # Пишем сразу в файл: держать (N, N) в памяти на сборке незачем.
    matrix = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.dtype(dtype),
                                       shape=(n, n))
    max_value = (np.iinfo(dtype).max
                 if np.issubdtype(np.dtype(dtype), np.integer) else None)
    rows = _rows_scipy if use_scipy else _rows_networkx

    longest, started = 0, time.time()
    for start, distances in rows(graph, n, chunk):
        # Недостижимое (inf) -> 0, как в оригинале. Связность уже проверена, так что
        # inf здесь быть не должно; остаётся как страховка.
        finite = np.isfinite(distances)
        if finite.any():
            longest = max(longest, int(distances[finite].max()))
        distances = np.where(finite, distances, 0.0)

        if max_value is not None and longest > max_value:
            out_path.unlink(missing_ok=True)
            sys.exit(f"Диаметр графа уже {longest}, в {dtype} помещается только "
                     f"{max_value}. Возьмите --dtype uint16 или float32.")

        matrix[start:start + distances.shape[0]] = distances.astype(dtype)
        done = start + distances.shape[0]
        elapsed = time.time() - started
        eta = elapsed / done * (n - done)
        log(f"[sp] {done}/{n} строк  прошло {elapsed:.0f}с  осталось ~{eta:.0f}с")

    matrix.flush()
    del matrix
    return longest


def verify(out_path: Path, graph: nx.Graph, samples: int, seed: int) -> None:
    """Сверяет случайные строки с прямым BFS и проверяет базовые свойства."""
    matrix = np.load(out_path, mmap_mode="r")
    n = graph.number_of_nodes()
    diagonal_ok = all(matrix[i, i] == 0 for i in range(min(n, 1000)))

    rng = np.random.default_rng(seed)
    sources = rng.choice(n, size=min(samples, n), replace=False)
    mismatches = 0
    for src in sources:
        reference = nx.single_source_shortest_path_length(graph, int(src))
        row = matrix[int(src)]
        for dst, distance in reference.items():
            if float(row[dst]) != float(distance):
                mismatches += 1
                break
        if float(row[int(src)]) != 0.0:
            mismatches += 1

    symmetric = True
    for src in sources[:20]:
        for dst in sources[:20]:
            if float(matrix[int(src), int(dst)]) != float(matrix[int(dst), int(src)]):
                symmetric = False
                break

    log(f"[check] диагональ нулевая: {diagonal_ok}")
    log(f"[check] симметрична (по выборке): {symmetric}")
    log(f"[check] строк сверено с BFS: {len(sources)}, расхождений: {mismatches}")
    if not (diagonal_ok and symmetric) or mismatches:
        sys.exit("Проверка не прошла — матрицу использовать нельзя.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--graph-dir", type=Path,
                        help="каталог датасета с edge_list.txt; туда же пишется матрица")
    source.add_argument("--edge-list", type=Path, help="путь к edge_list.txt напрямую")
    parser.add_argument("--out", type=Path, default=None,
                        help="куда писать (по умолчанию <graph-dir>/shortest_path_matrix.npy)")
    parser.add_argument("--dtype", default="float32", choices=DTYPES,
                        help="float32 хранит хопы точно и вдвое меньше оригинального "
                             "float64; uint16 ещё вдвое меньше, но нужен свежий PyTorch")
    parser.add_argument("--chunk", type=int, default=256,
                        help="сколько строк считать за раз")
    parser.add_argument("--limit-gb", type=float, default=4.0,
                        help="предохранитель: отказаться, если файл больше этого")
    parser.add_argument("--force", action="store_true",
                        help="перезаписать существующий файл")
    parser.add_argument("--no-scipy", action="store_true",
                        help="считать через networkx, даже если есть scipy (медленнее)")
    parser.add_argument("--verify-samples", type=int, default=20,
                        help="сколько строк сверить с прямым BFS (0 — не проверять)")
    parser.add_argument("--seed", type=int, default=12)
    args = parser.parse_args()

    edge_list = args.edge_list or (args.graph_dir / "edge_list.txt")
    out_path = args.out or ((args.graph_dir or edge_list.parent) / "shortest_path_matrix.npy")

    if out_path.exists() and not args.force:
        sys.exit(f"{out_path} уже существует. Перезаписать — с --force.")

    graph = read_graph(edge_list)
    check_connected(graph)

    n = graph.number_of_nodes()
    size_bytes = n * n * np.dtype(args.dtype).itemsize
    size_gb = size_bytes / 1e9
    log(f"[sp] матрица {n}x{n} ({args.dtype}) — {human_size(size_bytes)}")
    if size_gb > args.limit_gb:
        sys.exit(
            f"Это больше лимита --limit-gb={args.limit_gb}. Варианты:\n"
            f"  * --dtype uint16 (вдвое меньше; диаметр должен влезть в 65535);\n"
            f"  * поднять --limit-gb, если столько RAM на обучении действительно есть "
            f"— матрица грузится целиком;\n"
            f"  * пересобрать датасет на подграфе: prepare_rome_graph.py --max-nodes N "
            f"(перенумерует узлы согласованно во всех файлах)."
        )

    use_scipy = not args.no_scipy
    if use_scipy:
        try:
            import scipy  # noqa: F401
        except ImportError:
            use_scipy = False
    log(f"[sp] BFS через {'scipy' if use_scipy else 'networkx'}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    diameter = build(graph, out_path, args.dtype, args.chunk, use_scipy)
    log(f"[sp] готово: {out_path} (диаметр графа {diameter})")

    if args.verify_samples:
        verify(out_path, graph, args.verify_samples, args.seed)
    log("[sp] матрица готова к обучению")


if __name__ == "__main__":
    main()
