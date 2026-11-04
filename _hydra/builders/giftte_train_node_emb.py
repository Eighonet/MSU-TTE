#!/usr/bin/env python3
"""
builders/train_node_emb.py
==========================
Обучает эмбеддинги узлов графа и сохраняет их как graphsaint_gcn_embeddings.pth —
файл, который SubGNN грузит в read_data() и из ширины которого берёт node_embed_size.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.utils import negative_sampling

try:                                        # штатный сэмплер требует torch-sparse
    from torch_geometric.loader import GraphSAINTRandomWalkSampler
    import torch_geometric.typing as _pyg_typing
    # Проверять импорт SparseTensor бесполезно: без torch-sparse PyG подставляет
    # заглушку, которая падает только при создании объекта.
    _HAS_PYG_SAINT = bool(getattr(_pyg_typing, "WITH_TORCH_SPARSE", False))
except Exception:                           # pragma: no cover - зависит от окружения
    GraphSAINTRandomWalkSampler = None
    _HAS_PYG_SAINT = False


def log(msg: str) -> None:
    print(msg, flush=True)


class TrainNet(nn.Module):
    """Двухслойный энкодер, как ``model.TrainNet(in, hidden, out, conv, dropout)``."""

    def __init__(self, in_dim: int, hidden: int, output: int, conv: str = "gcn",
                 dropout: float = 0.5):
        super().__init__()
        layer = {"gcn": GCNConv, "sage": SAGEConv}.get(conv)
        if layer is None:
            raise ValueError(f"неизвестный тип свёртки: {conv}")
        self.conv1 = layer(in_dim, hidden)
        self.conv2 = layer(hidden, output)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


class RandomWalkSampler:
    """Сэмплер подграфов случайными блужданиями — замена GraphSAINTRandomWalkSampler.

    Штатный сэмплер PyG требует torch-sparse, который ставится только сборкой под
    конкретную версию torch. Логика здесь та же, что в GraphSAINT: на каждом шаге
    берём ``batch_size`` стартовых узлов, проходим ``walk_length`` шагов случайного
    блуждания, объединяем посещённые узлы и берём индуцированный подграф.

    Маски рёбер (train/val/test) переносятся по исходным идентификаторам рёбер,
    поэтому разбиение сохраняется.
    """

    def __init__(self, data: Data, batch_size: int, walk_length: int, num_steps: int,
                 seed: int = 42):
        self.data = data
        self.batch_size = batch_size
        self.walk_length = walk_length
        self.num_steps = num_steps
        self.rng = np.random.default_rng(seed)

        edge_index = data.edge_index.numpy()
        self.n_nodes = int(data.num_nodes)
        # списки смежности в формате CSR
        both = np.concatenate([edge_index, edge_index[::-1]], axis=1)
        order = np.argsort(both[0], kind="stable")
        self.neighbours = both[1][order]
        counts = np.bincount(both[0], minlength=self.n_nodes)
        self.offsets = np.concatenate([[0], np.cumsum(counts)])

    def _walk(self, roots: np.ndarray) -> np.ndarray:
        current = roots.copy()
        visited = [roots]
        for _ in range(self.walk_length):
            starts, ends = self.offsets[current], self.offsets[current + 1]
            degree = ends - starts
            alive = degree > 0
            if not alive.any():
                break
            picks = starts[alive] + (self.rng.random(alive.sum()) * degree[alive]).astype(np.int64)
            current = current.copy()
            current[alive] = self.neighbours[picks]
            visited.append(current)
        return np.unique(np.concatenate(visited))

    def __len__(self) -> int:
        return self.num_steps

    def __iter__(self):
        edge_index = self.data.edge_index
        for _ in range(self.num_steps):
            roots = self.rng.integers(0, self.n_nodes, size=self.batch_size)
            nodes = self._walk(roots)

            keep = np.zeros(self.n_nodes, dtype=bool)
            keep[nodes] = True
            src, dst = edge_index[0].numpy(), edge_index[1].numpy()
            edge_mask = keep[src] & keep[dst]
            edge_ids = np.flatnonzero(edge_mask)

            remap = np.full(self.n_nodes, -1, dtype=np.int64)
            remap[nodes] = np.arange(len(nodes))
            sub_edge_index = torch.from_numpy(
                np.stack([remap[src[edge_ids]], remap[dst[edge_ids]]]))

            batch = Data(x=self.data.x[torch.from_numpy(nodes)],
                         edge_index=sub_edge_index)
            batch.num_nodes = len(nodes)
            ids = torch.from_numpy(edge_ids)
            for name in ("train_mask", "val_mask", "test_mask"):
                setattr(batch, name, getattr(self.data, name)[ids])
            yield batch


def make_loader(data: Data, hp, seed: int):
    if _HAS_PYG_SAINT:
        return GraphSAINTRandomWalkSampler(
            data, batch_size=hp["batch_size"], walk_length=hp["walk_length"],
            num_steps=hp["num_steps"], sample_coverage=0, save_dir=None)
    return RandomWalkSampler(data, hp["batch_size"], hp["walk_length"],
                             hp["num_steps"], seed=seed)


def edge_scores(embeddings: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """Скор ребра — скалярное произведение эмбеддингов концов (``utils.el_dot``)."""
    return (embeddings[edges[0]] * embeddings[edges[1]]).sum(dim=-1)


def link_prediction_loss(embeddings, pos_edges, neg_edges):
    scores = torch.cat([edge_scores(embeddings, pos_edges),
                        edge_scores(embeddings, neg_edges)])
    target = torch.cat([torch.ones(pos_edges.size(1)),
                        torch.zeros(neg_edges.size(1))]).to(scores.device)
    return F.binary_cross_entropy_with_logits(scores, target), scores, target


@torch.no_grad()
def roc_auc(scores: torch.Tensor, target: torch.Tensor) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(target.cpu().numpy(), scores.cpu().numpy()))


def build_data(graph_dir: Path, seed: int) -> Data:
    """Читает edge_list.txt и node_features.npy, как preprocess.read_graphs."""
    graph = nx.read_edgelist(graph_dir / "edge_list.txt", nodetype=int)
    if not nx.is_connected(graph):
        raise SystemExit("Граф не связный.")
    nodes = sorted(graph.nodes())
    if nodes != list(range(len(nodes))):
        raise SystemExit("Узлы должны быть пронумерованы подряд от 0 — иначе строки "
                         "эмбеддингов не совпадут с узлами SubGNN.")

    features_path = graph_dir / "node_features.npy"
    if features_path.exists():
        x = torch.from_numpy(np.load(features_path).astype(np.float32))
        log(f"[data] признаки узлов: {tuple(x.shape)}")
    else:
        # Оригинальный preprocess.read_graphs берёт np.eye(N). На дорожном графе
        # это неподъёмно, поэтому требуем настоящие признаки.
        raise SystemExit(
            f"Не найден {features_path}. Соберите его."
        )
    if x.shape[0] != len(nodes):
        raise SystemExit(f"node_features.npy: {x.shape[0]} строк при {len(nodes)} узлах")

    edge_index = torch.tensor(list(graph.edges), dtype=torch.long).t().contiguous()
    n_edges = edge_index.size(1)

    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(n_edges, generator=generator)
    n_train, n_val = 8 * n_edges // 10, n_edges // 10
    masks = {}
    for name, idx in (("train", order[:n_train]),
                      ("val", order[n_train:n_train + n_val]),
                      ("test", order[n_train + n_val:])):
        mask = torch.zeros(n_edges, dtype=torch.bool)
        mask[idx] = True
        masks[name] = mask

    log(f"[data] узлов {len(nodes)}, рёбер {n_edges} "
        f"(train/val/test = {int(masks['train'].sum())}/{int(masks['val'].sum())}/"
        f"{int(masks['test'].sum())})")
    return Data(x=x, edge_index=edge_index, train_mask=masks["train"],
                val_mask=masks["val"], test_mask=masks["test"])


def run_epoch(model, optimizer, loader, device):
    model.train()
    total_loss, val_scores, val_targets = 0.0, [], []
    for batch in loader:
        batch = batch.to(device)
        pos = batch.edge_index[:, batch.train_mask]
        if pos.size(1) == 0:
            continue
        neg = negative_sampling(pos, num_nodes=batch.num_nodes,
                                num_neg_samples=max(1, pos.size(1) // 4))
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index)
        loss, _scores, _target = link_prediction_loss(out, pos, neg)
        if torch.isnan(loss):
            continue
        loss.backward()
        optimizer.step()
        total_loss += float(loss)

        val_pos = batch.edge_index[:, batch.val_mask]
        if val_pos.size(1) > 0:
            with torch.no_grad():
                val_neg = negative_sampling(val_pos, num_nodes=batch.num_nodes,
                                            num_neg_samples=max(1, val_pos.size(1) // 4))
                _l, scores, target = link_prediction_loss(model(batch.x, batch.edge_index),
                                                          val_pos, val_neg)
            val_scores.append(scores)
            val_targets.append(target)

    if not val_scores:
        return total_loss, float("nan")
    return total_loss, roc_auc(torch.cat(val_scores), torch.cat(val_targets))


def train_one(data, hp, epochs, device, checkpoint: Path, seed: int = 42):
    model = TrainNet(data.x.shape[1], hp["hidden"], hp["output"], "gcn", hp["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    loader = make_loader(data, hp, seed)

    best_auc = -1.0
    for epoch in range(epochs):
        loss, auc = run_epoch(model, optimizer, loader, device)
        if not np.isnan(auc) and auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), checkpoint)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            log(f"    эпоха {epoch + 1:3d}/{epochs}  loss={loss:.4f}  val_roc={auc:.4f}")
    return model, best_auc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph-dir", type=Path, required=True,
                        help="каталог с edge_list.txt и node_features.npy")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--output-dim", type=int, default=64,
                        help="POSSIBLE_OUTPUT из config_prepare_dataset.py")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--walk-length", type=int, default=32)
    parser.add_argument("--num-steps", type=int, default=32)
    parser.add_argument("--search", action="store_true",
                        help="покоординатный перебор по сетке из config_prepare_dataset.py")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42, help="RANDOM_SEED из конфига")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          or args.device == "cuda" else "cpu")
    log(f"[emb] устройство: {device}; сэмплер: "
        + ("GraphSAINT из PyG" if _HAS_PYG_SAINT else "встроенный RandomWalkSampler "
           "(torch-sparse не установлен)"))

    data = build_data(args.graph_dir, args.seed)
    checkpoint = args.graph_dir / "best_model.pth"

    hp = {"hidden": args.hidden, "output": args.output_dim, "lr": args.lr, "wd": args.wd,
          "dropout": args.dropout, "batch_size": args.batch_size,
          "walk_length": args.walk_length, "num_steps": args.num_steps}

    grid = {"hidden": [128, 256, 512], "lr": [0.001, 0.005], "wd": [5e-4, 5e-5],
            "dropout": [0.4, 0.5], "batch_size": [128, 256]}

    best_hp, best_auc = dict(hp), -1.0          # копия, а не ссылка (см. шапку)
    if args.search:
        for name, values in grid.items():
            for value in values:
                trial = dict(best_hp)
                trial[name] = value
                log(f"[emb] проба {name}={value}: {trial}")
                _model, auc = train_one(data, trial, args.epochs, device, checkpoint, args.seed)
                if auc > best_auc:
                    best_auc, best_hp = auc, dict(trial)
            log(f"[emb] лучшее по {name}: {best_hp[name]} (val_roc={best_auc:.4f})")
    log(f"[emb] обучаем финальную модель: {best_hp}")
    model, best_auc = train_one(data, best_hp, args.epochs, device, checkpoint, args.seed)

    # Эмбеддинги снимаем с ЛУЧШЕГО чекпоинта, а не с последних весов
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    with torch.no_grad():
        embeddings = model(data.x.to(device), data.edge_index.to(device)).cpu()

    out_path = args.graph_dir / "graphsaint_gcn_embeddings.pth"
    torch.save(embeddings, out_path)
    with open(args.graph_dir / "node_emb.log", "w") as fout:
        json.dump({"best_hyperparameters": best_hp, "best_val_roc": best_auc,
                   "shape": list(embeddings.shape)}, fout, indent=2)
    log(f"[emb] записан {out_path.name} {tuple(embeddings.shape)} "
        f"(лучший val ROC {best_auc:.4f})")


if __name__ == "__main__":
    main()
