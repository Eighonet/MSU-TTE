"""
src/giftte/engine.py
====================
Движок GIF-TTE для общего раннера (`python train.py experiment=giftte`).

Порядок работы:
  1. подключить внешний чекаут SubGNN и указать ему PROJECT_ROOT города;
  2. собрать графовые и тайловые датасеты и **состыковать их по поездкам**;
  3. отсеять выбросы по IQR, посчитанному на train-сплите;
  4. обучить скейлеры на train, обучить модель, прогнать тест.

При ``model.use_tiles: false`` шаги с тайлами пропускаются целиком: не читаются ни
index.csv, ни .npz, цель берётся из метки подграфа в subgraphs.pth, а модель состоит
из одной графовой ветки и головы.

Сплиты берутся из ``subgraphs.pth`` (в нём уже есть колонка train/val/test), а не
из ``random_split``: перемешивать тайловую сторону независимо от графовой нельзя.
"""

from __future__ import annotations

import csv
import json

from functools import partial
from pathlib import Path
from typing import Dict, List

import lightning.pytorch as pl
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.common import (cfg_deterministic, plot_predictions, resolve_device,
                        seed_everything, write_best_metric)

from .alignment import (SPLITS, SplitAlignment, build_alignment,
                        build_graph_only_alignment, check_split_sizes,
                        parse_subgraph_lines)
from .dataset import GIFTTEDataset, giftte_collate
from .model import GIFTTE
from .subgnn_bridge import bind_subgnn, pad_value
from .subgraph_dataset import SubgraphDataset
from .tile_data import PrecomputedTripDataset, iqr_bounds
from .utils import FeatureScaler, VectorScaler


class _BestMetricTracker(pl.Callback):
    """Минимальный val_mae за все эпохи — то, что движок возвращает Optuna.

    Читать ``trainer.callback_metrics`` после ``trainer.test()`` нельзя: там уже
    лежат тестовые значения, а до этого — значение последней эпохи, а не лучшей.
    """

    def __init__(self, monitor: str = "val_mae"):
        self.monitor = monitor
        self.best = float("inf")

    def on_validation_end(self, trainer, pl_module):
        # Именно on_validation_end, а не on_validation_epoch_end: колбэчные хуки
        # *_epoch_end Lightning вызывает ДО одноимённого хука самого модуля, то есть
        # до того, как модель залогирует val_mae за эту эпоху. По той же причине
        # EarlyStopping/ModelCheckpoint тоже читают метрики на on_validation_end.
        if trainer.sanity_checking:
            return
        value = trainer.callback_metrics.get(self.monitor)
        if value is None:
            return
        self.best = min(self.best, float(value))


def _subgnn_paths(cfg: DictConfig) -> Dict[str, str]:
    keys = ("graph_path", "subgraph_path", "embedding_path", "similarities_path",
            "shortest_paths_path", "degree_dict_path", "ego_graph_path")
    return {key: cfg.model.subgnn.get(key) for key in keys}


def _build_graph_datasets(subgnn, dataset_cls, pad, splits: List[str]) -> Dict[str, object]:
    out = {}
    for split in splits:
        sub_g = getattr(subgnn, f"{split}_sub_G", None)
        if not sub_g:
            continue
        out[split] = dataset_cls(
            sub_g,
            getattr(subgnn, f"{split}_sub_G_label"),
            getattr(subgnn, f"{split}_cc_ids"),
            getattr(subgnn, f"{split}_N_border"),
            subgnn.shortest_paths,
            multilabel=False,
            multilabel_binarizer=None,
            pad_value=pad,
        )
    return out




def _apply_outlier_filter(cfg: DictConfig, alignment: Dict[str, SplitAlignment],
                          targets: np.ndarray, log) -> Dict[str, SplitAlignment]:
    """Отсев выбросов по IQR: границы считаются на train, применяются ко всем сплитам."""

    filter_cfg = cfg.dataset.outlier_filter
    if not bool(filter_cfg.enabled):
        log("[outliers] фильтр выключен — используем все поездки")
        return alignment

    method = str(filter_cfg.method).lower()
    if method != "iqr":
        raise ValueError(f"dataset.outlier_filter.method: поддерживается только 'iqr', "
                         f"получено {method!r}")

    train_positions = alignment["train"].tile_positions
    if not train_positions:
        raise ValueError("Пустой train-сплит: не на чем считать границы IQR")

    train_targets = targets[np.asarray(train_positions, dtype=np.int64)]
    multiplier = float(filter_cfg.multiplier)
    lower, upper = iqr_bounds(train_targets, multiplier)

    q25, q75 = np.percentile(train_targets, [25.0, 75.0])
    log(f"[outliers] IQR по train: q25={q25:.1f}s q75={q75:.1f}s "
        f"IQR={q75 - q25:.1f}s multiplier={multiplier}")
    log(f"[outliers] границы: [{lower:.1f}s, {upper:.1f}s]")

    keep_mask = (targets >= lower) & (targets <= upper)
    keep_positions = set(np.flatnonzero(keep_mask).tolist())

    filtered = {}
    for split in SPLITS:
        before = len(alignment[split])
        filtered[split] = alignment[split].filtered(keep_positions)
        after = len(filtered[split])
        if before:
            log(f"[outliers] {split}: оставлено {after} / {before} "
                f"(отброшено {before - after})")

    kept_targets = targets[keep_mask]
    if kept_targets.size:
        log(f"[outliers] диапазон оставшихся target_sec: "
            f"{kept_targets.min():.1f}..{kept_targets.max():.1f}s")
    return filtered


def _fit_scalers(tile_ds: PrecomputedTripDataset, positions: List[int], log):
    tile_scaler, trip_scaler = FeatureScaler(), VectorScaler()
    for pos in tqdm(positions, desc="Fitting scalers", unit="trip"):
        tiles, trip = tile_ds.raw_arrays(pos)
        tile_scaler.partial_fit(tiles)
        trip_scaler.partial_fit(trip[None, :])
    tile_scaler.finalize()
    trip_scaler.finalize()
    log(f"[scalers] обучены на {len(positions)} train-поездках")
    return tile_scaler, trip_scaler


def _make_dataset(alignment: SplitAlignment, graph_ds, tile_ds, tile_scaler,
                  trip_scaler, cfg: DictConfig) -> GIFTTEDataset:
    """tile_ds=None — графовый режим: цель берётся из метки подграфа."""
    return GIFTTEDataset(
        graph_dataset=Subset(graph_ds, alignment.graph_positions),
        tile_dataset=(Subset(tile_ds, alignment.tile_positions)
                      if tile_ds is not None else None),
        tile_scaler=tile_scaler,
        trip_scaler=trip_scaler,
        max_seq_len=cfg.dataset.max_seq_len,
        trip_ids=alignment.trip_ids if tile_ds is not None else None,
    )


def _make_loader(dataset, cfg: DictConfig, collate, shuffle: bool) -> DataLoader:
    num_workers = int(cfg.trainer.num_workers)
    return DataLoader(
        dataset,
        batch_size=int(cfg.trainer.batch_size),
        shuffle=shuffle,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def _batch_limit(value) -> float:
    """None/0 -> без ограничения (1.0), иначе число батчей для smoke-теста."""
    if value is None:
        return 1.0
    value = int(value)
    return 1.0 if value <= 0 else value


def run(cfg: DictConfig) -> float:
    log = print
    seed_everything(int(cfg.seed), deterministic=cfg_deterministic(cfg))
    device = resolve_device(cfg.device)

    # ---------- 1. SubGNN + PROJECT_ROOT города ----------
    graph_dir = Path(cfg.dataset.graph_dir).expanduser()
    subgnn_cls, subgnn_config = bind_subgnn(project_root=str(graph_dir))
    pad = pad_value(subgnn_config)
    log(f"[subgnn] PROJECT_ROOT={graph_dir}  PAD_VALUE={pad}")

    hparams = OmegaConf.to_container(cfg.model.subgnn.hparams, resolve=True)
    subgnn = subgnn_cls(hparams=hparams, **_subgnn_paths(cfg))
    subgnn.prepare_data()

    # prepare_data() готовит только train/val — без prepare_test_data() обращение к
    # test_cc_ids / test_*_cc_embed падает с AttributeError. Но вызывать его здесь
    # нельзя: prepare_test_data() перезаписывает self.anchors_neigh_int/border и
    # self.anchors_pos_int тестовыми версиями, то есть ломает обучение. Поэтому его
    # вызов отложен до конца fit() — см. шаг 9.
    want_test = bool(cfg.dataset.run_test) and bool(getattr(subgnn, "test_sub_G", None))

    use_tiles = bool(cfg.model.use_tiles)
    subgraphs_path = graph_dir / cfg.model.subgnn.subgraph_path

    # ---------- 2-3. Данные и стыковка ----------
    if use_tiles:
        tile_ds = PrecomputedTripDataset(cfg.dataset.index_csv, max_target_sec=None)
        log(f"[data] поездок в index.csv: {len(tile_ds)}")
        alignment = build_alignment(subgraphs_path, tile_ds.file_names, log=log)
        targets = tile_ds.targets_sec
    else:
        # Графовый режим: тайловой половины нет, цель — метка подграфа.
        tile_ds = None
        alignment, targets = build_graph_only_alignment(subgraphs_path, log=log)
        log(f"[data] подграфов в subgraphs.pth: {len(targets)}")
    check_split_sizes(alignment, subgnn, log=log)

    # ---------- 4. Отсев выбросов по IQR (границы — по train) ----------
    alignment = _apply_outlier_filter(cfg, alignment, targets, log)
    if not len(alignment["train"]) or not len(alignment["val"]):
        raise ValueError("После стыковки и фильтрации train или val пуст — обучать нечего")

    want_test = want_test and bool(len(alignment["test"]))
    graph_datasets = _build_graph_datasets(subgnn, SubgraphDataset, pad, ["train", "val"])

    # ---------- 5. Скейлеры (только train; в графовом режиме нечего скейлить) ----------
    if use_tiles:
        tile_scaler, trip_scaler = _fit_scalers(tile_ds, alignment["train"].tile_positions, log)
    else:
        tile_scaler = trip_scaler = None

    # ---------- 6. Датасеты и загрузчики ----------
    collate = partial(giftte_collate, pad_value=pad)
    datasets = {
        split: _make_dataset(alignment[split], graph_datasets[split], tile_ds,
                             tile_scaler, trip_scaler, cfg)
        for split in ("train", "val")
    }
    train_loader = _make_loader(datasets["train"], cfg, collate, shuffle=True)
    val_loader = _make_loader(datasets["val"], cfg, collate, shuffle=False)

    # ---------- 7. Модель ----------
    if use_tiles:
        tiles0, trip0 = tile_ds.raw_arrays(alignment["train"].tile_positions[0])
        tile_feature_dim, trip_feature_dim = int(tiles0.shape[1]), int(trip0.shape[0])
    else:
        tile_feature_dim = trip_feature_dim = 0
    model_kwargs = dict(
        use_tiles=use_tiles,
        tile_feature_dim=tile_feature_dim,
        trip_feature_dim=trip_feature_dim,
        max_seq_len=int(cfg.dataset.max_seq_len),
        emb_dim=int(cfg.model.emb_dim),
        trip_emb_dim=int(cfg.model.trip_emb_dim),
        trip_hidden_dim=int(cfg.model.trip_hidden_dim),
        dropout=float(cfg.model.dropout),
        freeze_subgnn=bool(cfg.model.freeze_subgnn),
        lr=float(cfg.trainer.lr),
        weight_decay=float(cfg.trainer.weight_decay),
        scheduler=OmegaConf.to_container(cfg.trainer.scheduler, resolve=True),
        pred_log_clip_min=float(cfg.model.pred_log_clip_min),
        pred_log_clip_max=float(cfg.model.pred_log_clip_max),
        max_epochs=int(cfg.trainer.epochs),
        log_step_loss=(str(_curves_cfg(cfg).get("granularity", "epoch")) == "step"),
    )
    model = GIFTTE(graph_model=subgnn, **model_kwargs)
    log(f"[model] режим: {'граф + тайлы' if use_tiles else 'только граф'}; "
        f"вход головы {model.head[0].in_features}")

    # ---------- 8. Trainer ----------
    save_dir = str(cfg.trainer.save_dir)
    tracker = _BestMetricTracker("val_mae")
    callbacks: List[pl.Callback] = [
        tracker,
        pl.callbacks.EarlyStopping(
            monitor="val_mae", mode="min",
            min_delta=float(cfg.trainer.early_stopping_min_delta),
            patience=int(cfg.trainer.early_stopping_patience),
        ),
        pl.callbacks.LearningRateMonitor(logging_interval="epoch"),
    ]
    checkpoint = None
    if bool(cfg.trainer.get("save_checkpoints", False)):
        checkpoint = pl.callbacks.ModelCheckpoint(
            monitor="val_mae", mode="min", save_top_k=1, dirpath=save_dir,
            filename="best-{epoch:02d}-{val_mae:.2f}",
        )
        callbacks.append(checkpoint)

    trainer = pl.Trainer(
        max_epochs=int(cfg.trainer.epochs),
        accelerator="gpu" if device == "cuda" else "cpu",
        devices=1,
        gradient_clip_val=float(cfg.trainer.grad_clip_norm),
        logger=pl.loggers.CSVLogger(save_dir=save_dir, name="giftte"),
        callbacks=callbacks,
        log_every_n_steps=10,
        deterministic=cfg_deterministic(cfg),
        limit_train_batches=_batch_limit(cfg.trainer.get("max_train_batches")),
        limit_val_batches=_batch_limit(cfg.trainer.get("max_val_batches")),
    )
    trainer.fit(model, train_loader, val_loader)

    # ---------- 9. Тест ----------
    # Только теперь: prepare_test_data() перетирает якорные патчи train/val, поэтому
    # после него обучаться уже нельзя.
    if want_test:
        subgnn.prepare_test_data()
        test_graph_ds = _build_graph_datasets(subgnn, SubgraphDataset, pad, ["test"])["test"]
        test_ds = _make_dataset(alignment["test"], test_graph_ds, tile_ds,
                                tile_scaler, trip_scaler, cfg)
        test_loader = _make_loader(test_ds, cfg, collate, shuffle=False)
        if checkpoint is not None and checkpoint.best_model_path:
            model = GIFTTE.load_from_checkpoint(checkpoint.best_model_path,
                                                graph_model=subgnn, **model_kwargs)
        trainer.test(model, test_loader, verbose=False)
        _plot_test_predictions(model, save_dir, cfg)

    _write_curves(model, cfg, save_dir, log)

    best_val_mae = tracker.best
    log(f"[result] лучший val MAE: {best_val_mae:.2f} сек")
    write_best_metric(cfg, best_val_mae)
    return float(best_val_mae)


# --------------------------------------------------------------- кривые обучения
CURVE_PANELS = (("loss", "лосс (MSE по log1p)"), ("mae", "MAE, сек"),
                ("mape", "MAPE, %"), ("r2", "R²"))


def _curves_cfg(cfg: DictConfig):
    node = cfg.trainer.get("curves") if "curves" in cfg.trainer else None
    return node if node is not None else {}


def _write_curves(model: GIFTTE, cfg: DictConfig, save_dir: str, log) -> None:
    """history.csv (строка на эпоху, train и val рядом) и curves.png.

    CSVLogger от Lightning пишет train и val в разные строки — они логируются в
    разных хуках, — поэтому для графиков его вывод приходится сводить по номеру
    эпохи. Модель копит готовую историю сама (GIFTTE.history), здесь остаётся
    только выгрузить её.
    """
    curves = _curves_cfg(cfg)
    if not bool(curves.get("enabled", True)) or not model.history:
        return

    epochs = sorted(model.history)
    columns = sorted({name for row in model.history.values() for name in row})
    path = Path(save_dir) / "history.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch"] + columns)
        for epoch in epochs:
            row = model.history[epoch]
            writer.writerow([epoch] + [row.get(name, "") for name in columns])
    log(f"[curves] история по эпохам -> {path}")

    if model.test_metrics:
        test_path = Path(save_dir) / "test_metrics.json"
        test_path.write_text(json.dumps(model.test_metrics, indent=2), encoding="utf-8")
        log(f"[curves] метрики теста -> {test_path}")

    if bool(curves.get("plot", True)):
        _plot_curves(model.history, epochs, Path(save_dir) / "curves.png", cfg, log)


def _plot_curves(history, epochs, path: Path, cfg: DictConfig, log) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
    except ImportError:
        log("[curves] matplotlib не установлен, curves.png не рисуем "
            "(history.csv на месте). pip install matplotlib")
        return

    panels = [(metric, title) for metric, title in CURVE_PANELS
              if any(f"{split}_{metric}" in history[e] for e in epochs for split in ("train", "val"))]
    if not panels:
        return

    rows = (len(panels) + 1) // 2
    figure, axes = plt.subplots(rows, 2, figsize=(11, 4 * rows), squeeze=False)
    for index, (metric, title) in enumerate(panels):
        axis = axes[index // 2][index % 2]
        for split, style in (("train", "-"), ("val", "--")):
            key = f"{split}_{metric}"
            points = [(e, history[e][key]) for e in epochs if key in history[e]]
            if points:
                axis.plot([e for e, _ in points], [v for _, v in points], style, label=split)
        axis.set_title(title)
        axis.set_xlabel("эпоха")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))   # эпохи целые
        axis.grid(alpha=0.3)
        axis.legend()
    for index in range(len(panels), rows * 2):
        axes[index // 2][index % 2].axis("off")

    figure.suptitle(f"GIF-TTE — {cfg.city}"
                    + ("" if bool(cfg.model.use_tiles) else " (только граф)"))
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    log(f"[curves] графики -> {path}")


def _plot_test_predictions(model: GIFTTE, save_dir: str, cfg: DictConfig) -> None:
    predictions = getattr(model, "last_test_predictions", None)
    if predictions is None:
        return
    preds, targets = predictions
    plot_predictions(preds, targets, np.abs(preds - targets),
                     str(Path(save_dir) / "test_predictions.png"),
                     f"GIF-TTE — {cfg.city}")
