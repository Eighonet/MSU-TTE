"""
src/deeptte/engine.py
======================
train_one_epoch / evaluate перенесены из DeepTTE_train.ipynb без изменений
логики. run(cfg) — замена argparse-блока main() на Hydra DictConfig.
"""

import contextlib
import math
import os
import shutil
import sys
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from src.common import (cfg_deterministic, limit_loader, EarlyStopper, log_epoch, mape_loss, open_log, plot_predictions,
                        resolve_device, seed_everything, write_best_metric)
from src.deeptte.data import NORM_STATS, DeepTTEDataset, collate_fn, denormalize


@contextlib.contextmanager
def _deeptte_import_cwd(data_dir: str):
    """Временный cwd, в котором апстримный DeepTTE находит свой config.json.

    base/Attr.py из UrbComp/DeepTTE читает захардкоженный относительный путь
    'deeptte_data/config.json' прямо на уровне модуля, то есть в момент импорта
    и без учёта города. Подкладываем во временный каталог ссылку deeptte_data →
    data_dir текущего города и импортируем оттуда.
    """
    prev_cwd = os.getcwd()
    data_dir = os.path.abspath(data_dir)
    tmp_root = tempfile.mkdtemp(prefix="deeptte_cwd_")
    link = os.path.join(tmp_root, "deeptte_data")
    try:
        try:
            os.symlink(data_dir, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            # symlink недоступен (нет прав / Windows без dev mode) — Attr.py
            # нужен только config.json, копируем его.
            os.makedirs(link, exist_ok=True)
            shutil.copy(os.path.join(data_dir, "config.json"),
                        os.path.join(link, "config.json"))
        os.chdir(tmp_root)
        yield
    finally:
        os.chdir(prev_cwd)
        shutil.rmtree(tmp_root, ignore_errors=True)


def train_one_epoch(model, loader, optimizer, alpha: float, device: str):
    model.train()
    total_mse = total_mae = total_mape = 0.0

    for attr, traj in loader:
        attr = {k: v.to(device) for k, v in attr.items()}
        traj = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in traj.items()}

        entire_out, (local_out, lens) = model(attr, traj, NORM_STATS)

        label = attr["time"].view(-1, 1)
        entire_loss = F.mse_loss(entire_out, label)

        seg_label = nn.utils.rnn.pack_padded_sequence(
            label.unsqueeze(1).expand(-1, traj["lngs"].shape[1], -1),
            lens, batch_first=True, enforce_sorted=False
        )[0]
        local_loss = F.mse_loss(local_out, seg_label)

        loss = alpha * local_loss + (1 - alpha) * entire_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        # denormalize возвращает минуты — переводим в секунды, чтобы метрики
        # были в тех же единицах, что у GridLSTM/MURAT/WDR и их можно было
        # сравнивать между моделями в одной таблице find_best_trial.py.
        pred_s = denormalize(entire_out.detach(), "time") * 60.0
        label_s = denormalize(label.detach(), "time") * 60.0
        B = label.shape[0]
        total_mse += F.mse_loss(pred_s, label_s).item() * B
        total_mae += F.l1_loss(pred_s, label_s).item() * B
        total_mape += mape_loss(pred_s, label_s).item() * B

    n = len(loader.dataset)
    return total_mse / n, total_mae / n, (total_mape / n) * 100


@torch.no_grad()
def evaluate(model, loader, device: str):
    model.eval()
    total_mse = total_mae = total_mape = 0.0
    all_preds, all_targets = [], []

    for attr, traj in loader:
        attr = {k: v.to(device) for k, v in attr.items()}
        traj = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in traj.items()}

        entire_out = model(attr, traj, {"kernel_size": model.kernel_size})

        label = attr["time"].view(-1, 1)
        pred_s = denormalize(entire_out, "time") * 60.0      # минуты → секунды
        label_s = denormalize(label, "time") * 60.0

        B = label.shape[0]
        total_mse += F.mse_loss(pred_s, label_s).item() * B
        total_mae += F.l1_loss(pred_s, label_s).item() * B
        total_mape += mape_loss(pred_s, label_s).item() * B

        all_preds.append(pred_s.cpu().numpy())
        all_targets.append(label_s.cpu().numpy())

    import numpy as np
    n = len(loader.dataset)
    preds_np = np.concatenate(all_preds).flatten()
    targets_np = np.concatenate(all_targets).flatten()
    errors_np = np.abs(preds_np - targets_np)

    return total_mse / n, total_mae / n, (total_mape / n) * 100, preds_np, targets_np, errors_np


def run(cfg: DictConfig) -> float:
    seed_everything(cfg.seed, deterministic=cfg_deterministic(cfg))
    device = resolve_device(cfg.device)
    print(f"Device: {device}")

    # ── Norm stats ────────────────────────────────────────────────────────
    config_path = os.path.join(cfg.dataset.data_dir, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"config.json не найден в {cfg.dataset.data_dir}. "
            "Сначала запустите deeptte_databuilder.py для этого города."
        )
    import json
    with open(config_path, "r") as f:
        NORM_STATS.update(json.load(f))

    # ── Data ──────────────────────────────────────────────────────────────
    train_path = os.path.join(cfg.dataset.data_dir, "train_00")
    val_path = os.path.join(cfg.dataset.data_dir, "val")

    train_ds = DeepTTEDataset(train_path)
    val_ds = DeepTTEDataset(val_path)

    train_loader = DataLoader(train_ds, batch_size=cfg.trainer.batch_size,
                               shuffle=True, collate_fn=collate_fn, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.trainer.batch_size,
                             shuffle=False, collate_fn=collate_fn)
    train_loader = limit_loader(train_loader, cfg.trainer.get("max_train_batches"))
    val_loader = limit_loader(val_loader, cfg.trainer.get("max_val_batches"))

    print(f"Train: {len(train_ds)} trips | Val: {len(val_ds)} trips")

    # ── Model ─────────────────────────────────────────────────────────────
    # Оригинальная модель UrbComp/DeepTTE лежит вне этого проекта: кладём её
    # каталог в sys.path, иначе не найдётся ни DeepTTE.py, ни пакет base,
    # который он импортирует.
    # abspath обязателен: _deeptte_import_cwd меняет cwd, и относительный
    # путь в sys.path после этого перестал бы разрешаться.
    repo_dir = cfg.model.get("repo_dir")
    if repo_dir:
        repo_dir = os.path.abspath(repo_dir)
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)

    with _deeptte_import_cwd(cfg.dataset.data_dir):
        try:
            from DeepTTE import Net
        except ImportError as e:
            raise ImportError(
                f"Не найден DeepTTE.py (класс Net) в model.repo_dir={repo_dir!r}. "
                "Укажите каталог с DeepTTE.py и пакетом base: "
                "model.repo_dir=/путь/к/DeepTTE"
            ) from e

    model = Net(
        kernel_size=cfg.model.kernel_size,
        num_filter=cfg.model.num_filter,
        pooling_method=cfg.model.pooling_method,
        num_final_fcs=cfg.model.num_final_fcs,
        final_fc_size=cfg.model.final_fc_size,
        alpha=cfg.model.alpha,
    ).to(device)
    model.kernel_size = cfg.model.kernel_size

    if cfg.trainer.resume:
        model.load_state_dict(torch.load(cfg.trainer.resume, map_location=device))
        print(f"Resumed from {cfg.trainer.resume}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.trainer.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    # ── Loop ──────────────────────────────────────────────────────────────
    log_file = open_log(cfg.trainer.save_dir)
    best_val_mae = float("inf")
    stopper = EarlyStopper(cfg)
    best_preds = best_targets = best_errors = None

    for epoch in range(1, cfg.trainer.epochs + 1):
        train_mse, train_mae, train_mape = train_one_epoch(
            model, train_loader, optimizer, cfg.model.alpha, device
        )
        val_mse, val_mae, val_mape, preds, tgts, errors = evaluate(model, val_loader, device)
        scheduler.step(val_mae)
        lr_now = optimizer.param_groups[0]["lr"]

        # метрики уже в секундах (train_one_epoch/evaluate переводят минуты→сек),
        # домножать здесь ничего не нужно
        line = log_epoch(log_file, epoch,
                          train_mse, math.sqrt(train_mse), train_mae, train_mape,
                          val_mse, math.sqrt(val_mse), val_mae, val_mape,
                          lr_now)
        print(line)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_preds, best_targets, best_errors = preds, tgts, errors
            if cfg.trainer.save_checkpoints:
                torch.save(model.state_dict(),
                           os.path.join(cfg.trainer.save_dir, "best_model.pth"))
            msg = (f"         ✓ best epoch  "
                   f"(MSE={val_mse:.2f}  MAE={val_mae:.2f}s  MAPE={val_mape:.2f}%)\n")
            print(msg)
            log_file.write(msg)

        if cfg.trainer.save_checkpoints:
            torch.save(model.state_dict(), os.path.join(cfg.trainer.save_dir, f"epoch_{epoch:03d}.pth"))

        if stopper.step(epoch, val_mae, log_file):
            break

    print(f"\n{'=' * 60}")
    print(f"Обучение завершено. Лучший val MAE: {best_val_mae:.2f} сек")
    if cfg.trainer.save_checkpoints:
        print(f"Лучшие веса: {os.path.join(cfg.trainer.save_dir, 'best_model.pth')}")

    if best_preds is not None and not bool(cfg.get("smoke_test", False)):
        plot_predictions(best_preds, best_targets, best_errors,
                          os.path.join(cfg.trainer.save_dir, "predictions_plot.png"),
                          "DeepTTE — Predictions vs Targets (best val epoch)")

    print(f"{'=' * 60}")
    log_file.close()

    write_best_metric(cfg, best_val_mae)
    return best_val_mae
