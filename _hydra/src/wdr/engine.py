"""
src/wdr/engine.py
==================
train_one_epoch/evaluate перенесены из wdr_train.ipynb без изменений
логики. run(cfg) — замена argparse-блока main() на Hydra DictConfig.
"""

import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from src.common import (cfg_deterministic, limit_loader, EarlyStopper, log_epoch, mape_loss, open_log, plot_predictions,
                        resolve_device, seed_everything, write_best_metric)
from src.wdr.data import TripDataset, collate_fn, load_wdr_inputs
from src.wdr.model import WDR


def seed_worker_and_generator(seed: int):
    """torch DataLoader worker seeding — перенесено из seed_everything() исходника."""
    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2 ** 32
        np.random.seed(worker_seed)

    g = torch.Generator()
    g.manual_seed(seed)
    return seed_worker, g


def train_one_epoch(model, loader, optimizer, graph_features, deep_input, wide_input, device):
    model.train()
    total_mse = total_mae = total_mape = 0.0

    for indices, targets in loader:
        targets = targets.to(device)
        preds = model(graph_features, deep_input, wide_input, indices)
        preds = preds.squeeze(1)
        loss = F.l1_loss(preds, targets)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        B = len(indices)
        total_mse += F.mse_loss(preds, targets).item() * B
        total_mae += F.l1_loss(preds, targets).item() * B
        total_mape += mape_loss(preds, targets).item() * B

    n = len(loader.dataset)
    return total_mse / n, total_mae / n, (total_mape / n) * 100


@torch.no_grad()
def evaluate(model, loader, graph_features, deep_input, wide_input, device):
    model.eval()
    total_mse = total_mae = total_mape = 0.0
    all_preds, all_targets = [], []

    for indices, targets in loader:
        targets = targets.to(device)
        preds = model(graph_features, deep_input, wide_input, indices)
        preds = preds.squeeze(1)

        B = len(indices)
        total_mse += F.mse_loss(preds, targets).item() * B
        total_mae += F.l1_loss(preds, targets).item() * B
        total_mape += mape_loss(preds, targets).item() * B

        all_preds.append(preds.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    n = len(loader.dataset)
    preds_np = np.concatenate(all_preds)
    targets_np = np.concatenate(all_targets)
    errors_np = np.abs(preds_np - targets_np)

    return total_mse / n, total_mae / n, (total_mape / n) * 100, preds_np, targets_np, errors_np


def run(cfg: DictConfig) -> float:
    seed_everything(cfg.seed, deterministic=cfg_deterministic(cfg))
    device = resolve_device(cfg.device)
    print(f"Device: {device}")

    # ── Load data ─────────────────────────────────────────────────────────
    graph_features, deep_input, wide_input, targets = load_wdr_inputs(cfg.dataset.data_dir)
    N = len(targets)

    # ── Train / val split ─────────────────────────────────────────────────
    rng = np.random.default_rng(cfg.seed)
    shuffled = rng.permutation(N).tolist()
    n_val = max(1, int(N * cfg.dataset.val_split))
    n_train = N - n_val

    train_ds = TripDataset(shuffled[:n_train], targets)
    val_ds = TripDataset(shuffled[n_train:], targets)

    seed_worker, g = seed_worker_and_generator(cfg.seed)
    train_loader = DataLoader(
        train_ds, batch_size=cfg.trainer.batch_size, shuffle=True,
        collate_fn=collate_fn, worker_init_fn=seed_worker, generator=g,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.trainer.batch_size, shuffle=False, collate_fn=collate_fn)
    train_loader = limit_loader(train_loader, cfg.trainer.get("max_train_batches"))
    val_loader = limit_loader(val_loader, cfg.trainer.get("max_val_batches"))

    print(f"Train: {n_train} trips | Val: {n_val} trips")

    # ── Model ─────────────────────────────────────────────────────────────
    model = WDR(
        recurrent_input_size=graph_features[0].shape[1],
        wide_input_size=wide_input.shape[1],
        deep_input_size=deep_input.shape[1],
        lstm_hidden_size=cfg.model.lstm_hidden_size,
        lstm_num_layers=cfg.model.lstm_num_layers,
        bidirectional=cfg.model.bidirectional,
        device=device,
    ).to(device)

    if cfg.trainer.resume:
        model.load_state_dict(torch.load(cfg.trainer.resume, map_location=device))
        print(f"Resumed from {cfg.trainer.resume}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.trainer.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    # ── Training loop ─────────────────────────────────────────────────────
    log_file = open_log(cfg.trainer.save_dir)
    best_val_mae = float("inf")
    stopper = EarlyStopper(cfg)
    best_preds = best_targets = best_errors = None

    for epoch in range(1, cfg.trainer.epochs + 1):
        train_mse, train_mae, train_mape = train_one_epoch(
            model, train_loader, optimizer, graph_features, deep_input, wide_input, device,
        )
        val_mse, val_mae, val_mape, preds, tgts, errors = evaluate(
            model, val_loader, graph_features, deep_input, wide_input, device,
        )
        scheduler.step(val_mae)

        lr_now = optimizer.param_groups[0]["lr"]
        train_rmse = math.sqrt(train_mse)
        val_rmse = math.sqrt(val_mse)

        line = log_epoch(log_file, epoch, train_mse, train_rmse, train_mae, train_mape,
                          val_mse, val_rmse, val_mae, val_mape, lr_now)
        print(line)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_preds, best_targets, best_errors = preds, tgts, errors

            if cfg.trainer.save_checkpoints:
                torch.save(model.state_dict(),
                           os.path.join(cfg.trainer.save_dir, "best_model.pth"))
            msg = (f"         ✓ best epoch  "
                   f"(MSE={val_mse:.2f}  RMSE={val_rmse:.2f}  MAE={val_mae:.2f}s  MAPE={val_mape:.2f}%)\n")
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
                          "WDR — Predictions vs Targets (best val epoch)")

    print(f"{'=' * 60}")
    log_file.close()

    write_best_metric(cfg, best_val_mae)
    return best_val_mae
