"""
src/murat/engine.py
====================
train_one_epoch/evaluate перенесены из murat_train.ipynb без изменений
логики. run(cfg) заменяет Config-ячейку ноутбука на Hydra DictConfig.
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
from src.murat.data import TripDataset, collate_fn, load_murat_inputs
from src.murat.model import MURAT


def train_one_epoch(model, loader, optimizer, link_embeddings, spatial_adj, spatial_indices,
                     temporal_adj, temporal_indices, lambda_s, lambda_t, device):
    model.train()
    total_mse = total_mae = total_mape = 0.0

    for positions, targets in loader:
        targets = targets.to(device)
        batch_link = link_embeddings[positions].to(device)
        b_s_idx = [spatial_indices[i] for i in positions]
        b_t_idx = [temporal_indices[i] for i in positions]

        preds, summ_s, summ_t = model(batch_link, spatial_adj.to(device), b_s_idx,
                                       temporal_adj.to(device), b_t_idx)
        mse_loss = F.mse_loss(preds, targets)
        loss_total = mse_loss + lambda_s * summ_s + lambda_t * summ_t

        optimizer.zero_grad()
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        B = len(positions)
        total_mse += mse_loss.item() * B
        total_mae += F.l1_loss(preds, targets).item() * B
        total_mape += mape_loss(preds, targets).item() * B

    n = len(loader.dataset)
    return total_mse / n, total_mae / n, (total_mape / n) * 100


@torch.no_grad()
def evaluate(model, loader, link_embeddings, spatial_adj, spatial_indices,
             temporal_adj, temporal_indices, device):
    model.eval()
    total_mse = total_mae = total_mape = 0.0
    all_preds, all_targets = [], []

    for positions, targets in loader:
        targets = targets.to(device)
        batch_link = link_embeddings[positions].to(device)
        b_s_idx = [spatial_indices[i] for i in positions]
        b_t_idx = [temporal_indices[i] for i in positions]

        preds, _, _ = model(batch_link, spatial_adj.to(device), b_s_idx,
                             temporal_adj.to(device), b_t_idx)

        B = len(positions)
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
    data = load_murat_inputs(cfg.dataset.data_dir)
    link_embeddings = data["link_embeddings"]
    spatial_adj = data["spatial_adj_matrix"]
    temporal_adj = data["temporal_adj_matrix"]
    spatial_indices = data["spatial_indices"]
    temporal_indices = data["temporal_indices"]
    targets = data["targets"]
    N = len(targets)
    link_emb_dim = link_embeddings.shape[1]

    # ── Train / val split ─────────────────────────────────────────────────
    rng = np.random.default_rng(cfg.seed)
    shuffled = rng.permutation(N).tolist()
    n_val = max(1, int(N * cfg.dataset.val_split))
    n_train = N - n_val

    train_ds = TripDataset(shuffled[:n_train], targets)
    val_ds = TripDataset(shuffled[n_train:], targets)

    train_loader = DataLoader(train_ds, batch_size=cfg.trainer.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg.trainer.batch_size, shuffle=False, collate_fn=collate_fn)
    train_loader = limit_loader(train_loader, cfg.trainer.get("max_train_batches"))
    val_loader = limit_loader(val_loader, cfg.trainer.get("max_val_batches"))

    print(f"Train: {n_train} trips | Val: {n_val} trips")

    # ── Model ─────────────────────────────────────────────────────────────
    model = MURAT(
        link_emb_dim=link_emb_dim,
        spatial_grid=cfg.model.spatial_grid,
        temporal_width=cfg.model.temporal_width,
        temporal_vertexes=cfg.model.temporal_vertexes,
        embedding_size=cfg.model.embedding_size,
        hidden_dim=cfg.model.hidden_dim,
        num_res_blocks=cfg.model.num_res_blocks,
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
            model, train_loader, optimizer,
            link_embeddings, spatial_adj, spatial_indices,
            temporal_adj, temporal_indices,
            cfg.model.lambda_s, cfg.model.lambda_t, device,
        )
        val_mse, val_mae, val_mape, preds, tgts, errors = evaluate(
            model, val_loader,
            link_embeddings, spatial_adj, spatial_indices,
            temporal_adj, temporal_indices,
            device,
        )
        scheduler.step(val_mape)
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

            msg = (f"(MSE={val_mse:.2f}  RMSE={val_rmse:.2f}  MAE={val_mae:.2f}s  MAPE={val_mape:.2f}%)\n")
            print(msg)
            log_file.write(msg)

        if stopper.step(epoch, val_mae, log_file):
            break

    log_file.close()

    print(f"\n{'=' * 60}")
    print(f"Обучение завершено ({cfg.trainer.epochs} эпох)")
    print(f"  Лучший val MAE  : {best_val_mae:.2f}s")

    if best_preds is not None and not bool(cfg.get("smoke_test", False)):
        plot_predictions(best_preds, best_targets, best_errors,
                          os.path.join(cfg.trainer.save_dir, "predictions_plot.png"),
                          "MURAT — Predictions vs Targets (best val epoch)")

    print(f"{'=' * 60}")

    write_best_metric(cfg, best_val_mae)

    return best_val_mae
