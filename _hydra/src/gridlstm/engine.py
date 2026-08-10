"""
src/gridlstm/engine.py
=======================
run_epoch/compute_metrics перенесены из GridLSTM.ipynb без изменений
логики. run(cfg) заменяет константы верхнего уровня ноутбука на cfg.*.
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from src.common import (cfg_deterministic, limit_loader, EarlyStopper, log_epoch, open_log, plot_predictions,
                        resolve_device, seed_everything, write_best_metric)
from src.gridlstm.data import TTEDataset, collate_fn, compute_normalization, load_data, train_test_split_data
from src.gridlstm.model import GridLSTMTTE


def compute_metrics(preds_s: np.ndarray, targets_s: np.ndarray):
    """preds и targets в секундах (денормализованные)."""
    errors = np.abs(preds_s - targets_s)
    mae = errors.mean()
    rmse = np.sqrt(((preds_s - targets_s) ** 2).mean())
    mape = (errors / (np.abs(targets_s) + 1e-8)).mean() * 100.0
    mse = ((preds_s - targets_s) ** 2).mean()
    return mse, rmse, mae, mape, errors


def run_epoch(model, loader, optimizer, tgt_mean, tgt_std, device, training: bool):
    model.train(training)
    criterion = nn.MSELoss()

    all_preds, all_tgts = [], []

    with torch.set_grad_enabled(training):
        for feats, tgts_norm, mask, _ in loader:
            feats = feats.to(device)
            tgts_norm = tgts_norm.to(device)
            mask = mask.to(device)

            preds_norm = model(feats, mask)
            loss = criterion(preds_norm, tgts_norm)

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            preds_s = preds_norm.detach().cpu().numpy() * tgt_std + tgt_mean
            tgts_s = tgts_norm.detach().cpu().numpy() * tgt_std + tgt_mean

            all_preds.append(preds_s)
            all_tgts.append(tgts_s)

    preds_np = np.concatenate(all_preds)
    tgts_np = np.concatenate(all_tgts)
    mse, rmse, mae, mape, errors = compute_metrics(preds_np, tgts_np)

    return mse, rmse, mae, mape, preds_np, tgts_np, errors


def run(cfg: DictConfig) -> float:
    seed_everything(cfg.seed, deterministic=cfg_deterministic(cfg))
    device = resolve_device(cfg.device)
    print(f"Device: {device}")

    # ── Данные ────────────────────────────────────────────────────────────
    features, targets = load_data(cfg.dataset.data_path)

    tr_feat, tr_tgt, te_feat, te_tgt = train_test_split_data(
        features, targets, train_ratio=cfg.dataset.train_ratio, seed=cfg.seed
    )
    print(f"  Train: {len(tr_tgt)}  |  Test: {len(te_tgt)}")

    feat_mean, feat_std, tgt_mean, tgt_std = compute_normalization(tr_feat, tr_tgt)
    print(f"  Target mean={tgt_mean:.1f}s  std={tgt_std:.1f}s")

    train_ds = TTEDataset(tr_feat, tr_tgt, feat_mean, feat_std, tgt_mean, tgt_std,
                           max_seq_len=cfg.dataset.max_seq_len)
    test_ds = TTEDataset(te_feat, te_tgt, feat_mean, feat_std, tgt_mean, tgt_std,
                          max_seq_len=cfg.dataset.max_seq_len)

    g = torch.Generator()
    g.manual_seed(cfg.seed)
    train_loader = DataLoader(train_ds, batch_size=cfg.trainer.batch_size, shuffle=True,
                               collate_fn=collate_fn, num_workers=0, generator=g)
    test_loader = DataLoader(test_ds, batch_size=cfg.trainer.batch_size, shuffle=False,
                              collate_fn=collate_fn, num_workers=0)
    train_loader = limit_loader(train_loader, cfg.trainer.get("max_train_batches"))
    test_loader = limit_loader(test_loader, cfg.trainer.get("max_val_batches"))

    # ── Модель ────────────────────────────────────────────────────────────
    model = GridLSTMTTE(
        input_dim=cfg.model.input_dim,
        hidden_dim=cfg.model.hidden_dim,
        num_layers=cfg.model.num_layers,
        dropout=cfg.model.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nGrid LSTM: {n_params:,} параметров")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.trainer.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    # ── Обучение ──────────────────────────────────────────────────────────
    log_file = open_log(cfg.trainer.save_dir)
    best_val_mae = float("inf")
    stopper = EarlyStopper(cfg)
    best_preds = best_targets = best_errors = None

    for epoch in range(1, cfg.trainer.epochs + 1):
        t0 = time.time()

        train_mse, train_rmse, train_mae, train_mape, _, _, _ = run_epoch(
            model, train_loader, optimizer, tgt_mean, tgt_std, device, training=True
        )
        val_mse, val_rmse, val_mae, val_mape, preds, tgts, errors = run_epoch(
            model, test_loader, optimizer, tgt_mean, tgt_std, device, training=False
        )
        scheduler.step(val_mape)

        lr_now = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        print(f"Epoch {epoch:>3}/{cfg.trainer.epochs}  "
              f"Tr MAE={train_mae:.1f}s  MAPE={train_mape:.2f}%  "
              f"| Te MAE={val_mae:.1f}s  MAPE={val_mape:.2f}%  RMSE={val_rmse:.1f}s  "
              f"[{elapsed:.1f}s]")

        log_epoch(log_file, epoch, train_mse, train_rmse, train_mae, train_mape,
                  val_mse, val_rmse, val_mae, val_mape, lr_now)

        if cfg.trainer.save_checkpoints:
            torch.save(model.state_dict(), os.path.join(cfg.trainer.save_dir, f"epoch_{epoch:03d}.pth"))

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_preds, best_targets, best_errors = preds, tgts, errors
            if cfg.trainer.save_checkpoints:
                torch.save(model.state_dict(),
                           os.path.join(cfg.trainer.save_dir, "best_model.pth"))
            msg = (f"         ✓ best epoch  "
                   f"(MSE={val_mse:.2f}  RMSE={val_rmse:.2f}  MAE={val_mae:.2f}s  MAPE={val_mape:.2f}%)\n")
            print(msg, end="")
            log_file.write(msg)

        if stopper.step(epoch, val_mae, log_file):
            break

    log_file.close()

    if best_preds is not None and not bool(cfg.get("smoke_test", False)):
        plot_predictions(best_preds, best_targets, best_errors,
                          os.path.join(cfg.trainer.save_dir, "predictions_plot.png"),
                          "Grid LSTM — Predictions vs Targets (best val epoch)")

    print(f"\n{'─' * 55}")
    print(f"Лучший результат (test MAE): {best_val_mae:.2f}s")
    print(f"{'─' * 55}")

    write_best_metric(cfg, best_val_mae)
    return best_val_mae
