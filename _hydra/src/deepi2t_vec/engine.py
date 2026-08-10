from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from src.common import cfg_deterministic, cuda_autocast, limit_loader, make_grad_scaler, resolve_device, seed_everything
from .data import DeepI2TDataset, DeepI2TVectorCollate
from .losses import deepi2t_multitask_mape
from .metrics import regression_metrics
from .model import DeepI2T, load_line_init


def _evaluate(
    model: DeepI2T,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool = False,
) -> Dict[str, float]:
    model.eval()
    losses = []
    y_true = []
    y_pred = []

    with torch.inference_mode():
        for batch in loader:
            target = batch["targets"].to(device, non_blocking=True)
            lengths = batch["lengths"]
            with cuda_autocast(amp_enabled):
                pred = model(batch)
                loss = deepi2t_multitask_mape(pred, target, lengths)
            losses.append(float(loss.detach().cpu()))

            # Gather the final target/prediction for the whole batch at once.
            # The old per-sample .item() loop forced thousands of CUDA syncs.
            last = (lengths.to(device=device, dtype=torch.long) - 1).clamp_min(0)
            rows = torch.arange(pred.shape[0], device=device)
            valid = lengths > 0
            if bool(valid.any()):
                valid_dev = valid.to(device=device)
                y_true.extend(target[rows, last][valid_dev].float().cpu().tolist())
                y_pred.extend(pred[rows, last][valid_dev].float().cpu().tolist())

    if not y_true:
        raise RuntimeError("DeepI2T validation loader produced no complete-trip targets")

    metrics = regression_metrics(y_true, y_pred)
    metrics["loss"] = float(np.mean(losses)) if losses else float("nan")
    return metrics


def _save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, cfg: DictConfig, metrics: Dict[str, float]):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": int(epoch),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "metrics": dict(metrics),
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
        path,
    )


def _write_best_metric(cfg: DictConfig, best_val_mae: float, best_epoch: int) -> None:
    out = Path(cfg.trainer.save_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "best_val_mae": float(best_val_mae),
        "best_epoch": int(best_epoch),
        "city": str(cfg.city),
        "name": str(cfg.model.name),
        "lr": float(cfg.trainer.lr),
        "batch_size": int(cfg.trainer.batch_size),
        "epochs": int(cfg.trainer.epochs),
        "model": OmegaConf.to_container(cfg.model, resolve=True),
        "dataset": {
            "data_dir": str(cfg.dataset.data_dir),
            "vector_mbtiles": str(cfg.dataset.vector_mbtiles),
        },
    }
    (out / "best_metric.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run(cfg: DictConfig) -> float:
    seed_everything(int(cfg.seed), deterministic=cfg_deterministic(cfg))
    device = torch.device(resolve_device(str(cfg.device)))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    data_dir = Path(str(cfg.dataset.data_dir)).expanduser().resolve()
    vector_mbtiles = Path(str(cfg.dataset.vector_mbtiles)).expanduser().resolve()
    manifest_path = data_dir / "manifest.json"

    if not data_dir.is_dir():
        raise FileNotFoundError(f"DeepI2T-Vec prepared dataset not found: {data_dir}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"DeepI2T-Vec manifest.json not found: {manifest_path}")
    if not vector_mbtiles.is_file():
        raise FileNotFoundError(
            f"DeepI2T-Vec vector MBTiles not found: {vector_mbtiles}. "
            "Override dataset.vector_mbtiles=... if it is stored elsewhere."
        )

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    model = DeepI2T(
        num_grids=int(manifest["grid"]["num_grids"]),
        line_init=load_line_init(data_dir),
        lstm_hidden=int(cfg.model.lstm_hidden),
        residual_blocks=int(cfg.model.residual_blocks),
        layout_chunk_size=int(cfg.model.layout_chunk_size),
    ).to(device)

    vector_cfg = OmegaConf.to_container(cfg.dataset.vector_map, resolve=True)
    train_collate = DeepI2TVectorCollate(data_dir, vector_mbtiles, vector_cfg)
    valid_collate = DeepI2TVectorCollate(data_dir, vector_mbtiles, vector_cfg)

    train_ds = DeepI2TDataset(data_dir, "train")
    valid_ds = DeepI2TDataset(data_dir, "valid")

    batch_size = int(cfg.trainer.batch_size)
    workers = int(cfg.trainer.num_workers)
    pin_memory = bool(cfg.trainer.pin_memory) and device.type == "cuda"
    persistent_workers = bool(cfg.trainer.get("persistent_workers", True)) and workers > 0
    prefetch_factor = int(cfg.trainer.get("prefetch_factor", 2))
    loader_worker_kwargs = {}
    if workers > 0:
        loader_worker_kwargs.update(
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        collate_fn=train_collate,
        pin_memory=pin_memory,
        drop_last=False,
        **loader_worker_kwargs,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=valid_collate,
        pin_memory=pin_memory,
        drop_last=False,
        **loader_worker_kwargs,
    )
    train_loader = limit_loader(train_loader, cfg.trainer.get("max_train_batches"))
    valid_loader = limit_loader(valid_loader, cfg.trainer.get("max_val_batches"))

    optimizer = torch.optim.SGD(model.parameters(), lr=float(cfg.trainer.lr))
    amp_enabled = bool(cfg.trainer.get("amp", True)) and device.type == "cuda"
    scaler = make_grad_scaler(amp_enabled)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(cfg.trainer.lr_factor),
        patience=int(cfg.trainer.lr_patience),
    )

    save_dir = Path(str(cfg.trainer.save_dir))
    save_dir.mkdir(parents=True, exist_ok=True)

    run_info = {
        "architecture": "DeepI2T 2019 learned architecture; vector MBTiles only in transient data adapter",
        "data_dir": str(data_dir),
        "vector_mbtiles": str(vector_mbtiles),
        "device": str(device),
        "seed": int(cfg.seed),
        "train_size": len(train_ds),
        "valid_size": len(valid_ds),
        "grid": manifest.get("grid", {}),
        "splits": manifest.get("splits", {}),
        "model": OmegaConf.to_container(cfg.model, resolve=True),
        "optimizer": "SGD",
        "selection_metric": "validation MAE",
        "scheduler_metric": "DeepI2T weighted multitask MAPE loss",
        "amp": bool(cfg.trainer.get("amp", True)) and device.type == "cuda",
        "max_train_batches": cfg.trainer.get("max_train_batches"),
        "max_val_batches": cfg.trainer.get("max_val_batches"),
    }
    (save_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    print(json.dumps(run_info, indent=2, ensure_ascii=False))

    epochs = int(cfg.trainer.epochs)
    best_val_mae = float("inf")
    best_epoch = 0
    stopper_best = float("inf")
    stale = 0
    patience = int(cfg.trainer.early_stopping_patience or 0)
    min_delta = float(cfg.trainer.early_stopping_min_delta or 0.0)
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            target = batch["targets"].to(device, non_blocking=True)
            with cuda_autocast(amp_enabled):
                pred = model(batch)
                loss = deepi2t_multitask_mape(pred, target, batch["lengths"])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.detach().cpu()))

        val = _evaluate(model, valid_loader, device, amp_enabled=amp_enabled)
        scheduler.step(val["loss"])
        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "lr": float(optimizer.param_groups[0]["lr"]),
            **{f"valid_{k}": v for k, v in val.items()},
        }
        history.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        (save_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

        # Hydra/Optuna compares all baselines on validation MAE. Scheduler still
        # follows the original DeepI2T multitask loss.
        if val["mae"] < best_val_mae:
            best_val_mae = float(val["mae"])
            best_epoch = epoch
            (save_dir / "best.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            if bool(cfg.trainer.save_checkpoints):
                _save_checkpoint(
                    save_dir / str(cfg.trainer.checkpoint_name),
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    cfg,
                    val,
                )

        if val["mae"] < stopper_best - min_delta:
            stopper_best = float(val["mae"])
            stale = 0
        else:
            stale += 1
            if patience > 0 and stale >= patience:
                print(
                    f"Early stopping at epoch={epoch}: val MAE did not improve by >{min_delta:g} "
                    f"for {patience} epochs."
                )
                break

    if not math.isfinite(best_val_mae):
        raise RuntimeError("DeepI2T-Vec did not produce a finite validation MAE")

    _write_best_metric(cfg, best_val_mae, best_epoch)
    print(f"Best DeepI2T-Vec val MAE: {best_val_mae:.2f}s at epoch {best_epoch}")
    if cfg.trainer.get("max_train_batches") is not None or cfg.trainer.get("max_val_batches") is not None:
        print("SMOKE TEST PASSED: deepi2t_vec", flush=True)
    return float(best_val_mae)
