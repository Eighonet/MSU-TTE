"""Hydra engine for repository-faithful DeepIST with vector-MBTiles-sourced tensors.

Model semantics are kept from the uploaded repository-faithful implementation.
For hyperparameter search, however, test.h5 is intentionally NOT used as a
validation set: if val.h5 is absent, a deterministic validation subset is carved
from train.h5 and test.h5 stays untouched for the final evaluation.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, Iterator

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.optim import Adam

from src.common import cfg_deterministic, cuda_autocast, limit_loader, make_grad_scaler, resolve_device, seed_everything
from src.deepist_vec.data import (
    DeepISTH5Dataset,
    deterministic_train_val_split,
    make_loader,
)
from src.deepist_vec.model import DeepIST, count_parameters, repository_total_loss


def infinite_batches(loader) -> Iterator[dict]:
    while True:
        for batch in loader:
            yield batch


def move_batch(batch: dict, device: torch.device):
    images = batch["images"].to(device=device, non_blocking=True)
    lengths = batch["lengths"].to(device=device, non_blocking=True)
    path_targets = batch["path_targets"].to(device=device, non_blocking=True)
    sub_targets = batch["sub_targets"].to(device=device, non_blocking=True)
    return images, lengths, path_targets, sub_targets


@torch.inference_mode()
def evaluate_full(
    model: DeepIST,
    loader,
    device: torch.device,
    amp_enabled: bool = False,
) -> Dict[str, float]:
    model.eval()
    squared = []
    absolute = []
    percentage = []
    for batch in loader:
        images, lengths, targets, _ = move_batch(batch, device)
        with cuda_autocast(amp_enabled):
            pred = model(images, lengths).path_prediction
        err_np = (pred - targets).detach().float().cpu().numpy()
        tgt_np = targets.detach().float().cpu().numpy()
        abs_np = np.abs(err_np)
        squared.append(np.square(err_np))
        absolute.append(abs_np)
        percentage.append(abs_np / (np.abs(tgt_np) + 1e-10))
    if not absolute:
        raise RuntimeError("Validation loader produced no batches")
    mse = float(np.mean(np.concatenate(squared)))
    mae = float(np.mean(np.concatenate(absolute)))
    mape = float(np.mean(np.concatenate(percentage)))
    return {"mse": mse, "rmse": math.sqrt(mse), "mae": mae, "mape": mape}


def _append_validation_log(path: Path, iteration: int, metrics: Dict[str, float], losses: Dict[str, float]) -> None:
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        fields = ["iteration", "train_loss", "path_loss", "sub_loss", "mse", "rmse", "mae", "mape"]
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({"iteration": iteration, **losses, **metrics})


def _save_checkpoint(path: Path, model: DeepIST, optimizer: Adam, iteration: int, cfg: DictConfig, metrics: Dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "iteration": iteration,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "metrics": metrics,
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
        path,
    )


def _write_best_metric(cfg: DictConfig, best_val_mae: float, best_iteration: int, effective_num_iter: int) -> None:
    out = Path(cfg.trainer.save_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "best_val_mae": float(best_val_mae),
        "best_iteration": int(best_iteration),
        "city": str(cfg.city),
        "name": str(cfg.model.name),
        "lr": float(cfg.trainer.lr),
        "batch_size": int(cfg.trainer.batch_size),
        "requested_num_iter": int(cfg.trainer.num_iter),
        "effective_num_iter": int(effective_num_iter),
        "epochs": int(cfg.trainer.epochs),
        "val_ratio": float(cfg.dataset.val_ratio),
        "split_seed": int(cfg.dataset.split_seed),
        "model": OmegaConf.to_container(cfg.model, resolve=True),
    }
    (out / "best_metric.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run(cfg: DictConfig) -> float:
    seed_everything(int(cfg.seed), deterministic=cfg_deterministic(cfg))
    device = torch.device(resolve_device(str(cfg.device)))

    root = Path(cfg.dataset.data_dir)
    train_path = root / "train.h5"
    test_path = root / "test.h5"
    val_path = root / "val.h5"
    if not train_path.exists():
        raise FileNotFoundError(f"DeepIST-Vec train split not found: {train_path}")
    if not test_path.exists():
        print(f"WARNING: {test_path} is absent. This does not block tuning, but final test evaluation will be unavailable.")

    train_base = DeepISTH5Dataset(train_path)
    if val_path.exists():
        train_data = train_base
        val_data = DeepISTH5Dataset(val_path)
        split_mode = "explicit val.h5"
    else:
        train_data, val_data = deterministic_train_val_split(
            train_base,
            val_ratio=float(cfg.dataset.val_ratio),
            seed=int(cfg.dataset.split_seed),
        )
        split_mode = f"deterministic split of train.h5 (val_ratio={float(cfg.dataset.val_ratio):.3f})"

    max_len = train_base.max_len
    image_size = train_base.image_size
    channels = train_base.channels
    for ds in (val_data,):
        if (ds.max_len, ds.image_size, ds.channels) != (max_len, image_size, channels):
            raise ValueError("DeepIST-Vec train/validation metadata mismatch")
    if channels != 3:
        raise ValueError(f"DeepIST expects 3 generalized-image channels, got {channels}")

    batch_size = int(cfg.trainer.batch_size)
    workers = int(cfg.trainer.workers)
    if len(train_data) < batch_size:
        raise ValueError(f"Training split ({len(train_data)}) is smaller than batch_size={batch_size}")

    train_loader = make_loader(
        train_data,
        max_len=max_len,
        batch_size=batch_size,
        shuffle=True,
        workers=workers,
        drop_last=True,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = make_loader(
        val_data,
        max_len=max_len,
        batch_size=batch_size,
        shuffle=False,
        workers=workers,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )
    train_loader = limit_loader(train_loader, cfg.trainer.get("max_train_batches"))
    val_loader = limit_loader(val_loader, cfg.trainer.get("max_val_batches"))
    train_batches = infinite_batches(train_loader)

    convs = tuple(int(x) for x in cfg.model.cnn2d_convs)
    model = DeepIST(
        max_len=max_len,
        image_size=image_size,
        channels=channels,
        cnn2d_dim=int(cfg.model.cnn2d_dim),
        cnn1d_dim=int(cfg.model.cnn1d_dim),
        cnn2d_convs=convs,
        filter_size=int(cfg.model.filter_size),
    ).to(device)
    optimizer = Adam(model.parameters(), lr=float(cfg.trainer.lr), weight_decay=float(cfg.trainer.weight_decay))
    amp_enabled = bool(cfg.trainer.get("amp", True)) and device.type == "cuda"
    scaler = make_grad_scaler(amp_enabled)

    save_dir = Path(cfg.trainer.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    run_info = {
        "dataset_dir": str(root),
        "split_mode": split_mode,
        "train_size": len(train_data),
        "val_size": len(val_data),
        "test_file_present": test_path.exists(),
        "max_len": max_len,
        "image_size": image_size,
        "channels": channels,
        "parameters": count_parameters(model),
        "architecture": "repository-faithful csiesheep/deepist; vector MBTiles only changes map source during preprocessing",
        "input_normalization": "none; uint8 0..255 converted to float32 in PathCNN",
        "loss": "path MAPE + subpath MAPE (public-repository behavior)",
        "device": str(device),
        "amp": amp_enabled,
        "max_train_batches": cfg.trainer.get("max_train_batches"),
        "max_val_batches": cfg.trainer.get("max_val_batches"),
    }
    (save_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    print(json.dumps(run_info, indent=2))

    requested_num_iter = int(cfg.trainer.num_iter)
    epochs = int(cfg.trainer.epochs)
    # DeepIST upstream is iteration-based, but Hydra exposes a common epochs knob.
    # Cap iterations by epochs * effective loader length so trainer.epochs=1 means
    # one epoch here too.  In smoke mode the limited loader makes this e.g. 10 iters.
    epoch_cap = max(1, epochs) * max(1, len(train_loader))
    num_iter = min(requested_num_iter, epoch_cap)
    print(
        f"DeepIST-Vec iterations: requested={requested_num_iter:,}, "
        f"epoch_cap={epoch_cap:,}, effective={num_iter:,}"
    )
    print_step = int(cfg.trainer.print_step)
    validation_step = int(cfg.trainer.validation_step)
    patience = int(cfg.trainer.early_stopping_patience or 0)
    min_delta = float(cfg.trainer.early_stopping_min_delta or 0.0)

    best_val_mae = float("inf")
    best_iteration = 0
    best_for_stopper = float("inf")
    validations_without_improvement = 0

    loss_sums = torch.zeros(3, device=device, dtype=torch.float32)
    loss_count = 0

    for iteration in range(1, num_iter + 1):
        model.train()
        batch = next(train_batches)
        images, lengths, path_targets, sub_targets = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with cuda_autocast(amp_enabled):
            output = model(images, lengths)
            total_loss, path_loss, sub_loss = repository_total_loss(output, path_targets, sub_targets)
        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            loss_sums += torch.stack([total_loss.detach(), path_loss.detach(), sub_loss.detach()]).float()
            loss_count += 1

        if print_step > 0 and iteration % print_step == 0:
            mean_loss, mean_path, mean_sub = (loss_sums / max(1, loss_count)).cpu().tolist()
            print(
                f"iter {iteration:,}/{num_iter:,} | loss={mean_loss:.6f} "
                f"path={mean_path:.6f} sub={mean_sub:.6f}"
            )
            loss_sums.zero_(); loss_count = 0

        if validation_step > 0 and iteration % validation_step == 0:
            metrics = evaluate_full(model, val_loader, device, amp_enabled=amp_enabled)
            current_losses = torch.stack([total_loss.detach(), path_loss.detach(), sub_loss.detach()]).float().cpu().tolist()
            losses = {
                "train_loss": current_losses[0],
                "path_loss": current_losses[1],
                "sub_loss": current_losses[2],
            }
            print(
                f"val iter={iteration:,} | MAE={metrics['mae']:.2f}s "
                f"RMSE={metrics['rmse']:.2f}s MAPE={metrics['mape']*100:.2f}%"
            )
            _append_validation_log(save_dir / "validation.csv", iteration, metrics, losses)

            if metrics["mae"] < best_val_mae:
                best_val_mae = metrics["mae"]
                best_iteration = iteration
                if bool(cfg.trainer.save_checkpoints):
                    _save_checkpoint(save_dir / cfg.trainer.checkpoint_name, model, optimizer, iteration, cfg, metrics)

            if metrics["mae"] < best_for_stopper - min_delta:
                best_for_stopper = metrics["mae"]
                validations_without_improvement = 0
            else:
                validations_without_improvement += 1
                if patience > 0 and validations_without_improvement >= patience:
                    print(
                        f"Early stopping at iter={iteration:,}: val MAE did not improve by >{min_delta:g} "
                        f"for {patience} validation checks."
                    )
                    break

    # If num_iter < validation_step, still produce a valid objective.
    if not math.isfinite(best_val_mae):
        metrics = evaluate_full(model, val_loader, device, amp_enabled=amp_enabled)
        best_val_mae = metrics["mae"]
        best_iteration = num_iter
        _append_validation_log(
            save_dir / "validation.csv",
            best_iteration,
            metrics,
            {"train_loss": float("nan"), "path_loss": float("nan"), "sub_loss": float("nan")},
        )
        if bool(cfg.trainer.save_checkpoints):
            _save_checkpoint(save_dir / cfg.trainer.checkpoint_name, model, optimizer, best_iteration, cfg, metrics)

    _write_best_metric(cfg, best_val_mae, best_iteration, num_iter)
    print(f"Best DeepIST-Vec val MAE: {best_val_mae:.2f}s at iteration {best_iteration:,}")
    if cfg.trainer.get("max_train_batches") is not None or cfg.trainer.get("max_val_batches") is not None:
        print("SMOKE TEST PASSED: deepist_vec", flush=True)
    return float(best_val_mae)
