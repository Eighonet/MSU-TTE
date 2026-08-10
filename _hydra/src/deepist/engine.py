"""Hydra training engine for the local DeepIST raster baseline."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from src.common import EarlyStopper, cfg_deterministic, cuda_autocast, limit_loader, make_grad_scaler, resolve_device, seed_everything, write_best_metric
from src.deepist.data import DeepISTHDF5Trips, DeepISTPNGTrips
from src.deepist.model import DeepISTBaseline


def mape(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((prediction - target).abs() / target.abs().clamp_min(1.0)).mean()


def train_one_epoch(model, loader, optimizer, device, amp_enabled=False, scaler=None) -> float:
    model.train()
    total_loss = 0.0
    for images, lengths, sub_targets, trip_targets in loader:
        images = images.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)
        sub_targets = sub_targets.to(device, non_blocking=True)
        trip_targets = trip_targets.to(device, non_blocking=True)

        with cuda_autocast(amp_enabled):
            trip_pred, sub_pred, mask = model(images, lengths)
            loss = mape(trip_pred, trip_targets) + mape(sub_pred, sub_targets[mask])

        optimizer.zero_grad(set_to_none=True)
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += loss.item()

    return total_loss / max(1, len(loader))


@torch.inference_mode()
def evaluate(model, loader, device, amp_enabled=False):
    model.eval()
    predictions, targets = [], []
    for images, lengths, _, total in loader:
        with cuda_autocast(amp_enabled):
            prediction, _, _ = model(images.to(device, non_blocking=True), lengths.to(device, non_blocking=True))
        predictions.append(prediction.cpu())
        targets.append(total)

    prediction = torch.cat(predictions)
    target = torch.cat(targets)
    error = prediction - target
    return {
        "mae": error.abs().mean().item(),
        "rmse": error.square().mean().sqrt().item(),
        "mape": (100.0 * mape(prediction, target)).item(),
    }


def run(cfg: DictConfig) -> float:
    seed_everything(int(cfg.seed), deterministic=cfg_deterministic(cfg))
    device = torch.device(resolve_device(cfg.device))

    root = Path(cfg.dataset.data_dir)
    storage = str(cfg.dataset.get("storage", "auto")).strip().lower()
    hdf5_ready = (root / "train.h5").exists() and (root / "val.h5").exists()
    png_ready = (root / "train.txt").exists() and (root / "val.txt").exists() and (root / "images").is_dir()
    if storage == "auto":
        if hdf5_ready:
            storage = "hdf5"
        elif png_ready:
            storage = "png"
        else:
            raise FileNotFoundError(
                f"DeepIST dataset is incomplete at {root}: expected train.h5+val.h5 "
                "or legacy train.txt+val.txt+images/"
            )
    elif storage == "hdf5" and not hdf5_ready:
        raise FileNotFoundError(f"DeepIST HDF5 dataset is incomplete at {root}: need train.h5 and val.h5")
    elif storage in {"png", "legacy"} and not png_ready:
        raise FileNotFoundError(f"Legacy DeepIST dataset is incomplete at {root}: need train.txt, val.txt, images/")
    elif storage not in {"hdf5", "png", "legacy"}:
        raise ValueError(f"Unsupported dataset.storage={storage!r}; use auto, hdf5, or png")

    metadata = {}
    if (root / "metadata.json").exists():
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))

    if cfg.dataset.max_len is not None:
        max_len = int(cfg.dataset.max_len)
    elif metadata.get("stats", {}).get("max_len") is not None:
        max_len = int(metadata["stats"]["max_len"])
    elif storage == "hdf5":
        import h5py
        with h5py.File(root / "train.h5", "r") as h5:
            max_len = int(h5.attrs["max_len"])
    else:
        raise ValueError("dataset.max_len is null but metadata.json does not contain stats.max_len")

    disable_speed = bool(cfg.dataset.disable_speed_channel)
    if storage == "hdf5":
        train_set = DeepISTHDF5Trips(
            root / "train.h5", max_len=max_len, disable_speed=disable_speed,
            hdf5_cache_mb=int(cfg.dataset.get("hdf5_cache_mb", 32)),
        )
        val_set = DeepISTHDF5Trips(
            root / "val.h5", max_len=max_len, disable_speed=disable_speed,
            hdf5_cache_mb=int(cfg.dataset.get("hdf5_cache_mb", 32)),
        )
    else:
        common = dict(
            images_dir=root / "images",
            max_len=max_len,
            disable_speed=disable_speed,
            image_cache_items=int(cfg.dataset.get("image_cache_items", 256)),
        )
        train_set = DeepISTPNGTrips(root / "train.txt", **common)
        val_set = DeepISTPNGTrips(root / "val.txt", **common)

    workers = int(cfg.trainer.workers)
    loader_args = dict(
        batch_size=int(cfg.trainer.batch_size),
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(workers > 0),
    )
    if workers > 0:
        loader_args["prefetch_factor"] = int(cfg.trainer.get("prefetch_factor", 2))
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    train_loader = limit_loader(train_loader, cfg.trainer.get("max_train_batches"))
    val_loader = limit_loader(val_loader, cfg.trainer.get("max_val_batches"))

    print(
        f"device={device} train={len(train_set)} val={len(val_set)} max_len={max_len} "
        f"storage={storage} speed_channel={'off' if cfg.dataset.disable_speed_channel else 'on'}"
    )

    model = DeepISTBaseline(max_len=max_len, embedding_dim=int(cfg.model.embedding_dim)).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg.trainer.lr),
        weight_decay=float(cfg.trainer.weight_decay),
    )
    amp_enabled = bool(cfg.trainer.get("amp", True)) and device.type == "cuda"
    scaler = make_grad_scaler(amp_enabled)

    os.makedirs(cfg.trainer.save_dir, exist_ok=True)
    log_path = os.path.join(cfg.trainer.save_dir, "training_log.txt")
    log_file = open(log_path, "w", encoding="utf-8")
    log_file.write("epoch\ttrain_loss\tval_mae\tval_rmse\tval_mape\tlr\n")

    best_val_mae = float("inf")
    stopper = EarlyStopper(cfg)

    for epoch in range(1, int(cfg.trainer.epochs) + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, amp_enabled, scaler)
        metrics = evaluate(model, val_loader, device, amp_enabled)
        lr_now = optimizer.param_groups[0]["lr"]

        line = (
            f"{epoch}\t{train_loss:.6f}\t{metrics['mae']:.6f}\t"
            f"{metrics['rmse']:.6f}\t{metrics['mape']:.6f}\t{lr_now:.8g}"
        )
        print(
            f"epoch {epoch:03d} | loss={train_loss:.5f} | "
            f"val MAE={metrics['mae']:.2f}s RMSE={metrics['rmse']:.2f}s "
            f"MAPE={metrics['mape']:.2f}%"
        )
        log_file.write(line + "\n")
        log_file.flush()

        if metrics["mae"] < best_val_mae:
            best_val_mae = metrics["mae"]
            if bool(cfg.trainer.save_checkpoints):
                torch.save(
                    {
                        "model": model.state_dict(),
                        "max_len": max_len,
                        "metrics": metrics,
                        "embedding_dim": int(cfg.model.embedding_dim),
                        "speed_channel_disabled": bool(cfg.dataset.disable_speed_channel),
                    },
                    os.path.join(cfg.trainer.save_dir, cfg.trainer.checkpoint_name),
                )

        if stopper.step(epoch, metrics["mae"], log_file):
            break

    log_file.close()
    print(f"Best DeepIST val MAE: {best_val_mae:.2f}s")
    if cfg.trainer.get("max_train_batches") is not None or cfg.trainer.get("max_val_batches") is not None:
        print("SMOKE TEST PASSED: deepist", flush=True)
    write_best_metric(cfg, best_val_mae)
    return float(best_val_mae)
