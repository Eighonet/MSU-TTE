"""
src/common.py
==============
Общие утилиты, вынесенные из 4 ноутбуков (были продублированы почти
дословно в каждом): seeding, выбор device, MAPE, график предсказаний,
шапка лог-файла.
"""

import json
import os
import random

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device_cfg: str) -> str:
    if device_cfg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_cfg


def mape_loss(preds: torch.Tensor, targets: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    return (torch.abs(preds - targets) / torch.clamp(torch.abs(targets), min=eps)).mean()


def open_log(save_dir: str) -> "TextIOWrapper":
    """Создаёт save_dir, открывает training_log.txt и пишет заголовок таблицы."""
    os.makedirs(save_dir, exist_ok=True)
    log_file = open(os.path.join(save_dir, "training_log.txt"), "w", encoding="utf-8")
    header = (
        f"{'Epoch':>6}  {'Tr MSE':>10}  {'Tr RMSE':>9}  {'Tr MAE':>9}  {'Tr MAPE%':>9}"
        f"  {'Val MSE':>10}  {'Val RMSE':>9}  {'Val MAE':>9}  {'Val MAPE%':>9}  {'LR':>8}"
    )
    log_file.write(header + "\n")
    log_file.write("-" * len(header) + "\n")
    return log_file


def log_epoch(log_file, epoch, train_mse, train_rmse, train_mae, train_mape,
              val_mse, val_rmse, val_mae, val_mape, lr_now) -> str:
    """Форматирует и пишет одну строку лога, возвращает её же для print()."""
    line = (
        f"{epoch:>6}  {train_mse:>10.2f}  {train_rmse:>9.2f}  {train_mae:>9.2f}  {train_mape:>8.2f}%"
        f"  {val_mse:>10.2f}  {val_rmse:>9.2f}  {val_mae:>9.2f}  {val_mape:>8.2f}%  {lr_now:>8.2e}"
    )
    log_file.write(line + "\n")
    log_file.flush()
    return line


class EarlyStopper:
    """Останавливает обучение, если val MAE перестал заметно улучшаться.

    Улучшением считается падение val MAE больше чем на min_delta —
    иначе эпоха идёт в счётчик терпения. Читает из trainer:
      early_stopping_patience  — сколько таких эпох подряд терпим (0/null — выкл.)
      early_stopping_min_delta — насколько (в единицах метрики) должно упасть
                                 значение, чтобы считаться улучшением

    Собственный счётчик лучшего значения намеренно отделён от best_val_mae
    в движках: там нужно строгое улучшение (сохранить веса/графики), здесь —
    улучшение с порогом.
    """

    def __init__(self, cfg: DictConfig):
        self.patience = cfg.trainer.get("early_stopping_patience", 0) or 0
        self.min_delta = cfg.trainer.get("early_stopping_min_delta", 0.0) or 0.0
        self.best = float("inf")
        self.best_epoch = 0

    @property
    def enabled(self) -> bool:
        return self.patience > 0

    def step(self, epoch: int, val_mae: float, log_file=None) -> bool:
        """Скармливает метрику эпохи. True — пора останавливаться."""
        if val_mae < self.best - self.min_delta:
            self.best = val_mae
            self.best_epoch = epoch
            return False

        if not self.enabled or epoch - self.best_epoch < self.patience:
            return False

        msg = (f"\nEarly stopping на эпохе {epoch}: val MAE не улучшился "
               f"более чем на {self.min_delta:g} за {self.patience} эпох "
               f"(лучшая — {self.best_epoch}, MAE={self.best:.4f}).\n")
        print(msg)
        if log_file is not None:
            log_file.write(msg)
        return True


def write_best_metric(cfg: DictConfig, best_val_mae: float) -> None:
    """Пишет best_metric.json в папку запуска: метрика + все гиперпараметры.

    Дублирует .hydra/config.yaml намеренно — scripts/find_best_trial.py
    сравнивает триалы свипа по одному компактному json, без парсинга конфигов.
    """
    os.makedirs(cfg.trainer.save_dir, exist_ok=True)
    payload = {"best_val_mae": best_val_mae,
               "city": cfg.city,
               **OmegaConf.to_container(cfg.model, resolve=True),
               "lr": cfg.trainer.lr,
               "batch_size": cfg.trainer.batch_size,
               "epochs": cfg.trainer.epochs}
    with open(os.path.join(cfg.trainer.save_dir, "best_metric.json"), "w") as f:
        json.dump(payload, f, indent=2)


def plot_predictions(preds: np.ndarray, targets: np.ndarray,
                      abs_errors: np.ndarray, save_path: str, title: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib не установлен. pip install matplotlib")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(title, fontsize=13)

    ax = axes[0]
    ax.scatter(targets, preds, alpha=0.3, s=8, color="steelblue")
    lim = max(targets.max(), preds.max()) * 1.05
    ax.plot([0, lim], [0, lim], "r--", linewidth=1.2, label="ideal")
    ax.set_xlabel("Actual time (s)")
    ax.set_ylabel("Predicted time (s)")
    ax.set_title("Predicted vs Actual")
    ax.legend()

    ax = axes[1]
    ax.hist(abs_errors, bins=50, color="steelblue", edgecolor="white", linewidth=0.4)
    ax.axvline(abs_errors.mean(), color="red", linestyle="--",
               label=f"mean={abs_errors.mean():.1f}s")
    ax.axvline(np.median(abs_errors), color="orange", linestyle="--",
               label=f"median={np.median(abs_errors):.1f}s")
    ax.set_xlabel("Absolute error (s)")
    ax.set_ylabel("Count")
    ax.set_title("Absolute Error Distribution")
    ax.legend()

    ax = axes[2]
    sort_idx = np.argsort(targets)
    ax.plot(targets[sort_idx], color="steelblue", linewidth=0.8, label="actual (sorted)")
    ax.plot(preds[sort_idx], color="tomato", linewidth=0.8, alpha=0.7, label="predicted")
    ax.set_xlabel("Sample index (sorted by actual)")
    ax.set_ylabel("Travel time (s)")
    ax.set_title("Sorted Actual vs Predicted")
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  График сохранён → {save_path}")
