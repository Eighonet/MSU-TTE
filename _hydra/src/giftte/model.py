"""
src/giftte/model.py
===================
GIF-TTE (Graph-Image Fusion Travel Time Estimator).

Три ветки:
  * SubGNN            — графовое представление маршрута (подграф дорожной сети),
  * TileEncoder + TempLayerMasked — последовательность тайлов,
  * TripFeatureEncoder — агрегированные признаки поездки.
Выходы конкатенируются и идут в общую регрессионную голову.

При ``use_tiles: false`` остаётся только графовая ветка (см. параметр use_tiles).

Модель предсказывает ``log1p(время в секундах)`` — лосс считается в лог-пространстве,
**но все отчётные метрики считаются в секундах** (см. ``_compute_metrics``). 
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import lightning.pytorch as pl
import torch
import torch.nn as nn

from .utils import TempLayerMasked, TileEncoder, TripFeatureEncoder, lengths_to_mask

# Каналы SubGNN, которые encode_subgraph ждёт для каждого сплита.
_CHANNELS = ("N_I", "N_B", "S_I", "S_B", "P_I", "P_B")


class GIFTTE(pl.LightningModule):
    def __init__(
        self,
        graph_model: nn.Module,
        tile_feature_dim: int = 0,
        trip_feature_dim: int = 0,
        max_seq_len: int = 256,
        emb_dim: int = 512,
        trip_emb_dim: int = 128,
        trip_hidden_dim: int = 128,
        dropout: float = 0.1,
        use_tiles: bool = True,
        freeze_subgnn: bool = False,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        scheduler: Optional[Dict[str, Any]] = None,
        pred_log_clip_min: float = 0.0,
        pred_log_clip_max: float = 10.2,
        max_epochs: int = 150,
        log_step_loss: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["graph_model"])

        if not hasattr(graph_model, "out_dim"):
            raise AttributeError(
                "graph_model должен иметь атрибут out_dim (размер эмбеддинга подграфа). "
                "Похоже, подключён SubGNN другой версии."
            )
        if not hasattr(graph_model, "encode_subgraph"):
            raise AttributeError(
                "graph_model должен иметь метод encode_subgraph(...) — GIF-TTE использует "
                "его вместо SubGNN.forward(), чтобы получить вектор подграфа без "
                "регрессионной головы SubGNN."
            )

        # --- Графовая ветка ---
        # freeze_subgnn=True превращает SubGNN в фиксированный предобученный энкодер:
        # градиенты по нему не считаются, обучаются только тайловая/trip-ветки и голова.
        # Нужно для двух вещей: (1) абляция «нужен ли дообучаемый граф вообще»,
        # (2) устойчивое обучение на маленьких городах, где SubGNN переобучается.
        self.subgnn = graph_model
        self.freeze_subgnn = bool(freeze_subgnn)
        if self.freeze_subgnn:
            for param in self.subgnn.parameters():
                param.requires_grad = False
        self.subgnn_emb_dim = self.subgnn.out_dim

        # --- Тайловая ветка ---
        # use_tiles: false — графовый режим: ни последовательности тайлов, ни
        # агрегированных признаков поездки нет, работает только SubGNN, а цель берётся
        # из метки подграфа. Полезно, когда векторных тайлов для города ещё нет, и как
        # базовая линия «сколько даёт один граф».
        self.use_tiles = bool(use_tiles)
        if self.use_tiles:
            self.tile_encoder = TileEncoder(tile_feature_dim, emb_dim, emb_dim // 2, dropout)
            self.temp_layer = TempLayerMasked(emb_dim=emb_dim, dropout=dropout)
            self.trip_encoder = TripFeatureEncoder(trip_feature_dim, trip_hidden_dim,
                                                   trip_emb_dim, dropout)
        else:
            self.tile_encoder = None
            self.temp_layer = None
            self.trip_encoder = None

        # --- Голова ---
        combined_dim = self.subgnn_emb_dim
        if self.use_tiles:
            combined_dim += emb_dim + trip_emb_dim
        self.head = nn.Sequential(
            nn.Linear(combined_dim, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim // 2),   # скрытый слой — половина ширины эмбеддинга
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim // 2, 1),         # одно значение — log1p(секунды)
        )

        self.loss_fn = nn.MSELoss()

        self._metric_buffers = {split: {"pred_log": [], "true_sec": [], "loss": []}
                                for split in ("train", "val", "test")}
        self.last_test_predictions = None

        # Кривые обучения: по строке на эпоху, train и val в одной строке.
        # CSVLogger пишет train и val в разные строки (они логируются в разных
        # хуках), и для графиков их пришлось бы сводить по номеру эпохи вручную.
        # Здесь же копим готовую историю: {эпоха: {метрика: значение}}.
        self.history: Dict[int, Dict[str, float]] = {}
        self.test_metrics: Dict[str, float] = {}
        self.log_step_loss = bool(log_step_loss)

    # ------------------------------------------------------------------
    def train(self, mode: bool = True):
        """Замороженный SubGNN держим в eval даже во время обучения.

        Без этого ``freeze_subgnn=True`` отключал только градиенты, а dropout
        внутри SubGNN продолжал работать — «замороженный» энкодер всё равно выдавал
        разный ответ на один и тот же подграф.
        """
        super().train(mode)
        if getattr(self, "freeze_subgnn", False) and hasattr(self, "subgnn"):
            self.subgnn.eval()
        return self

    def _get_subgnn_embeddings(self, dataset_type: str):
        """Эмбеддинги каналов SubGNN для сплита, перенесённые на устройство модели.

        val/test-таблицы SubGNN создаёт как обычные тензоры (не Parameter и не buffer),
        поэтому Lightning их на GPU не переносит — без явного .to(self.device)
        валидация на CUDA падала с 'Expected all tensors to be on the same device'.
        """
        embeds = []
        for channel in _CHANNELS:
            name = f"{dataset_type}_{channel}_cc_embed"
            if not hasattr(self.subgnn, name):
                raise AttributeError(
                    f"У SubGNN нет '{name}'. Для сплита '{dataset_type}' эмбеддинги не "
                    f"инициализированы: prepare_data() готовит только train/val, "
                    f"для теста нужен вызов prepare_test_data()."
                )
            tensor = getattr(self.subgnn, name)
            embeds.append(tensor.to(self.device) if tensor is not None else None)
        return tuple(embeds)

    def forward(self, batch: Dict, dataset_type: str = "train"):
        graph_batch = batch["graph"]

        N_I, N_B, S_I, S_B, P_I, P_B = self._get_subgnn_embeddings(dataset_type)
        graph_emb = self.subgnn.encode_subgraph(
            dataset_type=dataset_type,
            N_I_cc_embed=N_I, N_B_cc_embed=N_B,
            S_I_cc_embed=S_I, S_B_cc_embed=S_B,
            P_I_cc_embed=P_I, P_B_cc_embed=P_B,
            subgraph_ids=graph_batch["subgraph_ids"],
            cc_ids=graph_batch["cc_ids"],
            subgraph_idx=graph_batch["subgraph_idx"],
            NP_sim=graph_batch.get("NP_sim"),
            I_S_sim=graph_batch.get("I_S_sim"),
            B_S_sim=graph_batch.get("B_S_sim"),
        )

        if not self.use_tiles:
            return self.head(graph_emb)

        seq = batch["seq"]
        lengths = batch["lengths"]
        max_len = seq.size(1)
        mask = lengths_to_mask(lengths.clamp(min=1, max=max_len), max_len, device=seq.device)
        tile_emb = self.tile_encoder(seq) * mask.unsqueeze(-1).float()
        seq_repr = self.temp_layer(tile_emb.transpose(1, 2), mask)

        trip_repr = self.trip_encoder(batch["trip_features"])

        return self.head(torch.cat([graph_emb, seq_repr, trip_repr], dim=1))

    # ----- Шаги -----
    def _step(self, batch, split: str):
        y_pred = self.forward(batch, dataset_type=split).squeeze(-1)
        y_true = batch["y_log"].squeeze(-1)
        loss = self.loss_fn(y_pred, y_true)

        buffer = self._metric_buffers[split]
        buffer["pred_log"].append(y_pred.detach().float().cpu())
        buffer["true_sec"].append(batch["y_sec"].squeeze(-1).detach().float().cpu())
        buffer["loss"].append((float(loss.detach()), int(y_true.numel())))
        # on_step только для train и только по флагу: шаговый лосс нужен, когда
        # кривую хотят видеть внутри эпохи, а не по одной точке на эпоху.
        self.log(f"{split}_loss", loss,
                 on_step=bool(self.log_step_loss and split == "train"),
                 on_epoch=True, prog_bar=split in ("train", "val"))
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._step(batch, "test")

    # ----- Метрики -----
    def to_seconds(self, pred_log: torch.Tensor) -> torch.Tensor:
        """log1p-предсказание -> секунды, с защитой от переполнения expm1.

        Клип применяется только к отчётным метрикам и к предсказаниям, но не к
        лоссу: иначе градиент на выбросах занулялся бы.
        """
        clipped = pred_log.clamp(min=self.hparams.pred_log_clip_min,
                                 max=self.hparams.pred_log_clip_max)
        return torch.expm1(clipped)

    def _record_history(self, split: str, metrics: Dict[str, float]) -> None:
        """Складывает метрики сплита в строку своей эпохи.

        Ключ — номер эпохи, а не порядок вызова: Lightning вызывает
        ``on_validation_epoch_end`` раньше ``on_train_epoch_end``, и привязка к
        порядку хуков тут уже один раз ломалась (см. _BestMetricTracker).
        """
        # self.trainer бросает RuntimeError, если модуль не привязан к Trainer
        # (так метрики считают юнит-тесты), поэтому берём приватный атрибут.
        trainer = getattr(self, "_trainer", None)
        if trainer is not None and trainer.sanity_checking:
            return
        if split == "test":
            # Тест — одно число в конце, а не кривая. Попав в history.csv, он
            # добавлял бы лишнюю строку «эпохи» с пустыми train/val.
            self.test_metrics = {name: float(value) for name, value in metrics.items()}
            return
        epoch = int(trainer.current_epoch) if trainer is not None else len(self.history)
        row = self.history.setdefault(epoch, {})
        row.update({name: float(value) for name, value in metrics.items()})

    def _compute_metrics(self, split: str):
        buffer = self._metric_buffers[split]
        if not buffer["pred_log"]:
            return {}

        preds = self.to_seconds(torch.cat(buffer["pred_log"]))
        labels = torch.cat(buffer["true_sec"])

        errors = preds - labels
        mae = errors.abs().mean()
        rmse = torch.sqrt((errors ** 2).mean())
        medae = errors.abs().median()
        ss_res = (errors ** 2).sum()
        ss_tot = ((labels - labels.mean()) ** 2).sum()
        r2 = 1 - ss_res / (ss_tot + 1e-8)
        # eps=1 секунда в знаменателе — как в src/common.mape_loss
        mape = 100.0 * (errors.abs() / labels.abs().clamp(min=1.0)).mean()

        metrics = {
            f"{split}_mae": mae,      # секунды — сопоставимо с остальными моделями репо
            f"{split}_rmse": rmse,
            f"{split}_r2": r2,
            f"{split}_medae": medae,
            f"{split}_mape": mape,
        }
        self.log_dict(metrics, prog_bar=(split == "val"))

        history = {name: float(value) for name, value in metrics.items()}
        if buffer["loss"]:
            total = sum(value * count for value, count in buffer["loss"])
            weight = sum(count for _, count in buffer["loss"])
            history[f"{split}_loss"] = total / max(weight, 1)
        self._record_history(split, history)
        return metrics

    def _reset(self, split: str):
        self._metric_buffers[split]["pred_log"].clear()
        self._metric_buffers[split]["true_sec"].clear()
        self._metric_buffers[split]["loss"].clear()

    def on_train_epoch_end(self):
        self._compute_metrics("train")
        self._reset("train")

    def on_validation_epoch_end(self):
        self._compute_metrics("val")
        self._reset("val")

    def on_test_epoch_end(self):
        buffer = self._metric_buffers["test"]
        if buffer["pred_log"]:
            # Отдаём движку предсказания в секундах — для графиков, как у остальных моделей.
            self.last_test_predictions = (
                self.to_seconds(torch.cat(buffer["pred_log"])).numpy(),
                torch.cat(buffer["true_sec"]).numpy(),
            )
        self._compute_metrics("test")
        self._reset("test")

    # ----- Оптимизатор -----
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            [p for p in self.parameters() if p.requires_grad],
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )

        cfg = dict(self.hparams.scheduler or {})
        name = str(cfg.get("name", "none")).lower()
        if name in ("none", "", "null"):
            return optimizer

        if name == "reduce_on_plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min",
                factor=float(cfg.get("factor", 0.5)),
                patience=int(cfg.get("patience", 3)),
                min_lr=float(cfg.get("min_lr", 1e-6)),
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "monitor": "val_mae",
                                 "interval": "epoch", "frequency": 1},
            }

        if name == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, int(self.hparams.max_epochs)),
                eta_min=float(cfg.get("min_lr", 1e-6)),
            )
            return {"optimizer": optimizer,
                    "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}

        raise ValueError(
            f"Неизвестный trainer.scheduler.name: {name!r}. "
            "Доступны: none, reduce_on_plateau, cosine."
        )
