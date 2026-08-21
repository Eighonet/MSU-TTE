# _hydra/src/giftte/model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning.pytorch as pl
import numpy as np
from typing import Dict

# Импорты из нашего utils
from .utils import TileEncoder, TripFeatureEncoder, TempLayerMasked, lengths_to_mask

# Импорт SubGNN – предполагается, что он доступен в PYTHONPATH
try:
    from SubGNN import SubGNN
except ImportError:
    raise ImportError("SubGNN module is required for GIFTTE model")


class GIFTTE(pl.LightningModule):
    """
    GIFTTE – Graph-Integrated Feature Transformer for Travel Time Estimation.
    Комбинирует графовый энкодер (SubGNN), последовательность тайлов и трип-признаки.
    """

    def __init__(
        self,
        graph_model: SubGNN,
        tile_feature_dim: int,
        trip_feature_dim: int,
        max_seq_len: int = 256,
        emb_dim: int = 512,
        trip_emb_dim: int = 128,
        dropout: float = 0.1,
        freeze_subgnn: bool = False,
        learning_rate: float = 1e-3,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["graph_model"])

        # SubGNN часть
        self.subgnn = graph_model
        if freeze_subgnn:
            for param in self.subgnn.parameters():
                param.requires_grad = False

        self.subgnn_emb_dim = self.subgnn.out_dim  # определён в SubGNN

        # Тайловый энкодер
        self.tile_encoder = TileEncoder(tile_feature_dim, emb_dim, emb_dim // 2, dropout)
        self.temp_layer = TempLayerMasked(emb_dim=emb_dim, dropout=dropout)

        # Энкодер trip-признаков
        self.trip_encoder = TripFeatureEncoder(trip_feature_dim, max(64, trip_emb_dim), trip_emb_dim, dropout)

        # Регрессионная голова
        combined_dim = self.subgnn_emb_dim + emb_dim + trip_emb_dim
        self.head = nn.Sequential(
            nn.Linear(combined_dim, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim // 2, 1),
        )

        self.loss_fn = nn.MSELoss()
        self.learning_rate = learning_rate

        # Буферы для метрик
        self.train_preds = []
        self.train_labels = []
        self.val_preds = []
        self.val_labels = []
        self.test_preds = []
        self.test_labels = []

    def _get_subgnn_embeddings(self, dataset_type: str):
        """Возвращает эмбеддинги каналов SubGNN для данного сплита."""
        if dataset_type == "train":
            return (
                self.subgnn.train_N_I_cc_embed,
                self.subgnn.train_N_B_cc_embed,
                self.subgnn.train_S_I_cc_embed,
                self.subgnn.train_S_B_cc_embed,
                self.subgnn.train_P_I_cc_embed,
                self.subgnn.train_P_B_cc_embed,
            )
        elif dataset_type == "val":
            return (
                self.subgnn.val_N_I_cc_embed,
                self.subgnn.val_N_B_cc_embed,
                self.subgnn.val_S_I_cc_embed,
                self.subgnn.val_S_B_cc_embed,
                self.subgnn.val_P_I_cc_embed,
                self.subgnn.val_P_B_cc_embed,
            )
        else:  # test
            return (
                self.subgnn.test_N_I_cc_embed,
                self.subgnn.test_N_B_cc_embed,
                self.subgnn.test_S_I_cc_embed,
                self.subgnn.test_S_B_cc_embed,
                self.subgnn.test_P_I_cc_embed,
                self.subgnn.test_P_B_cc_embed,
            )

    def forward(self, batch: Dict, dataset_type: str = "train"):
        """
        batch: словарь с ключами:
            'graph' – словарь с полями для SubGNN,
            'seq' – тензор (B, max_seq_len, tile_feature_dim),
            'lengths' – тензор (B,),
            'trip_features' – тензор (B, trip_feature_dim)
        """
        graph_batch = batch["graph"]
        seq = batch["seq"]
        lengths = batch["lengths"]
        trip_features = batch["trip_features"]

        # --- SubGNN ветка ---
        N_I, N_B, S_I, S_B, P_I, P_B = self._get_subgnn_embeddings(dataset_type)
        graph_emb = self.subgnn.encode_subgraph(
            dataset_type=dataset_type,
            N_I_cc_embed=N_I,
            N_B_cc_embed=N_B,
            S_I_cc_embed=S_I,
            S_B_cc_embed=S_B,
            P_I_cc_embed=P_I,
            P_B_cc_embed=P_B,
            subgraph_ids=graph_batch["subgraph_ids"],
            cc_ids=graph_batch["cc_ids"],
            subgraph_idx=graph_batch["subgraph_idx"],
            NP_sim=graph_batch.get("NP_sim"),
            I_S_sim=graph_batch.get("I_S_sim"),
            B_S_sim=graph_batch.get("B_S_sim"),
        )

        # --- Тайловая ветка ---
        max_len = seq.size(1)
        lengths = lengths.clamp(min=1, max=max_len)
        mask = lengths_to_mask(lengths, max_len, device=seq.device)

        tile_emb = self.tile_encoder(seq)
        tile_emb = tile_emb * mask.unsqueeze(-1).float()
        seq_repr = self.temp_layer(tile_emb.transpose(1, 2), mask)

        # --- Trip-ветка ---
        trip_repr = self.trip_encoder(trip_features)

        # --- Объединение и голова ---
        combined = torch.cat([graph_emb, seq_repr, trip_repr], dim=1)
        y_pred = self.head(combined)
        return y_pred

    # ----- Методы обучения, валидации, теста -----
    def training_step(self, batch, batch_idx):
        y_pred = self.forward(batch, dataset_type="train").squeeze(-1)
        y_true = batch["y_log"].squeeze(-1)
        loss = self.loss_fn(y_pred, y_true)

        self.train_preds.append(y_pred.detach().cpu())
        self.train_labels.append(y_true.detach().cpu())
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        y_pred = self.forward(batch, dataset_type="val").squeeze(-1)
        y_true = batch["y_log"].squeeze(-1)
        loss = self.loss_fn(y_pred, y_true)

        self.val_preds.append(y_pred.detach().cpu())
        self.val_labels.append(y_true.detach().cpu())
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        y_pred = self.forward(batch, dataset_type="test").squeeze(-1)
        y_true = batch["y_log"].squeeze(-1)
        loss = self.loss_fn(y_pred, y_true)

        self.test_preds.append(y_pred.detach().cpu())
        self.test_labels.append(y_true.detach().cpu())
        self.log("test_loss", loss, on_step=False, on_epoch=True)
        return loss

    def _compute_metrics(self, preds, labels, prefix: str):
        if len(preds) == 0:
            return {}
        preds = torch.cat(preds)
        labels = torch.cat(labels)

        mae = torch.mean(torch.abs(preds - labels))
        mse = torch.mean((preds - labels) ** 2)
        rmse = torch.sqrt(mse)
        ss_res = torch.sum((labels - preds) ** 2)
        ss_tot = torch.sum((labels - labels.mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-8)
        medae = torch.median(torch.abs(preds - labels))
        mask = labels != 0
        mape = 100.0 * torch.mean(torch.abs((labels[mask] - preds[mask]) / labels[mask])) if mask.sum() > 0 else torch.tensor(0.0)

        metrics = {
            f"{prefix}_mae": mae,
            f"{prefix}_rmse": rmse,
            f"{prefix}_r2": r2,
            f"{prefix}_medae": medae,
            f"{prefix}_mape": mape,
        }
        self.log_dict(metrics, prog_bar=(prefix == "val"))
        return metrics

    def on_train_epoch_end(self):
        self._compute_metrics(self.train_preds, self.train_labels, "train")
        self.train_preds.clear()
        self.train_labels.clear()

    def on_validation_epoch_end(self):
        self._compute_metrics(self.val_preds, self.val_labels, "val")
        self.val_preds.clear()
        self.val_labels.clear()

    def on_test_epoch_end(self):
        self._compute_metrics(self.test_preds, self.test_labels, "test")
        self.test_preds.clear()
        self.test_labels.clear()

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=self.learning_rate,
        )
        return optimizer