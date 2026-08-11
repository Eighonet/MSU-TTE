# _hydra/src/giftte/engine.py

import os
import torch
import lightning.pytorch as pl
from omegaconf import DictConfig
from torch.utils.data import DataLoader, random_split, Subset
import numpy as np
import time
from tqdm import tqdm

from .model import GIFTTE
from .dataset import GIFTTEDataset, giftte_collate
from .utils import FeatureScaler, VectorScaler

# Импорты из внешних модулей (SubGNN, PrecomputedTripDataset, SubgraphDataset)
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from SubGNN import SubGNN
from datasets import SubgraphDataset
from vec_npz import PrecomputedTripDataset
import config as global_config


def run(cfg: DictConfig) -> float:
    pl.seed_everything(cfg.seed, workers=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------- 1. Инициализация SubGNN ----------
    subgnn_params = cfg.model.subgnn
    hparams = dict(subgnn_params.hparams) if 'hparams' in subgnn_params else {}

    subgnn = SubGNN(
        hparams=hparams,
        graph_path=subgnn_params.get('graph_path', 'edge_list.txt'),
        subgraph_path=subgnn_params.get('subgraph_path', 'subgraphs.pth'),
        embedding_path=subgnn_params.get('embedding_path', 'graphsaint_gcn_embeddings.pth'),
        similarities_path=subgnn_params.get('similarities_path', 'similarities'),
        shortest_paths_path=subgnn_params.get('shortest_paths_path', 'shortest_path_matrix.npy'),
        degree_dict_path=subgnn_params.get('degree_dict_path', 'degree_sequence.txt'),
        ego_graph_path=subgnn_params.get('ego_graph_path', 'ego_graphs.txt'),
    )
    subgnn.prepare_data()

    # ---------- 2. Создание SubgraphDataset ----------
    train_g_ds = SubgraphDataset(
        subgnn.train_sub_G, subgnn.train_sub_G_label,
        subgnn.train_cc_ids, subgnn.train_N_border,
        subgnn.shortest_paths, multilabel=False, multilabel_binarizer=None
    )
    val_g_ds = SubgraphDataset(
        subgnn.val_sub_G, subgnn.val_sub_G_label,
        subgnn.val_cc_ids, subgnn.val_N_border,
        subgnn.shortest_paths, multilabel=False, multilabel_binarizer=None
    )
    if hasattr(subgnn, 'test_sub_G') and len(subgnn.test_sub_G) > 0:
        test_g_ds = SubgraphDataset(
            subgnn.test_sub_G, subgnn.test_sub_G_label,
            subgnn.test_cc_ids, subgnn.test_N_border,
            subgnn.shortest_paths, multilabel=False, multilabel_binarizer=None
        )
    else:
        test_g_ds = None

    # ---------- 3. PrecomputedTripDataset и разбиение ----------
    full_tile_ds = PrecomputedTripDataset(
        index_csv=cfg.dataset.index_csv,
        max_target_sec=cfg.dataset.max_target_sec,
    )
    n_total = len(full_tile_ds)
    n_train = int(cfg.dataset.train_ratio * n_total)
    n_val = int(cfg.dataset.val_ratio * n_total)
    n_test = n_total - n_train - n_val

    train_tile_ds, val_tile_ds, test_tile_ds = random_split(
        full_tile_ds, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(cfg.seed)
    )

    # Приводим длины графовых и тайловых сплитов к одинаковому размеру
    if len(train_g_ds) != len(train_tile_ds):
        min_len = min(len(train_g_ds), len(train_tile_ds))
        train_g_ds = Subset(train_g_ds, range(min_len))
        train_tile_ds = Subset(train_tile_ds, range(min_len))
    if len(val_g_ds) != len(val_tile_ds):
        min_len = min(len(val_g_ds), len(val_tile_ds))
        val_g_ds = Subset(val_g_ds, range(min_len))
        val_tile_ds = Subset(val_tile_ds, range(min_len))

    # ---------- 4. Обучение скейлеров ----------
    train_tile_arrays, train_trip_vectors = [], []
    for idx in tqdm(range(len(train_tile_ds)), desc="Fitting scalers"):
        sample = train_tile_ds[idx]
        train_tile_arrays.append(sample["x"].numpy())
        train_trip_vectors.append(sample["trip_features"].numpy())

    tile_scaler = FeatureScaler(); tile_scaler.fit(train_tile_arrays)
    trip_scaler = VectorScaler(); trip_scaler.fit(train_trip_vectors)

    # ---------- 5. GIFTTEDataset и DataLoader'ы ----------
    train_ds = GIFTTEDataset(
        graph_dataset=train_g_ds,
        tile_dataset=train_tile_ds,
        tile_scaler=tile_scaler,
        trip_scaler=trip_scaler,
        max_seq_len=cfg.dataset.max_seq_len,
    )
    val_ds = GIFTTEDataset(
        graph_dataset=val_g_ds,
        tile_dataset=val_tile_ds,
        tile_scaler=tile_scaler,
        trip_scaler=trip_scaler,
        max_seq_len=cfg.dataset.max_seq_len,
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg.trainer.batch_size, shuffle=True,
        collate_fn=giftte_collate, num_workers=cfg.trainer.num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.trainer.batch_size, shuffle=False,
        collate_fn=giftte_collate, num_workers=cfg.trainer.num_workers, pin_memory=True
    )

    # ---------- 6. Модель GIFTTE ----------
    sample0 = train_tile_ds[0]
    tile_feature_dim = sample0["x"].shape[1]
    trip_feature_dim = sample0["trip_features"].shape[0]

    model = GIFTTE(
        graph_model=subgnn,
        tile_feature_dim=tile_feature_dim,
        trip_feature_dim=trip_feature_dim,
        max_seq_len=cfg.dataset.max_seq_len,
        emb_dim=cfg.model.emb_dim,
        trip_emb_dim=cfg.model.trip_emb_dim,
        dropout=cfg.model.dropout,
        freeze_subgnn=cfg.model.freeze_subgnn,
        learning_rate=cfg.trainer.learning_rate,
    )

    # ---------- 7. Trainer ----------
    logger = pl.loggers.CSVLogger(
        save_dir=cfg.trainer.log_dir or "logs/",
        name=cfg.trainer.run_name or "GIFTTE",
        version=cfg.trainer.version or 1,
    )
    early_stop = pl.callbacks.EarlyStopping(
        monitor="val_mae", min_delta=cfg.trainer.early_stopping_min_delta,
        patience=cfg.trainer.early_stopping_patience, mode="min"
    )
    checkpoint = pl.callbacks.ModelCheckpoint(
        monitor="val_mae", mode="min", save_top_k=1,
        dirpath=cfg.trainer.checkpoint_dir or "checkpoints/GIFTTE/",
        filename="best-{epoch:02d}-{val_mae:.2f}",
    )

    trainer = pl.Trainer(
        max_epochs=cfg.trainer.epochs,
        accelerator="auto", devices=1,
        gradient_clip_val=cfg.trainer.grad_clip_norm,
        logger=logger,
        callbacks=[early_stop, checkpoint],
        log_every_n_steps=10,
        deterministic=True,
    )

    trainer.fit(model, train_loader, val_loader)

    # ---------- 8. Тестирование (если есть test) ----------
    if test_tile_ds is not None and len(test_tile_ds) > 0 and test_g_ds is not None:
        if len(test_g_ds) != len(test_tile_ds):
            min_len = min(len(test_g_ds), len(test_tile_ds))
            test_g_ds = Subset(test_g_ds, range(min_len))
            test_tile_ds = Subset(test_tile_ds, range(min_len))
        test_ds = GIFTTEDataset(
            graph_dataset=test_g_ds,
            tile_dataset=test_tile_ds,
            tile_scaler=tile_scaler,
            trip_scaler=trip_scaler,
            max_seq_len=cfg.dataset.max_seq_len,
        )
        test_loader = DataLoader(
            test_ds, batch_size=cfg.trainer.batch_size, shuffle=False,
            collate_fn=giftte_collate, num_workers=cfg.trainer.num_workers, pin_memory=True
        )
        best_path = checkpoint.best_model_path
        if best_path:
            model = GIFTTE.load_from_checkpoint(
                best_path,
                graph_model=subgnn,
                tile_feature_dim=tile_feature_dim,
                trip_feature_dim=trip_feature_dim,
                max_seq_len=cfg.dataset.max_seq_len,
                emb_dim=cfg.model.emb_dim,
                trip_emb_dim=cfg.model.trip_emb_dim,
                dropout=cfg.model.dropout,
                freeze_subgnn=cfg.model.freeze_subgnn,
                learning_rate=cfg.trainer.learning_rate,
            )
        trainer.test(model, test_loader, verbose=False)

    best_val_mae = trainer.callback_metrics.get("val_mae", float('inf'))
    return best_val_mae