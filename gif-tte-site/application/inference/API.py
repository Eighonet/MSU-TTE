import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from .configs import (
    EXTRAS_ABAKAN, EXTRAS_OMSK, GRAPH_FEAT_SIZE_ABAKAN, GRAPH_FEAT_SIZE_OMSK,
    HIDDEN_SIZE, LINEAR_SIZE, SEQ_LEN_ABAKAN, SEQ_LEN_OMSK, alpha_feat, alpha_g,
    device, graph_model, n_encoder_layers, n_fuse_layers, n_graph_layers, use_infomax,
)
from .gcttte import GCTTTE, GraphRecurrentNet


CITIES = {
    'abakan': (GRAPH_FEAT_SIZE_ABAKAN, SEQ_LEN_ABAKAN, EXTRAS_ABAKAN),
    'omsk': (GRAPH_FEAT_SIZE_OMSK, SEQ_LEN_OMSK, EXTRAS_OMSK),
}


def read_edge_index(path):
    edges = np.load(path)
    if not isinstance(edges, np.ndarray):
        with edges as archive:
            if 'edge_index' in archive.files:
                edges = archive['edge_index']
            elif len(archive.files) == 1:
                edges = archive[archive.files[0]]
            else:
                raise ValueError(f'В {path} не найден однозначный массив edge_index.')
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError(f'Ожидается целочисленный массив edge_index размера (2, E) в {path}.')
    return torch.as_tensor(edges, dtype=torch.long)


class GCT_TTE_inference:
    def __init__(self, city, features, edge_index, weights):
        self.city = city.lower()
        feature_size, length, self.extras = CITIES[self.city]
        data = Data(x=torch.as_tensor(pd.read_csv(features).to_numpy(), dtype=torch.float),
                    edge_index=read_edge_index(edge_index)).to(device)
        model = GraphRecurrentNet(
            data, graph_feat_size=feature_size, seq_length=length, model_hidden_size=HIDDEN_SIZE,
            n_graph_layers=n_graph_layers, use_infomax=use_infomax, graph_model_name=graph_model,
            num_transf_enc_layers=n_encoder_layers, n_out_layers=n_fuse_layers, alpha_g=alpha_g,
            alpha_feat=alpha_feat, linear_size=LINEAR_SIZE,
        ).to(device)
        model.load_state_dict(torch.load(weights, map_location=device))
        self.api = GCTTTE(model.eval(), sequence_length=length)

    @torch.no_grad()
    def predict(self, city, edge_ids, extras=None):
        if self.city != city.lower():
            raise ValueError(f'Модель для {city} не загружена.')
        if len(edge_ids) == 0:
            return 0.0
        features = self.extras.squeeze(0) if extras is None else extras
        return self.api.predict(edge_ids, features).item()
