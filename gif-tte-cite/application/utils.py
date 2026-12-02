import logging
import pickle
import random

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree


class LegacyNetwork:
    def __init__(self, city, graph, aux, examples, model):
        self.city = city
        self.graph = graph
        self.aux = aux
        self.examples = examples
        self.model = model
        self.tree = cKDTree(aux['available_points'])
        self.lines = [[(float(lng), float(lat)) for lat, lng in line]
                      for line in aux['edge_idx_2_points'].values() if len(line) >= 2]

    @classmethod
    def load(cls, city, data_dir, inference_dir):
        graph_path = data_dir / f'{city}_weighted.gpickle'
        aux_path = data_dir / f'{city}_aux_data.npy'
        if not graph_path.is_file() or not aux_path.is_file():
            return None
        # The original demo uses pickled artifacts. The configured files must be trusted.
        with graph_path.open('rb') as source:
            graph = pickle.load(source)
        aux = np.load(aux_path, allow_pickle=True).item()
        examples_path = data_dir / f'{city}.npy'
        examples = np.load(examples_path, allow_pickle=True).tolist() if examples_path.is_file() else None

        model = None
        prefix = city[0].upper()
        files = (inference_dir / f'{prefix}_nodes_features.csv',
                 inference_dir / f'{prefix}_edge_index.npz',
                 inference_dir / f'{city.title()}InfNoImgs.pt')
        if all(file.is_file() for file in files):
            if __package__:
                from .inference.API import GCT_TTE_inference
            else:
                from inference.API import GCT_TTE_inference
            model = GCT_TTE_inference(city, *files)
        else:
            logging.getLogger(__name__).warning('Модель для %s недоступна, прогноз отключён.', city)
        return cls(city, graph, aux, examples, model)

    def route(self, start, end):
        start_index = self.tree.query(start[::-1])[1]
        end_index = self.tree.query(end[::-1])[1]
        points_to_edges = self.aux['point_2_edge']
        edge_nodes = self.aux['edge_idx_2_nodes']
        source = edge_nodes[points_to_edges[tuple(self.tree.data[start_index])]][0]
        target = edge_nodes[points_to_edges[tuple(self.tree.data[end_index])]][0]
        path = nx.dijkstra_path(self.graph, source, target, weight='weight')
        edges = [self.aux['nodes_2_edge_id'][a, b] for a, b in zip(path, path[1:])]
        if not edges:
            lat, lng = self.tree.data[start_index]
            return [(float(lng), float(lat))], 0, 0 if self.model else None
        coords = [(float(lng), float(lat)) for edge in edges
                  for lat, lng in self.aux['edge_idx_2_points'][edge]]
        return coords, None, self.model.predict(self.city, edges) if self.model else None

    def sample_examples(self, count):
        return random.sample(self.examples, min(count, len(self.examples)))
