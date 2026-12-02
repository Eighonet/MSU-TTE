"""Serve the same raster GCT model and route preprocessing used for training."""

import math
import os
import sys
import warnings
from pathlib import Path
from time import time

import h5py
import numpy as np
import torch
from torch.nn.functional import linear
from torch_geometric.utils import to_torch_csr_tensor

if __package__:
    from .explain import build_variants, summarize, tile_position, along_route, split_route
else:
    from explain import build_variants, summarize, tile_position, along_route, split_route


def training_code():
    default = Path(__file__).resolve().parents[3] / '_hydra_ready' / '_hydra'
    root = Path(os.getenv('GCT_HYDRA_DIR') or default).resolve()
    if not (root / 'src' / 'gct' / 'model.py').is_file():
        raise ValueError(f'Исходники GCT-TTE Raster не найдены в {root}. Укажите GCT_HYDRA_DIR.')
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import src
    src_path = str(root / 'src')
    if src_path not in src.__path__:
        src.__path__.append(src_path)
    from builders.gct_builders import gct_builder_common as preparation
    from src.gct.data import fit_extra_scaler
    from src.gct.model import GCTTTERaster
    return preparation, fit_extra_scaler, GCTTTERaster


class RasterETA:
    def __init__(self, weights_path, dataset_path, city='abakan'):
        preparation, fit_extra_scaler, model_class = training_code()
        self.preparation = preparation
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(weights_path, map_location='cpu', weights_only=True, mmap=True)
        if checkpoint.get('model') != 'gct' or checkpoint.get('city') != city:
            raise ValueError(f'Ожидается чекпойнт GCT-TTE Raster для {city}.')
        config = checkpoint['config']['model']
        self.seq_len = int(config['seq_len'])
        if config['path_blind']:
            raise ValueError('Для произвольных маршрутов нужна модель с учётом пути.')
        with h5py.File(dataset_path, 'r') as h5:
            if (h5.attrs.get('format') != 'gct_tte_unified_v1'
                    or h5.attrs.get('visual_mode') != 'raster_original'
                    or not h5.attrs.get('build_complete')
                    or h5.attrs.get('seq_len') != self.seq_len):
                raise ValueError('Датасет не соответствует формату, длине или визуальной ветке GCT-TTE Raster.')
            if h5.attrs.get('extra_source') != 'time_derived_weather_zero':
                raise ValueError('Для этого датасета требуются исходные погодные признаки.')
            self.zoom = int(h5.attrs['zoom'])
            self.patch_distance = float(h5.attrs['patch_distance_m'])
            graph_x = np.asarray(h5['graph/node_features'][:], dtype=np.float32)
            edges = np.asarray(h5['graph/edge_index'][:], dtype=np.int64)
            osmids = h5['graph/osmids'].asstr()[:]
            keys = h5['visual/tile_keys'][:]
            visual_shape = h5['visual/embeddings'].shape
        self.osmids = {str(osmid): index for index, osmid in enumerate(osmids)}
        self.tiles = {tuple(key): index for index, key in enumerate(keys)}
        if (len(self.osmids) != len(osmids) or len(osmids) != graph_x.shape[0]
                or len(self.tiles) != len(keys) or visual_shape != (len(keys), 3712)):
            raise ValueError('Индексы дорожных сегментов или тайлов в датасете не согласованы.')
        if (edges.ndim != 2 or edges.shape[0] != 2
                or (edges.size and (edges.min() < 0 or edges.max() >= len(osmids)))):
            raise ValueError('Связи графа модели содержат неверные индексы.')
        self.mean, self.std = fit_extra_scaler(dataset_path, int(checkpoint['config']['dataset']['fold']))

        class CachedRaster(model_class):
            native_adj = None

            def _graph_structure(self):
                return self.native_adj if self.native_adj is not None else super()._graph_structure()

            def _run_graph_encoder(self):
                cached = getattr(self, 'encoded_graph', None)
                return cached if cached is not None else super()._run_graph_encoder()

        model = CachedRaster(
            torch.from_numpy(graph_x), torch.from_numpy(edges),
            model_hidden_size=config['hidden_size'], n_graph_layers=config['graph_layers'],
            use_infomax=config['use_infomax'], graph_model_name=config['graph_model_name'],
            num_transf_enc_layers=config['transformer_layers'], n_out_layers=config['out_layers'],
            alpha_g=config['alpha'], alpha_feat=config['alpha_feat'], linear_size=config['linear_size'],
            n_heads=config['n_heads'], path_blind=False, seq_len=self.seq_len,
            cache_gcn_norm=config['cache_gcn_norm'], use_sparse_adj=config['use_sparse_adj'],
            skip_unused_infomax_negative=config['skip_unused_infomax_negative'],
            fused_visual_projection=config['fused_visual_projection'],
        )
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        del checkpoint
        self.model = model.to(self.device).eval()
        self.batch_ok = None
        self._cache_inputs(dataset_path)

    @torch.inference_mode()
    def _cache_inputs(self, dataset_path):
        model = self.model
        if model.graph_model_name == 'GCNConv' and not model.use_sparse_adj:
            # Fused sparse propagation avoids materializing [edges, hidden] messages.
            n = len(self.osmids)
            model.native_adj = to_torch_csr_tensor(model.edge_index.flip(0), size=(n, n))
        model.register_buffer('encoded_graph', model._run_graph_encoder(), persistent=False)
        model.native_adj = model._adj_t = None
        model.graph_x = model.graph_x.new_empty((0, 0))
        model.edge_index = model.edge_index.new_empty((2, 0))
        for layer in model.graph_layers:
            if model.graph_model_name == 'GCNConv':
                layer._cached_edge_index = layer._cached_adj_t = None

        # Compose the two affine projections once and read embeddings in bounded batches.
        first, second = model.imgemb2tr1, model.imgemb2tr2
        weight = second.weight @ first.weight
        bias = linear(first.bias, second.weight, second.bias)
        self.padding_tile = len(self.tiles)
        self.projected_tiles = weight.new_empty((self.padding_tile + 1, weight.shape[0]))
        with h5py.File(dataset_path, 'r') as h5:
            images = h5['visual/embeddings']
            for start in range(0, self.padding_tile, 1024):
                batch = torch.from_numpy(images[start:start + 1024]).to(self.device, dtype=weight.dtype)
                self.projected_tiles[start:start + len(batch)] = linear(batch, weight, bias)
        self.projected_tiles[self.padding_tile] = bias

    @torch.inference_mode()
    def _estimate(self, graph_ids, visual_ids, length, extras):
        graph = torch.as_tensor(graph_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        visual_ids = [self.padding_tile if index < 0 else index for index in visual_ids]
        visual = self.projected_tiles[[*visual_ids, self.padding_tile]].unsqueeze(0)
        visual = visual + self.model._pe_like(visual, self.seq_len + 1).unsqueeze(0)
        normalized = (extras - self.mean) / self.std
        context = torch.as_tensor(normalized, dtype=torch.float32, device=self.device).unsqueeze(0)
        lengths = torch.tensor([length], dtype=torch.long, device=self.device)
        return float(self.model._decode(graph, visual, context, lengths).item())

    def _prepare(self, route):
        """Patch centres of a route with graph and tile ids, or (None, reason)."""
        centers = self.preparation.original_route_centers(route.coords, self.patch_distance)
        length = len(centers)
        if not 0 < length < self.seq_len:
            return None, 'route_length'
        graph_ids = [self.osmids.get(route.osmids[c.source_index]) for c in centers]
        if any(index is None for index in graph_ids):
            return None, 'missing_road'
        visual_ids = [self.tiles.get(self.preparation.lonlat_to_xyz(c.lon, c.lat, self.zoom)) for c in centers]
        if any(index is None for index in visual_ids):
            return None, 'missing_tile'
        return (centers, graph_ids, visual_ids), None

    def _sequences(self, graph_ids, visual_ids):
        # Same leading sentinel and trailing padding as H5TripWriter and RasterCollate.
        padding = [-1] * (self.seq_len - 1 - len(graph_ids))
        return [-1, *graph_ids, *padding], [-1, *visual_ids, *padding]

    def predict(self, route, timestamp=None):
        prepared, reason = self._prepare(route)
        if prepared is None:
            return None, reason
        centers, graph_ids, visual_ids = prepared
        graph_seq, visual_seq = self._sequences(graph_ids, visual_ids)
        extra = self.preparation.derive_extra_features([time() if timestamp is None else timestamp])
        seconds = self._estimate(graph_seq, visual_seq, len(centers), extra)
        if not math.isfinite(seconds):
            return None, 'unavailable'
        return seconds, None

    @torch.inference_mode()
    def _score_chunk(self, graphs, visuals, extras, length):
        """Score a batch of (graph ids, tile ids, raw extras) rows in one decoder call."""
        batch = len(graphs)
        graph = torch.as_tensor(graphs, dtype=torch.long, device=self.device)
        ids = np.where(visuals < 0, self.padding_tile, visuals)
        ids = np.concatenate([ids, np.full((batch, 1), self.padding_tile)], axis=1)
        visual = self.projected_tiles[torch.as_tensor(ids, dtype=torch.long, device=self.device)]
        visual = visual + self.model._pe_like(visual, self.seq_len + 1).unsqueeze(0)
        normalized = (np.asarray(extras) - self.mean) / self.std
        context = torch.as_tensor(normalized, dtype=torch.float32, device=self.device)
        lengths = torch.full((batch,), length, dtype=torch.long, device=self.device)
        scores = self.model._decode(graph, visual, context, lengths).reshape(-1)
        return scores.float().cpu().numpy()

    def _score(self, graphs, visuals, extras, length, reference=None, chunk=48):
        """Score many rows. Falls back to one call per row if batching disagrees with `reference`.

        `reference` is the single-route prediction of row 0; it is only used to verify that the
        batched decoder gives the same number as the path that predict() uses.
        """
        count = len(graphs)
        if self.batch_ok is not False:
            try:
                scores = np.concatenate([
                    self._score_chunk(graphs[lo:lo + chunk], visuals[lo:lo + chunk], extras[lo:lo + chunk], length)
                    for lo in range(0, count, chunk)])
                if scores.shape != (count,):
                    raise ValueError(f'ожидалось {count} оценок, получено {scores.shape}')
                if reference is not None:
                    agrees = abs(scores[0] - reference) <= 1e-3 * max(1.0, abs(reference))
                    self.batch_ok = bool(agrees)
                    if not agrees:
                        raise ValueError('батч и одиночный вызов дают разные значения')
                return scores
            except (ValueError, RuntimeError) as error:
                self.batch_ok = False
                warnings.warn(f'Батчевая оценка недоступна ({error}); считаю по одному маршруту, это медленнее.')
        return np.array([self._estimate(g.tolist(), v.tolist(), length, e)
                         for g, v, e in zip(graphs, visuals, extras)])

    def explain(self, route, timestamp=None, curve_timestamps=None):
        """Explain the prediction for a route by replacing one element at a time.

        Returns (result, None) or (None, reason). `result` holds the prediction, what it becomes
        without each branch, one entry per patch (polyline, tile, contribution of the road
        segment, of the raster tile and of both) and, when `curve_timestamps` is given, the
        prediction for the same route at each of those moments.
        """
        prepared, reason = self._prepare(route)
        if prepared is None:
            return None, reason
        centers, graph_ids, visual_ids = prepared
        length = len(centers)
        graph_seq, visual_seq = self._sequences(graph_ids, visual_ids)
        timestamp = time() if timestamp is None else timestamp
        extra = self.preparation.derive_extra_features([timestamp])
        reference = self._estimate(graph_seq, visual_seq, length, extra)
        if not math.isfinite(reference):
            return None, 'unavailable'

        graphs, visuals = build_variants(graph_seq, visual_seq, length)
        scores = self._score(graphs, visuals, [extra] * len(graphs), length, reference)
        try:
            summary = summarize(scores, length)
        except ValueError:
            return None, 'unavailable'

        curve = None
        if curve_timestamps:
            extras = [self.preparation.derive_extra_features([moment]) for moment in curve_timestamps]
            count = len(extras)
            values = self._score(np.tile(graphs[0], (count, 1)), np.tile(visuals[0], (count, 1)), extras, length)
            curve = [float(value) if math.isfinite(value) else None for value in values]

        first = centers[0]
        key = self.preparation.lonlat_to_xyz(first.lon, first.lat, self.zoom)
        x, y, _, _ = tile_position(first.lon, first.lat, self.zoom)
        if set(map(int, key)) != {self.zoom, x, y}:
            warnings.warn(f'Тайл {tuple(key)} модели не совпадает с z/x/y {self.zoom}/{x}/{y}: '
                          'миниатюры на сайте могут показывать другое место.')
        cumulative, along = along_route(route.coords, [(c.lon, c.lat, c.source_index) for c in centers])
        shapes = split_route(route.coords, cumulative, along)
        pieces = []
        for index, c in enumerate(centers):
            x, y, fx, fy = tile_position(c.lon, c.lat, self.zoom)
            pieces.append({
                'coords': shapes[index], 'center': [round(c.lat, 6), round(c.lon, 6)],
                'tile': [self.zoom, x, y], 'frac': [round(fx, 3), round(fy, 3)],
                'osmid': route.osmids[c.source_index],
                'graph': round(summary['graph'][index], 3), 'visual': round(summary['visual'][index], 3),
                'both': round(summary['both'][index], 3),
            })
        return {'timestamp': timestamp, 'zoom': self.zoom, 'patch_distance_m': self.patch_distance,
                'base': summary['base'], 'ablated': summary['ablated'], 'pieces': pieces, 'curve': curve}, None
