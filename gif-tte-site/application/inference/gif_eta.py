"""Serve the unique2 GIF-TTE checkpoint with its original city input bundle."""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .explain import tile_position
from .giftte.raster_geometry import crop_keys, global_pixels, tile_centres, tile_keys


# Inference settings from the unique2 final configuration and its training defaults.
UNIQUE2_CONFIG = dict(
    d_model=256, layers=3, nhead=8, dropout=0.2, ffn_mult=4, max_len=192,
    seed=12, batch_size=64, lr=0.001, grad_clip=5.0, iqr_k=1.5, max_train_sec=7200,
    subgnn=dict(trainable_cc=False, freeze_node_embeds=True),
)


@lru_cache(maxsize=1)
def load_regnet(variant, weight, weights_file, device):
    from torchvision.models import get_model, get_model_weights
    recipe = get_model_weights(variant)[weight]
    model = get_model(variant, weights=None)
    state = torch.load(weights_file, weights_only=True, map_location='cpu', mmap=True)
    model.load_state_dict(state, strict=True, assign=True)
    model.fc = torch.nn.Identity()
    return model.to(device).eval(), recipe.transforms()


class RasterFeatures:
    """RegNet features for the tile-centered windows used by the training recipe."""

    def __init__(self, path, weights_file, meta, device):
        if __package__ == 'inference':
            from mbtiles import MBTiles
        else:
            from ..mbtiles import MBTiles
        self.image_tiles = MBTiles(path)
        self.zoom = int(meta['zoom'])
        self.window = int(meta['window_pixels'])
        self.device = device
        if self.image_tiles.vector or not self.image_tiles.minzoom <= self.zoom <= self.image_tiles.maxzoom:
            raise ValueError(f'Expected raster MBTiles with zoom {self.zoom}: {path}')
        self.model, self.transform = load_regnet(meta['variant'], meta['weight'], weights_file, device)
        self.read_image = lru_cache(maxsize=256)(self._read_image)
        self.embed = lru_cache(maxsize=4096)(self._embed)

    def _read_image(self, x, y):
        from io import BytesIO
        from PIL import Image
        blob = self.image_tiles.read(self.zoom, x, y)
        if blob is None:
            return None
        with Image.open(BytesIO(blob)) as tile:
            rgba = tile.convert('RGBA')
            white = Image.new('RGBA', tile.size, 'white')
            rgb = Image.alpha_composite(white, rgba).convert('RGB')
            return rgb if rgb.size == (256, 256) else rgb.resize((256, 256), Image.Resampling.BILINEAR)

    @torch.inference_mode()
    def _embed(self, key):
        from PIL import Image
        tx, ty = key >> 32, key & 0xFFFFFFFF
        if self.read_image(tx, ty) is None:
            return None
        lon_lat = tile_centres(np.array([key], dtype=np.uint64), self.zoom)
        x, y, _ = global_pixels(lon_lat, self.zoom)
        left = math.floor(x.item() - self.window / 2)
        top = math.floor(y.item() - self.window / 2)
        crop = Image.new('RGB', (self.window, self.window), 'white')
        for row in range(top // 256, (top + self.window - 1) // 256 + 1):
            for col in range(left // 256, (left + self.window - 1) // 256 + 1):
                tile = self.read_image(col % (1 << self.zoom), row)
                if tile is not None:
                    crop.paste(tile, (col * 256 - left, row * 256 - top))
        result = self.model(self.transform(crop).unsqueeze(0).to(self.device))[0]
        return result.float().cpu().numpy().astype(np.float16)


def live_subgnn(graph_dir, cfg, embeddings, device):
    import networkx as nx
    from omegaconf import OmegaConf
    from .giftte.lazy_subgnn import make_lazy
    from .giftte.memory import skip_unused_cc_tables
    from .giftte.anchor_sims import AnchorOracle, csr_from_networkx, register_landmarks, _trip_block
    from .giftte.subgnn import SubGNNEncoder
    from .giftte.subgnn.anchor_patch_samplers import init_anchors_pos_ext

    class LiveAnchors(AnchorOracle):
        def __init__(self, graph):
            self.n_nodes = len(graph)
            self.ptr, self.idx = csr_from_networkx(graph, self.n_nodes, shift=1)
            self.landmarks = np.zeros(0, np.int64)
            self.landmark_dist = np.zeros((0, self.n_nodes), np.uint16)
            self.scratch = (np.full(self.n_nodes, -1, np.int32), np.empty(self.n_nodes, np.int32),
                            np.zeros(self.n_nodes, np.bool_))

        def _trip_matrix(self, nodes):
            result = np.empty(len(nodes) ** 2, np.uint16)
            _trip_block(self.ptr, self.idx, nodes.astype(np.int32), result, *self.scratch)
            return result.reshape(len(nodes), len(nodes))

    class RouteEncoder(SubGNNEncoder):
        def read_data(self):
            self.networkx_graph = nx.read_edgelist(graph_dir / 'edge_list.txt', nodetype=lambda n: int(n) + 1)
            if self.networkx_graph.number_of_nodes() != len(embeddings) - 1:
                raise ValueError('GIF-TTE graph and node embeddings have different sizes.')
            self._hparams['node_embed_size'] = embeddings.shape[1]
            self.node_embeddings = torch.nn.Embedding.from_pretrained(embeddings, freeze=True, padding_idx=0)

    model_config = Path(__file__).with_name('giftte') / 'giftte.yaml'
    settings = OmegaConf.create(dict(model=OmegaConf.load(model_config),
        seed=cfg['seed'], trainer=dict(batch_size=cfg['batch_size'], lr=cfg['lr'],
                                      grad_clip_norm=cfg['grad_clip'], save_dir=str(graph_dir))))
    params = OmegaConf.to_container(settings.model.subgnn.hparams, resolve=True)
    params.update(cfg['subgnn'])
    # Initialize the original encoder with its sparse graph mode, then use its exact anchor-similarity
    # oracle with distances computed only for the selected route.
    params['shortest_paths_mode'] = 'bfs'
    sg = RouteEncoder(params, 'edge_list.txt', '', '', '', '', '', '')
    sg.shortest_paths = LiveAnchors(sg.networkx_graph)
    sg.test_sub_G = [[]]
    skip_unused_cc_tables(sg)
    make_lazy(sg, cfg['seed'])
    rng = np.random.get_state()
    try:
        np.random.seed(cfg['seed'])
        sg.anchors_pos_ext = init_anchors_pos_ext(params, sg.networkx_graph, device)
    finally:
        np.random.set_state(rng)
    sg.anchors_structure = None
    register_landmarks(sg)
    sg.test_sub_G = [[]]
    sg.prepare_test_data()
    return sg.to(device).eval()


class RouteMapEncoder(torch.nn.TransformerEncoder):
    """Reuse the map encoding across departures of the prepared route."""

    encoded = None

    def forward(self, src, *args, **kwargs):
        if self.encoded is None:
            output = super().forward(src, *args, **kwargs)
            self.encoded = output[:1].detach()
            return output
        return self.encoded.expand(src.size(0), -1, -1)


class GifETA:
    def __init__(self, checkpoint, bundle, raster, regnet, *, city, timezone):
        from .giftte.anchor_sims import LazySims
        from .giftte.lazy_subgnn import LazyBorder, LazyCC, worker_anchor_tables
        from .giftte.model import GIFTTEExactSubGNN

        self.keys_for = (tile_keys, crop_keys)
        self.lazy_cc, self.lazy_border, self.anchor_tables = LazyCC, LazyBorder, worker_anchor_tables
        self.collate_sims = LazySims.collate
        self.timezone = timezone
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.last_route = self.last_prepared = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        prepared = bundle / 'trips' / 'trips.npz'
        if not prepared.is_file():
            prepared = bundle / 'trips.npz'
        graph = bundle / 'graph'
        visual = bundle / 'visual' / 'regnet_embeddings.npy'
        self.ids = self._read_ids(bundle / 'road_ids.json')
        graph_ids = self._read_ids(graph / 'node_road_ids.json')
        self.osmids = {key: i for i, key in enumerate(self.ids)}
        self.graph_ids = {key: i + 1 for i, key in enumerate(graph_ids)}
        self.graph_osmids = graph_ids
        with np.load(bundle / 'graph.npz') as data:
            road_attrs = data['node_features']
        cfg = UNIQUE2_CONFIG.copy()
        if (bundle / 'config.json').is_file():
            cfg.update(json.loads((bundle / 'config.json').read_text(encoding='utf-8')))
        self.max_len = int(cfg['max_len'])
        meta_path = visual.with_suffix('.json')
        if not meta_path.is_file():
            meta_path = visual.with_name('regnet_metadata.json')
        # run_prep.py uses these settings for the original unique2 raster bundles.
        meta = dict(zoom=16, window_pixels=384, dedup_unit='tile', variant='regnet_y_32gf', weight='IMAGENET1K_V2')
        if meta_path.is_file():
            meta.update(json.loads(meta_path.read_text(encoding='utf-8')))
        self.zoom = int(meta['zoom'])
        self.window = int(meta['window_pixels'])
        self.dedup = meta['dedup_unit']
        if self.dedup not in ('tile', 'crop') or not 0 <= self.zoom <= 22:
            raise ValueError('Invalid GIF-TTE raster metadata.')
        self.keys = self.visual = self.raster = None
        if visual.is_file():
            self.keys = np.load(visual.with_name('regnet_embeddings_crop_keys.npy'), mmap_mode='r')
            self.visual = np.load(visual, mmap_mode='r')
            if (self.visual.shape != (len(self.keys), 3712) or self.keys.ndim != 1
                    or np.any(self.keys[1:] <= self.keys[:-1])):
                raise ValueError('Invalid indexed GIF-TTE raster embeddings.')
        if raster and regnet and self.dedup == 'tile':
            self.raster = RasterFeatures(raster, regnet, meta, self.device)
        if self.visual is None and self.raster is None:
            raise FileNotFoundError('Supply indexed RegNet embeddings or the source raster and RegNet weights.')
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')['state']
        embedding = state['subgnn.node_embeddings.weight']
        if road_attrs.shape != (len(self.ids), 33) or len(graph_ids) + 1 != embedding.shape[0]:
            raise ValueError(f'{city}: input tables do not match these GIF-TTE weights.')
        self.road_lengths = np.expm1(road_attrs[:, 21])

        with (graph / 'subgraphs.pth').open(encoding='utf-8') as rows:
            training_ids = {fields[3] for line in rows if len(fields := line.strip().split('\t')) == 4
                            and fields[0] and fields[2] == 'train'}
        with np.load(prepared) as data:
            targets = data['target_sec'].astype(np.float64)
            trip_ids = data['trip_ids']
            paths = data['trip_features'][:, 0].astype(np.float64)
            schema = json.loads(prepared.with_name('schema.json').read_text(encoding='utf-8'))
        q25, q75 = np.percentile(targets, [25.0, 75.0])
        margin = cfg['iqr_k'] * (q75 - q25)
        lo, hi = min(0.0, q25 - margin), q75 + margin
        self.timezone = schema.get('timezone') or timezone
        train = np.fromiter((str(value) in training_ids for value in trip_ids), dtype=bool, count=len(trip_ids))
        train &= (targets >= lo) & (targets <= min(hi, cfg['max_train_sec'] or math.inf))
        if not train.any():
            raise ValueError(f'{city}: no matching training trips for GIF-TTE normalization.')
        speed_bias = float(np.mean(np.log1p(targets[train]) - paths[train]))
        sg = self.sg = live_subgnn(graph, cfg, embedding, self.device)

        class RouteModel(GIFTTEExactSubGNN):
            def graph_embedding(self, batch, split):
                if 'encoded_graph' not in batch:
                    return super().graph_embedding(batch, split)
                return batch['encoded_graph'].expand(batch['lengths'].size(0), -1)

        self.model = RouteModel(
            sg, visual_dim=3712, trip_dim=9, step_dim=2, road_attr_dim=33,
            d_model=cfg['d_model'], nhead=cfg['nhead'], layers=cfg['layers'], dropout=cfg['dropout'],
            max_len=self.max_len, ffn_mult=cfg['ffn_mult'], readout='attn', condition='film', head='blend',
            time_emb=True, step_rnn=True, fusion='late', duplicated_road_length=(1, 21),
            strict_modalities=True, visual_route_geometry=True,
        ).to(self.device).eval()
        map_encoder = self.model.map_encoder
        self.model.map_encoder = RouteMapEncoder(
            map_encoder.layers[0], len(map_encoder.layers), norm=map_encoder.norm,
            enable_nested_tensor=False,
        ).eval()
        self.model.load_state_dict(state, strict=True)
        self.model.requires_grad_(False)
        self.model.set_tables(road_attr=road_attrs, speed_bias=speed_bias, base_col=0)
        self.model.max_log = math.log1p(hi)

    @staticmethod
    def _read_ids(path):
        raw = json.loads(path.read_text(encoding='utf-8'))
        ids = [str(value) for value in raw]
        if not isinstance(raw, list) or len(set(ids)) != len(ids):
            raise ValueError(f'Invalid road IDs in {path}.')
        return ids

    def _sample(self, route):
        offsets = np.asarray(route.offsets_m)
        distances = np.r_[np.arange(0, route.distance_m, 500.0), route.distance_m]
        n = len(distances)
        points = np.column_stack([np.interp(distances, offsets, axis) for axis in np.asarray(route.coords).T])
        section_ends = np.asarray([section['end_m'] for section in route.sections])
        owners = np.searchsorted(section_ends, distances, side='right').clip(max=len(section_ends) - 1)
        osmids = [route.sections[i]['osmid'] for i in owners]
        [lon, lat] = points.T
        dlon, dlat = np.deg2rad(np.diff(lon)), np.deg2rad(np.diff(lat))
        arc = np.sin(dlat / 2) ** 2 + np.cos(np.deg2rad(lat[:-1])) * np.cos(np.deg2rad(lat[1:])) * np.sin(dlon / 2) ** 2
        steps_m = np.r_[0, 2 * 6371000 * np.arcsin(np.sqrt(np.clip(arc, 0, 1)))]
        angle = np.arctan2(np.diff(lat) * 111132, np.diff(lon) * 111320 * np.cos(np.deg2rad((lat[:-1] + lat[1:]) / 2)))
        turn_delta = np.diff(angle)
        turns = np.r_[0, 0, np.arctan2(np.sin(turn_delta), np.cos(turn_delta))]
        total = steps_m.sum()
        dlon, dlat = np.deg2rad(points[-1] - points[0])
        arc = np.sin(dlat / 2) ** 2 + np.cos(np.deg2rad(lat[0])) * np.cos(np.deg2rad(lat[-1])) * np.sin(dlon / 2) ** 2
        crow = 2 * 6371000 * np.arcsin(np.sqrt(np.clip(arc, 0, 1)))
        summary = [np.log1p(crow), np.log1p(min(total / max(crow, 1), 100)), np.log1p(n), len(set(osmids)) / n]
        selected = np.rint(np.linspace(0, n - 1, min(n, self.max_len))).astype(int)
        metres = np.diff(np.cumsum(steps_m)[selected], prepend=0)
        same = np.asarray([False, *[a == b for a, b in zip(osmids, osmids[1:])]])
        angles = turns[selected]
        visual_steps = np.column_stack([metres / max(total, 1e-8), np.sin(angles), np.cos(angles), np.abs(angles)])
        visual_turns = [np.abs(turns).mean(), (np.abs(turns) > np.pi / 4).mean()]
        return distances[selected], points[selected], [osmids[i] for i in selected], same[selected], visual_steps, visual_turns, total, summary

    @torch.no_grad()
    def _prepare(self, route):
        if not route.sections:
            return None, 'route_length'
        distances, points, osmids, same, visual_steps, visual_turns, total, summary = self._sample(route)
        all_roads = {section['osmid'] for section in route.sections}
        if any(road not in self.graph_ids for road in all_roads) or any(road not in self.osmids for road in osmids):
            return None, 'missing_road'
        ids = np.asarray([self.osmids[road] for road in osmids])
        if self.dedup == 'tile':
            keys = self.keys_for[0](points.astype(np.float32), self.zoom)
        else:
            keys = self.keys_for[1](points.astype(np.float32), self.zoom, self.window)
        def feature(key):
            if self.keys is not None:
                index = np.searchsorted(self.keys, key)
                if index < len(self.keys) and self.keys[index] == key:
                    return self.visual[index]
            return self.raster.embed(int(key)) if self.raster is not None else None

        vectors = [feature(key) for key in keys]
        if any(vector is None for vector in vectors):
            return None, 'missing_tile'
        if self.dedup == 'tile':
            tile_keys = [(self.zoom, int(key) >> 32, int(key) & 0xFFFFFFFF) for key in keys]
        else:
            tile_keys = [(self.zoom, *tile_position(lng, lat, self.zoom)[:2]) for lng, lat in points]
        nodes = sorted(self.graph_ids[road] for road in all_roads)
        sg = self.sg
        sg.test_sub_G[0] = nodes
        tg = sg._lazy_tg
        cc = self.lazy_cc(tg, sg.test_sub_G)[0]
        border = self.lazy_border(tg, sg.test_sub_G)[0]
        sims = sg.shortest_paths.sample_sims(nodes, cc, border)
        sims.idx = 0
        sims.anchors = {key: table[0] for key, table in self.anchor_tables(sg, 'test').items()}
        tensor = lambda values, dtype=torch.float32: torch.as_tensor(values, dtype=dtype, device=self.device).unsqueeze(0)
        batch = dict(
            seq=tensor(np.array(vectors, dtype=np.float32)), sequence_size=len(ids),
            lengths=tensor(len(ids), torch.long), visual_steps=tensor(visual_steps), visual_turns=tensor(visual_turns),
            graph=dict(subgraph_ids=tensor(nodes, torch.long), cc_ids=cc.to(self.device).unsqueeze(0),
                       subgraph_idx=tensor([0], torch.long), NP_sim=self.collate_sims([sims], sims.n_nodes).to(self.device),
                       road_ids=tensor(ids, torch.long), route_summary=tensor(summary),
                       step_features=tensor(np.column_stack([same, np.log1p(self.road_lengths[ids])]))),
        )
        batch['encoded_graph'] = self.model.graph_embedding(batch, 'test')
        selected_border = {self.graph_osmids[int(node) - 1] for _, nodes in tg.components(nodes) for node in nodes}
        return (batch, total, distances, tile_keys, selected_border), None

    def _departures(self, total, timestamps):
        from datetime import datetime
        from zoneinfo import ZoneInfo
        timezone = ZoneInfo(self.timezone)
        rows = []
        for timestamp in timestamps:
            at = datetime.fromtimestamp(int(timestamp), tz=timezone)
            hour = math.tau * (at.hour + at.minute / 60) / 24
            day = math.tau * at.weekday() / 7
            rows.append([math.log1p(total), math.sin(hour), math.cos(hour), math.sin(day), math.cos(day)])
        return torch.tensor(rows, dtype=torch.float32, device=self.device)

    def _predict_details(self, batch, compact=False):
        scores = {}

        def attention(name):
            def read(module, args, kwargs):
                query, key, value = args
                _, weights = module.forward(query[:, :1], key, value, key_padding_mask=kwargs['key_padding_mask'])
                scores[name] = weights[0, 0].detach()
            return read

        def fusion(_, args):
            value = args[0].detach().requires_grad_()
            scores['fusion'] = value
            return (value,)

        handles = [self.model.pool_attn.register_forward_pre_hook(attention('pool'), with_kwargs=True)]
        if self.last_map_attention is None:
            self.model.map_encoder.encoded = None
            handles.append(self.model.map_encoder.layers[-1].self_attn.register_forward_pre_hook(
                attention('map'), with_kwargs=True))
        if not compact:
            handles.extend([
                self.model.blend_gate.register_forward_hook(lambda _, __, result: scores.update(gate=result.detach())),
                self.model.late_proj.register_forward_pre_hook(fusion),
            ])
        share = None
        try:
            with torch.set_grad_enabled(not compact):
                output = self.model(batch, split='test')
                if not compact:
                    cross = scores['fusion']
                    gradient, = torch.autograd.grad(output['pred_log'].sum(), cross)
                    magnitude = (gradient * cross).abs().view(2, -1).sum(dim=-1).detach()
                    share = (magnitude / magnitude.sum()).tolist() if magnitude.sum() > 0 else None
        finally:
            for handle in handles:
                handle.remove()
        self.last_map_attention = scores.get('map', self.last_map_attention)
        scores['map'] = self.last_map_attention
        return output, scores, share

    @torch.no_grad()
    def _curve(self, batch, total, timestamps):
        values = []
        graph = batch['graph']
        for shared in self._departures(total, timestamps).split(8):
            size = len(shared)
            expanded = {key: value.expand(size, *value.shape[1:]).contiguous() if isinstance(value, torch.Tensor) else value
                        for key, value in batch.items()}
            expanded['graph'] = {key: value.expand(size, *value.shape[1:]).contiguous() if isinstance(value, torch.Tensor) else value
                                 for key, value in graph.items()}
            expanded['shared_features'] = shared
            pred = self.model(expanded, split='test')['pred_sec'].tolist()
            values.extend(value if math.isfinite(value) else None for value in pred)
        return values

    def explain(self, route, network, timestamp, curve_timestamps=None, *, compact=False):
        if route is not self.last_route:
            self.last_prepared = self._prepare(route)
            self.last_map_attention = self.model.map_encoder.encoded = None
            self.last_route = route
        data, reason = self.last_prepared
        if data is None:
            return None, reason
        batch, total, distances, tile_keys, border = data
        batch['shared_features'] = self._departures(total, [timestamp])
        output, attention, balance = self._predict_details(batch, compact=compact)
        base = float(output['pred_sec'].item())
        seconds = output['segment_seconds'][0].detach().tolist()
        if not math.isfinite(base) or not all(math.isfinite(value) for value in seconds):
            return None, 'unavailable'
        pool = attention['pool'].tolist()
        route_xyz = np.asarray(route.coords)
        offsets = np.asarray(route.offsets_m)
        points = np.column_stack([np.interp(distances, offsets, dim) for dim in route_xyz.T])
        pieces = []
        for i, (start, end) in enumerate(zip(distances[:-1], distances[1:]), 1):
            lo, hi = np.searchsorted(offsets, start, side='right'), np.searchsorted(offsets, end, side='left')
            line = np.vstack((points[i - 1], route_xyz[lo:hi], points[i]))
            weight = pool[i + 2] + (pool[2] if i == 1 else 0)
            pieces.append(dict(coords=line[:, ::-1].tolist(), seconds=seconds[i], speed_kmh=3.6 * (end - start) / max(seconds[i], 1e-8),
                               tile=tile_keys[i], pool_attention=weight))
        by_tile = {}
        for tile, weight in zip(tile_keys, attention['map'][1:].tolist()):
            by_tile[tile] = by_tile.get(tile, 0) + weight
        result = dict(base=base, zoom=self.zoom, pieces=pieces,
                      pool=dict(trip=pool[0], route=pool[1], steps=sum(pool[2:])),
                      tiles=[dict(tile=tile, attention=weight) for tile, weight in by_tile.items()],
                      curve=self._curve(batch, total, curve_timestamps) if curve_timestamps else None)
        if not compact:
            result.update(neighbors=self._neighbor_lines(network, border),
                          gate=float(attention['gate'].sigmoid().item()), sum_seconds=float(sum(seconds)),
                          balance=dict(route=balance[0], map=balance[1]) if balance else None)
        return result, None

    @staticmethod
    @lru_cache(maxsize=3)
    def _road_rows(network):
        rows = {}
        for index, osmid in enumerate(network.osmids):
            rows.setdefault(osmid, []).append(index)
        return rows

    def _neighbor_lines(self, network, borders):
        rows = self._road_rows(network)
        return [network.coords[network.offsets[index]:network.offsets[index + 1], ::-1].tolist()
                for osmid in sorted(borders) for index in rows.get(osmid, ())]
