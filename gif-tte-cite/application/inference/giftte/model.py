"""Fusion on top of the EXACT SubGNN supplied by the user.

The implementation deliberately does not import/replace any SG_MPN, anchor
sampler, node embeddings, or connected-component logic.  Its only graph API
is SubGNN.encode_subgraph() and SubGNN.out_dim.

Token sequence: [TRIP] [ROUTE=SubGNN output] [STEP_1 ... STEP_L].
A Transformer mixes original SubGNN graph output with ordered visual + trip
geometry tokens BEFORE the ETA head.  No late pooling, no fake SubGNN windows.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

CHANNELS = ('N_I', 'N_B', 'S_I', 'S_B', 'P_I', 'P_B')


class _CpuAnchorLookup:
    """Index a CPU anchor table with a CUDA batch index, then transfer the slice.

    The supplied SubGNN intentionally stores all precomputed per-subgraph anchor
    tables on CPU, while its trainable component tables live with the model on
    CUDA.  Both paths receive the same ``subgraph_idx``.  This adapter preserves
    that original storage policy without changing any SubGNN source file.
    """

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __getitem__(self, index):
        target_device = index.device if isinstance(index, torch.Tensor) else None
        if isinstance(index, torch.Tensor) and index.device.type != 'cpu':
            index = index.detach().cpu()
        selected = self.tensor[index]
        if target_device is not None and target_device.type != 'cpu':
            selected = selected.to(target_device, non_blocking=True)
        return selected


def _adapt_subgnn_anchor_tables(subgnn: nn.Module, device: torch.device) -> None:
    """Install lightweight lookups around CPU tables created by SubGNN."""
    for attribute in ('anchors_neigh_int', 'anchors_neigh_border', 'anchors_pos_int'):
        table = getattr(subgnn, attribute, None)
        if table is None:
            continue
        for layers in table.values():
            for layer, value in list(layers.items()):
                if isinstance(value, torch.Tensor) and value.device.type == 'cpu':
                    layers[layer] = _CpuAnchorLookup(value)

    # External position and structure anchors are global/small rather than
    # per-subgraph tables, so keeping them on the active device is inexpensive.
    position_external = getattr(subgnn, 'anchors_pos_ext', None)
    if position_external is not None:
        for layer, value in list(position_external.items()):
            if isinstance(value, torch.Tensor) and value.device != device:
                position_external[layer] = value.to(device)
    structure = getattr(subgnn, 'anchors_structure', None)
    if structure is not None:
        for layer, values in list(structure.items()):
            structure[layer] = tuple(
                value.to(device) if isinstance(value, torch.Tensor) else value
                for value in values)


def position_encoding(length: int, d_model: int, device: torch.device,
                      dtype: torch.dtype = torch.float32) -> torch.Tensor:
    positions = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    freq = torch.exp(torch.arange(0, d_model, 2, device=device, dtype=torch.float32) *
                     (-math.log(10000.0) / d_model))
    angles = positions * freq
    enc = torch.zeros(length, d_model, device=device, dtype=torch.float32)
    enc[:, 0::2] = angles.sin()
    enc[:, 1::2] = angles.cos()[:, :enc[:, 1::2].shape[1]]
    return enc.to(dtype=dtype)


class GIFTTEExactSubGNN(nn.Module):
    """Original SubGNN untouched; fuse its outputs with RegNet trajectory.

    Input dictionary:
      graph: exact original giftte_collate() graph batch
      seq: B,L,D_img  (frozen RegNet features, ordered by trip point)
      step_features: B,L,D_step
      trip_features: B,D_trip
      lengths: B
    """
    def __init__(self, subgnn: nn.Module, visual_dim: int, trip_dim: int = 11,
                 step_dim: int = 6, d_model: int = 256, nhead: int = 8,
                 layers: int = 3, dropout: float = 0.1, step_loss_weight: float = 0.1,
                 freeze_subgnn: bool = False, max_len: int = 192,
                 readout: str = 'route', condition: str = 'none', head: str = 'direct',
                 loss: str = 'mse_log', huber_delta: float = 0.5, sec_weight: float = 0.0,
                 road_attr_dim: int = 0, num_roads: int = 0, road_emb_dim: int = 0,
                 use_coords: bool = False, time_emb: bool = False, step_rnn: bool = False,
                 modality_dropout: float = 0.0, ffn_mult: int = 4,
                 fusion: str = 'early', step_pos: bool = False,
                 use_graph: bool = True, use_map: bool = True,
                 duplicated_road_length: tuple[int, int] | None = None,
                 strict_modalities: bool = False, visual_route_geometry: bool = False):
        """Все опции после max_len по умолчанию дают исходную архитектуру v3.

        use_graph=False / use_map=False — абляции «только изображения» / «только граф»:
        выход выключенной ветки заменяется нулями, её веса заморожены (не учатся, не входят
        в число обучаемых параметров). Остальная модель (поездка, шаги, атрибуты дорог,
        приоры, голова) не меняется. При True/True путь вычислений прежний (AR3).
        """
        super().__init__()
        if not hasattr(subgnn, 'encode_subgraph') or not hasattr(subgnn, 'out_dim'):
            raise TypeError('Required: exact supplied SubGNN with encode_subgraph() and out_dim')
        if d_model % nhead:
            raise ValueError('d_model must be divisible by nhead')
        self.subgnn = subgnn
        self.freeze_subgnn = bool(freeze_subgnn)
        if freeze_subgnn:
            for p in self.subgnn.parameters(): p.requires_grad_(False)
        self.readout = readout
        self.condition = condition
        self.head_kind = head
        self.loss_kind = loss
        self.huber_delta = float(huber_delta)
        self.sec_weight = float(sec_weight)
        self.modality_dropout = float(modality_dropout)
        if fusion not in ('early', 'tokens', 'intermediate', 'late'):
            raise ValueError(fusion)
        self.fusion = fusion
        self.step_pos = bool(step_pos)
        self.strict_modalities = strict_modalities
        self.visual_route_geometry = visual_route_geometry
        self.route_summary_dim = 4 if visual_route_geometry else 6
        if strict_modalities and (fusion != 'late' or trip_dim != 5 + self.route_summary_dim):
            raise ValueError('Strict modalities requires OLD late fusion and the routed trip schema')
        if visual_route_geometry and (not strict_modalities or use_coords or step_pos):
            raise ValueError('Map geometry requires strict routing without graph GPS or step positions')
        self.duplicated_road_length = duplicated_road_length
        if duplicated_road_length is not None:
            step_dim -= 1
        self.route_proj = nn.Sequential(nn.Linear(subgnn.out_dim, d_model), nn.LayerNorm(d_model))
        self.visual_proj = nn.Sequential(nn.Linear(visual_dim, d_model), nn.GELU(),
                                         nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
        extra = 0
        self.road_attr_proj = None
        if road_attr_dim:
            self.road_attr_proj = nn.Sequential(nn.Linear(road_attr_dim, 32), nn.GELU())
            extra += 32
        self.road_embedding = None
        if road_emb_dim:
            self.road_embedding = nn.Embedding(num_roads, road_emb_dim)
            nn.init.normal_(self.road_embedding.weight, std=0.02)
            extra += road_emb_dim
        self.use_coords = bool(use_coords)
        if use_coords:
            extra += 2
        if step_pos:
            extra += 3
        # early: карта входит в токен шага; иначе шаг строится без карты.
        map_in = d_model if fusion == 'early' else 0
        self.step_proj = nn.Sequential(nn.Linear(map_in + step_dim + extra, d_model),
                                      nn.GELU(), nn.LayerNorm(d_model))
        self.step_rnn = (nn.GRU(d_model, d_model // 2, batch_first=True, bidirectional=True)
                         if step_rnn else None)
        self.trip_proj = nn.Sequential(nn.Linear(trip_dim, d_model), nn.GELU(),
                                      nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
        self.time_embedding = nn.Embedding(168, d_model) if time_emb else None
        self.type_embedding = nn.Embedding(4, d_model)
        if condition == 'film':
            self.film = nn.Linear(2 * d_model, 2 * d_model)
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        elif condition != 'none':
            raise ValueError(condition)
        if readout == 'cls':
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.cls_token, std=.02)
        elif readout in ('route_trip', 'route_mean'):
            self.readout_proj = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU())
        elif readout == 'attn':
            self.pool_query = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.pool_query, std=.02)
            self.pool_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        elif readout != 'route':
            raise ValueError(readout)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                        dim_feedforward=int(ffn_mult)*d_model, dropout=dropout, batch_first=True,
                        activation='gelu', norm_first=True)
        if fusion == 'intermediate':
            decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead,
                            dim_feedforward=int(ffn_mult)*d_model, dropout=dropout, batch_first=True,
                            activation='gelu', norm_first=True)
            self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=layers)
        else:
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=layers,
                                                   enable_nested_tensor=False)
        if fusion == 'late':
            map_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                        dim_feedforward=int(ffn_mult)*d_model, dropout=dropout, batch_first=True,
                        activation='gelu', norm_first=True)
            self.map_encoder = nn.TransformerEncoder(map_layer, num_layers=max(1, layers - 1),
                                                     enable_nested_tensor=False)
            self.map_cls = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.map_cls, std=.02)
            self.map_norm = nn.LayerNorm(d_model)
            self.late_proj = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model//2), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(d_model//2, 1))
        self.step_head = nn.Sequential(nn.Linear(d_model, d_model//4), nn.GELU(),
                                       nn.Linear(d_model//4, 1))
        if head == 'blend':
            self.blend_gate = nn.Linear(d_model, 1)
        elif head not in ('direct', 'speed', 'sum'):
            raise ValueError(head)
        self.step_loss_weight = float(step_loss_weight)
        self.register_buffer(
            'position_table',
            position_encoding(int(max_len), d_model, torch.device('cpu')),
            persistent=False,
        )
        self.register_buffer('road_attr_table', None, persistent=False)
        self.register_buffer('coord_mean', torch.zeros(2), persistent=False)
        self.register_buffer('coord_std', torch.ones(2), persistent=False)
        self.register_buffer('speed_bias', torch.zeros(()), persistent=False)
        self.register_buffer('sec_scale', torch.ones(()), persistent=False)
        self.base_col = 0  # колонка trip_features с базовым лог-временем для speed/blend
        self.use_graph, self.use_map = bool(use_graph), bool(use_map)
        if not (self.use_graph or self.use_map):
            raise ValueError('use_graph и use_map не могут быть выключены одновременно')
        if not self.use_map and fusion != 'late':
            raise ValueError('use_map=False реализован только для fusion="late"')
        if not self.use_graph:
            for p in list(self.subgnn.parameters()) + list(self.route_proj.parameters()):
                p.requires_grad_(False)
            if self.strict_modalities:
                for module in (self.step_proj, self.step_rnn, self.road_attr_proj, self.road_embedding):
                    if module is not None:
                        module.requires_grad_(False)
        if not self.use_map:
            for m in (self.visual_proj, self.map_encoder, self.map_norm):
                for p in m.parameters():
                    p.requires_grad_(False)
            self.map_cls.requires_grad_(False)
        elif self.visual_route_geometry:
            self.visual_step_proj = nn.Linear(4, d_model)
            self.visual_turn_proj = nn.Linear(2, d_model)
            for projection in (self.visual_step_proj, self.visual_turn_proj):
                nn.init.zeros_(projection.weight)
                nn.init.zeros_(projection.bias)

    def set_tables(self, road_attr=None, coord_mean=None, coord_std=None,
                   speed_bias=None, sec_scale=None, base_col=None):
        """Постоянные города: не зависят от val/test, считаются по train."""
        device = self.position_table.device
        if road_attr is not None:
            self.road_attr_table = torch.as_tensor(road_attr, dtype=torch.float32, device=device)
            if self.duplicated_road_length is not None and not self.use_graph:
                # Keep the segment length available only with the graph modality.
                _, attr_col = self.duplicated_road_length
                self.road_attr_table = self.road_attr_table.clone()
                self.road_attr_table[:, attr_col] = 0
        if coord_mean is not None:
            self.coord_mean = torch.as_tensor(coord_mean, dtype=torch.float32, device=device)
            self.coord_std = torch.as_tensor(coord_std, dtype=torch.float32, device=device)
        if speed_bias is not None:
            self.speed_bias = torch.as_tensor(speed_bias, dtype=torch.float32, device=device)
        if sec_scale is not None:
            self.sec_scale = torch.as_tensor(sec_scale, dtype=torch.float32, device=device)
        if base_col is not None:
            self.base_col = int(base_col)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_subgnn: self.subgnn.eval()
        return self

    def graph_embedding(self, batch, split: str):
        gb = batch['graph']
        device = next(self.subgnn.parameters()).device
        _adapt_subgnn_anchor_tables(self.subgnn, device)
        from .anchor_sims import push_batch_anchors
        push_batch_anchors(self.subgnn, split, gb['NP_sim'])
        channel_tables = {}
        for name in CHANNELS:
            attr = f'{split}_{name}_cc_embed'
            if not hasattr(self.subgnn, attr):
                raise RuntimeError(f'SubGNN missing {attr}: call prepare_data(), and '
                                   'prepare_test_data() before testing; do not call '
                                   'prepare_test_data() before training is complete.')
            tensor = getattr(self.subgnn, attr)
            channel_tables[name] = tensor.to(device) if tensor is not None else None
        kwargs = dict(dataset_type=split,
            N_I_cc_embed=channel_tables['N_I'], N_B_cc_embed=channel_tables['N_B'],
            S_I_cc_embed=channel_tables['S_I'], S_B_cc_embed=channel_tables['S_B'],
            P_I_cc_embed=channel_tables['P_I'], P_B_cc_embed=channel_tables['P_B'],
            subgraph_ids=gb['subgraph_ids'], cc_ids=gb['cc_ids'],
            subgraph_idx=gb['subgraph_idx'], NP_sim=gb['NP_sim'],
            I_S_sim=gb.get('I_S_sim'), B_S_sim=gb.get('B_S_sim'))
        if self.freeze_subgnn:
            with torch.no_grad(): return self.subgnn.encode_subgraph(**kwargs)
        return self.subgnn.encode_subgraph(**kwargs)

    def _hour_of_week(self, calendar):
        tau = 2 * math.pi
        hour = torch.remainder(torch.atan2(calendar[:, 0], calendar[:, 1]), tau) / tau * 24
        day = torch.remainder(torch.atan2(calendar[:, 2], calendar[:, 3]), tau) / tau * 7
        return (day.round().long() % 7) * 24 + hour.floor().long().clamp(0, 23)

    def forward(self, batch, split='train'):
        visual = batch.get('seq')
        if visual is not None and not torch.is_autocast_enabled():
            visual = visual.float()
        if self.strict_modalities:
            shared = batch['shared_features']
            graph_inputs = batch['graph'] if self.use_graph else None
            B, L = shared.size(0), batch['sequence_size']
            route_summary = (graph_inputs['route_summary'] if self.use_graph else
                             shared.new_zeros(B, self.route_summary_dim))
            # Reassemble at the OLD fusion point, with each raw feature read from its owner.
            trip_features = torch.cat((shared[:, :1], route_summary, shared[:, 1:]), dim=-1)
        else:
            B, L, _ = visual.shape
            graph_inputs = batch
            trip_features = batch['trip_features']
        lengths = batch['lengths'].view(-1).long().clamp(min=1, max=L)
        step_mask = torch.arange(L, device=lengths.device)[None, :] < lengths[:, None]
        route = self.route_proj(self.graph_embedding(batch, split)) if self.use_graph else None
        trip = self.trip_proj(trip_features)
        if route is None:  # только изображения: SubGNN не вызывается, вместо эмбеддинга маршрута нули
            route = torch.zeros(B, trip.size(-1), device=trip.device, dtype=trip.dtype)
        if self.time_embedding is not None:
            calendar = shared[:, 1:5] if self.strict_modalities else trip_features[:, 7:11]
            trip = trip + self.time_embedding(self._hour_of_week(calendar)).to(trip.dtype)
        # только граф: тайлы не кодируются, нули нужны лишь как образец dtype/устройства
        image = self.visual_proj(visual) if self.use_map else torch.zeros_like(trip[:, None, :1])
        map_summary = None
        if self.use_map and self.visual_route_geometry:
            image = image + self.visual_step_proj(batch['visual_steps']).to(image.dtype)
            map_summary = self.visual_turn_proj(batch['visual_turns'])[:, None, :]
        if self.training and self.modality_dropout > 0:
            # Случайно выключаем карту или граф у всей поездки: ветки не должны
            # подменять друг друга, и один источник не забивает остальные.
            keep_map = (torch.rand(B, 1, 1, device=image.device) >= self.modality_dropout)
            keep_route = (torch.rand(B, 1, device=image.device) >= self.modality_dropout)
            image = image * keep_map.to(image.dtype)
            if map_summary is not None:
                map_summary = map_summary * keep_map.to(map_summary.dtype)
            route = route * keep_route.to(route.dtype)
        if graph_inputs is None:
            steps = image.new_zeros(B, L, trip.size(-1))
        else:
            raw_steps = graph_inputs['step_features']
            if self.strict_modalities and not self.visual_route_geometry:
                total = shared[:, :1].double().expm1()
                scale = torch.where(total > 0, total, torch.ones_like(total))
                log_step = (graph_inputs['step_fraction'] * scale).log1p().to(raw_steps.dtype)
                raw_steps = torch.cat((log_step[..., None], raw_steps), dim=-1)
            step_features = raw_steps
            if self.duplicated_road_length is not None:
                step_col, _ = self.duplicated_road_length
                step_features = torch.cat((step_features[..., :step_col],
                                           step_features[..., step_col + 1:]), dim=-1)
            parts = ([image] if self.fusion == 'early' else []) + [step_features.to(image.dtype)]
            if self.road_attr_proj is not None:
                parts.append(self.road_attr_proj(self.road_attr_table[graph_inputs['road_ids']].to(image.dtype)))
            if self.road_embedding is not None:
                parts.append(self.road_embedding(graph_inputs['road_ids']).to(image.dtype))
            if self.use_coords:
                parts.append(((graph_inputs['coords'] - self.coord_mean) / self.coord_std
                              * step_mask[..., None]).to(image.dtype))
            if self.step_pos:
                seg = torch.expm1(raw_steps[..., 0].float()).clamp_min(0) * step_mask
                cum = seg.cumsum(-1)
                total = cum[:, -1:].clamp_min(1.0)
                frac = cum / total
                parts.append(torch.stack([frac, 1 - frac, torch.log1p(cum) / 10], -1).mul(
                    step_mask[..., None]).to(image.dtype))
            steps = self.step_proj(torch.cat(parts, dim=-1))
            if self.step_rnn is not None:
                packed = nn.utils.rnn.pack_padded_sequence(steps.float(), lengths.cpu(), batch_first=True,
                                                           enforce_sorted=False)
                output, _ = self.step_rnn(packed)
                output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True, total_length=L)
                steps = steps + output.to(steps.dtype)
        if self.condition == 'film':
            gamma, beta = self.film(torch.cat([route, trip], dim=-1)).chunk(2, dim=-1)
            steps = steps * (1 + gamma[:, None, :]) + beta[:, None, :]
        # dtype должен совпадать с autocast-выходом, иначе FP32 encoding повышает
        # всю последовательность обратно до FP32 перед Transformer.
        if L <= self.position_table.size(0):
            pos = self.position_table[:L].to(device=steps.device, dtype=steps.dtype)
        else:
            pos = position_encoding(L, steps.size(-1), steps.device, steps.dtype)
        steps = steps + pos[None, :, :]
        map_tokens = None
        if self.fusion != 'early' and self.use_map:
            map_tokens = image + pos[None, :, :] + self.type_embedding.weight[3]
        trip = trip + self.type_embedding.weight[0]
        route = route + self.type_embedding.weight[1]
        steps = steps + self.type_embedding.weight[2]
        tokens = [trip[:, None, :], route[:, None, :], steps]
        prefix = 2
        if self.readout == 'cls':
            tokens.insert(0, self.cls_token.expand(B, -1, -1).to(steps.dtype))
            prefix = 3
        if self.fusion == 'tokens':
            tokens.append(map_tokens)
        x = torch.cat(tokens, dim=1)
        mask = torch.cat([torch.ones(B, prefix, device=x.device, dtype=torch.bool), step_mask]
                         + ([step_mask] if self.fusion == 'tokens' else []), dim=1)
        if self.fusion == 'intermediate':
            # Промежуточное слияние: в каждом слое шаги смотрят на токены карты.
            encoded = self.norm(self.transformer(x, map_tokens, tgt_key_padding_mask=~mask,
                                                 memory_key_padding_mask=~step_mask))
        else:
            encoded = self.norm(self.transformer(x, src_key_padding_mask=~mask))
        step_tokens = encoded[:, prefix:prefix + L]
        route_out = encoded[:, prefix - 1]
        if self.readout == 'route':
            pooled = route_out
        elif self.readout == 'cls':
            pooled = encoded[:, 0]
        elif self.readout == 'route_trip':
            pooled = self.readout_proj(torch.cat([route_out, encoded[:, prefix - 2]], dim=-1))
        elif self.readout == 'route_mean':
            weights = step_mask[..., None].to(step_tokens.dtype)
            mean = (step_tokens * weights).sum(1) / weights.sum(1)
            pooled = self.readout_proj(torch.cat([route_out, mean], dim=-1))
        else:
            query = self.pool_query.expand(B, -1, -1).to(encoded.dtype)
            pooled = self.pool_attn(query, encoded, encoded, key_padding_mask=~mask,
                                    need_weights=False)[0].squeeze(1)
        if self.fusion == 'late':
            # Позднее слияние: карта кодируется отдельно и встречается с графом только здесь.
            if self.use_map:
                cls = self.map_cls.expand(B, -1, -1).to(map_tokens.dtype)
                if map_summary is not None:
                    cls = cls + map_summary.to(cls.dtype)
                m = torch.cat([cls, map_tokens], dim=1)
                m_mask = torch.cat([torch.ones(B, 1, device=m.device, dtype=torch.bool), step_mask], dim=1)
                map_pooled = self.map_norm(self.map_encoder(m, src_key_padding_mask=~m_mask))[:, 0]
            else:  # только граф: вместо выхода ветки карты нули, голова та же
                map_pooled = torch.zeros_like(pooled)
            pooled = self.late_proj(torch.cat([pooled, map_pooled.to(pooled.dtype)], dim=-1))
        interval_sec = F.softplus(self.step_head(step_tokens).squeeze(-1))
        intervals = step_mask.clone()
        intervals[:, 0] = False
        interval_sec = interval_sec * intervals
        direct = self.head(pooled).squeeze(-1)
        if self.head_kind == 'direct':
            log_time = direct
        else:
            log_speed_free = (trip_features[:, self.base_col] + self.speed_bias + direct.float())
            summed = torch.log1p(interval_sec.float().sum(dim=-1))
            if self.head_kind == 'speed':
                log_time = log_speed_free
            elif self.head_kind == 'sum':
                log_time = summed
            else:
                gate = torch.sigmoid(self.blend_gate(pooled)).squeeze(-1).float()
                log_time = gate * log_speed_free + (1 - gate) * summed
        return {'pred_log': log_time,
                'pred_sec': torch.expm1(log_time.float().clamp(0, getattr(self, 'max_log', 10.2))),
                'segment_seconds': interval_sec, 'sum_seconds': interval_sec.sum(dim=-1),
                'step_mask': intervals}

    def compute_loss(self, batch, output):
        target = batch['y_sec'].view(-1).float()
        # Редукции loss оставляем в FP32 даже при AMP.
        pred_log = output['pred_log'].float()
        target_log = torch.log1p(target)
        if self.loss_kind == 'mse_log':
            loss = F.mse_loss(pred_log, target_log)
        elif self.loss_kind == 'huber_log':
            loss = F.huber_loss(pred_log, target_log, delta=self.huber_delta)
        elif self.loss_kind == 'l1_log':
            loss = F.l1_loss(pred_log, target_log)
        else:
            raise ValueError(self.loss_kind)
        if self.sec_weight:
            pred_s = torch.expm1(pred_log.clamp(0, getattr(self, 'max_log', 10.2))) / self.sec_scale
            if getattr(self, 'sec_loss', 'smooth_l1') == 'mse':
                # условное среднее в секундах: давит на RMSE длинных поездок
                loss = loss + self.sec_weight * F.mse_loss(pred_s, target / self.sec_scale)
            else:
                loss = loss + self.sec_weight * F.smooth_l1_loss(pred_s, target / self.sec_scale)
        if self.step_loss_weight:
            mask = output['step_mask']
            # Intervals are labels only; they are never used as inputs.
            step_target = batch['delta_sec'][mask]
            if step_target.numel():
                loss = loss + self.step_loss_weight * F.smooth_l1_loss(
                    torch.log1p(output['segment_seconds'][mask].float()),
                    torch.log1p(step_target))
        return loss
