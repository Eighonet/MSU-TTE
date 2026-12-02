"""Explain one GCT-TTE Raster prediction by ablating route elements.

The model reads a sequence: a leading sentinel, one entry per route patch centre
(a road-segment id for the graph branch and a tile id for the raster branch) and
trailing padding. Both branches already have a "nothing here" token, id -1, which
is exactly what the sentinel and the padding carry. Replacing an entry with it is
the neutral baseline used here.

Contribution of an element = prediction - prediction with the element replaced.
A positive value means the element makes the predicted trip longer. Values are
one-at-a-time effects, so neighbours that carry the same information can hide each
other and the values do not add up to the total.

This module has no torch dependency; the scoring itself lives in raster_eta.py.
"""

import math

import numpy as np

METRES_PER_DEGREE = 111_195
NULL_ID = -1
# Rows 0..3 of the variant matrix; per-position rows follow, three per position.
MODALITIES = ('no_graph', 'no_visual', 'no_both')
HEAD_ROWS = 1 + len(MODALITIES)


def build_variants(graph_seq, visual_seq, length):
    """Return (graphs, visuals) matrices, one row per model call.

    Sequences are the full model input: sentinel at 0, route at 1..length, padding after.
    Row 0 is the unchanged input, rows 1-3 switch a whole branch off (graph, raster, both),
    then for every route position there are three rows: graph, raster and both replaced.
    """
    graph = np.asarray(graph_seq, dtype=np.int64)
    visual = np.asarray(visual_seq, dtype=np.int64)
    if graph.ndim != 1 or graph.shape != visual.shape:
        raise ValueError('Последовательности графа и растра должны быть одной длины.')
    if not 0 < length < graph.size:
        raise ValueError('Длина маршрута вне входного окна модели.')
    rows = HEAD_ROWS + 3 * length
    graphs, visuals = np.tile(graph, (rows, 1)), np.tile(visual, (rows, 1))
    route = slice(1, length + 1)
    graphs[1, route] = graphs[3, route] = NULL_ID
    visuals[2, route] = visuals[3, route] = NULL_ID
    positions = np.arange(1, length + 1)
    first = HEAD_ROWS + 3 * np.arange(length)
    graphs[first, positions] = NULL_ID
    visuals[first + 1, positions] = NULL_ID
    graphs[first + 2, positions] = visuals[first + 2, positions] = NULL_ID
    return graphs, visuals


def summarize(scores, length):
    """Turn the scores of build_variants rows into base, branch ablations and per-position deltas."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (HEAD_ROWS + 3 * length,) or not np.isfinite(scores).all():
        raise ValueError('Модель вернула неполные или нечисловые оценки.')
    base = float(scores[0])
    per_position = base - scores[HEAD_ROWS:].reshape(length, 3)
    return {
        'base': base,
        'ablated': {name: float(scores[index]) for index, name in enumerate(MODALITIES, 1)},
        'graph': per_position[:, 0].tolist(),
        'visual': per_position[:, 1].tolist(),
        'both': per_position[:, 2].tolist(),
    }


def tile_position(lon, lat, zoom):
    """Slippy-map tile (x, y) containing the point and the point's position inside it, 0..1."""
    n = 2 ** zoom
    lat = max(-85.0511287798, min(85.0511287798, lat))
    fx = (lon + 180.0) / 360.0 * n
    fy = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    x, y = min(max(math.floor(fx), 0), n - 1), min(max(math.floor(fy), 0), n - 1)
    return x, y, min(max(fx - x, 0.0), 1.0), min(max(fy - y, 0.0), 1.0)


def _planar(points, lat0):
    scale = METRES_PER_DEGREE * np.array([math.cos(math.radians(lat0)), 1.0])
    return np.asarray(points, dtype=np.float64) * scale


def along_route(coords, centres):
    """Position of each patch centre along the route, in metres.

    coords: route vertices as (lng, lat). centres: (lng, lat, source_index) with source_index
    pointing at the vertex the centre belongs to. Returns (cumulative length at each vertex,
    non-decreasing along-route distance per centre).
    """
    points = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    xy = _planar(points, points[:, 1].mean())
    vectors = np.diff(xy, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    along = np.zeros(len(centres))
    if len(points) > 1:
        for index, (lng, lat, source) in enumerate(centres):
            target = _planar([(lng, lat)], points[:, 1].mean())[0]
            best = None
            # The centre sits on the segment that starts or ends at its source vertex.
            for k in (int(source) - 1, int(source)):
                if not 0 <= k < len(vectors):
                    continue
                square = float(vectors[k] @ vectors[k])
                t = 0.0 if square <= 1e-12 else float(np.clip((target - xy[k]) @ vectors[k] / square, 0.0, 1.0))
                distance = float(np.linalg.norm(xy[k] + t * vectors[k] - target))
                if best is None or distance < best[0]:
                    best = (distance, cumulative[k] + t * lengths[k])
            along[index] = best[1] if best else cumulative[min(max(int(source), 0), len(cumulative) - 1)]
    return cumulative, np.maximum.accumulate(along)


def split_route(coords, cumulative, along):
    """Cut the route into one contiguous piece per centre, split halfway between neighbours.

    Returns a list of [[lat, lng], ...] polylines (at least two points each).
    """
    points = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    total = float(cumulative[-1])
    cuts = np.r_[0.0, (along[:-1] + along[1:]) / 2, total]

    def point_at(distance):
        if len(points) == 1:
            return points[0]
        i = int(np.clip(np.searchsorted(cumulative, distance, side='right') - 1, 0, len(points) - 2))
        span = cumulative[i + 1] - cumulative[i]
        t = 0.0 if span <= 0 else float(np.clip((distance - cumulative[i]) / span, 0.0, 1.0))
        return points[i] + t * (points[i + 1] - points[i])

    pieces = []
    for begin, end in zip(cuts[:-1], cuts[1:]):
        lo = int(np.searchsorted(cumulative, begin, side='right'))
        hi = int(np.searchsorted(cumulative, end, side='left'))
        shape = [point_at(begin), *points[lo:hi], point_at(end)]
        pieces.append([[round(float(lat), 6), round(float(lng), 6)] for lng, lat in shape])
    return pieces
