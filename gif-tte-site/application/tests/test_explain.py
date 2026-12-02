"""Tests for route explanations. They need numpy, scipy, networkx and Flask, but not torch.

The model is replaced by a linear stand-in with known per-segment and per-tile weights, so
leave-one-out contributions must reproduce those weights exactly.

Run from the directory that contains `application`:  python -m unittest application.tests.test_explain
"""

import json
import math
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from application.inference import explain as ex


def install_torch_stubs():
    """raster_eta imports torch/h5py at module level; only the import has to succeed here."""
    torch = types.ModuleType('torch')
    torch.inference_mode = lambda: (lambda function: function)
    modules = {'torch': torch, 'h5py': types.ModuleType('h5py'),
               'torch.nn': types.ModuleType('torch.nn'),
               'torch.nn.functional': types.ModuleType('torch.nn.functional'),
               'torch_geometric': types.ModuleType('torch_geometric'),
               'torch_geometric.utils': types.ModuleType('torch_geometric.utils')}
    modules['torch.nn.functional'].linear = None
    modules['torch_geometric.utils'].to_torch_csr_tensor = None
    for name, module in modules.items():
        sys.modules.setdefault(name, module)


install_torch_stubs()
from application.inference.raster_eta import RasterETA  # noqa: E402

SEQ_LEN, ZOOM, PATCH = 64, 16, 150.0
GRAPH_WEIGHT = lambda i: 5 * math.sin(i + 1)        # noqa: E731
TILE_WEIGHT = lambda i: 3 * math.cos(i)             # noqa: E731


def stand_in_time(extra):
    return 40.0 * float(np.asarray(extra).reshape(-1)[0])


def stand_in_model(graph, visual, extra):
    seconds = 600.0 + stand_in_time(extra)
    seconds += sum(GRAPH_WEIGHT(i) for i in graph if i >= 0)
    seconds += sum(TILE_WEIGHT(i) for i in visual if i >= 0)
    return seconds


class Preparation:
    @staticmethod
    def original_route_centers(coords, patch_distance):
        points = np.asarray(coords, dtype=float)
        cumulative, _ = ex.along_route(points, [])
        step = patch_distance
        centres = []
        for distance in np.arange(0, cumulative[-1] + 1e-9, step):
            index = int(min(np.searchsorted(cumulative, distance, side='right') - 1, len(points) - 1))
            nxt = min(index + 1, len(points) - 1)
            span = cumulative[nxt] - cumulative[index]
            t = 0 if span <= 0 else (distance - cumulative[index]) / span
            lng, lat = points[index] + t * (points[nxt] - points[index])
            centres.append(SimpleNamespace(lon=float(lng), lat=float(lat), source_index=index))
        return centres

    @staticmethod
    def lonlat_to_xyz(lon, lat, zoom):
        x, y, _, _ = ex.tile_position(lon, lat, zoom)
        return zoom, x, y

    @staticmethod
    def derive_extra_features(timestamps):
        hour = (timestamps[0] % 86400) / 86400
        return np.array([[hour] + [0.0] * 9])


class Everything(dict):
    """A tile index that knows every tile."""
    def get(self, key, default=None):
        return abs(hash(key)) % 997


class StandIn(RasterETA):
    batch_bias = 0.0

    def _estimate(self, graph_ids, visual_ids, length, extras):
        return stand_in_model(graph_ids, visual_ids, extras)

    def _score_chunk(self, graphs, visuals, extras, length):
        return np.array([stand_in_model(g, v, e) for g, v, e in zip(graphs, visuals, extras)]) + self.batch_bias


def make_model(osmids):
    model = StandIn.__new__(StandIn)
    model.preparation, model.seq_len, model.zoom, model.patch_distance = Preparation, SEQ_LEN, ZOOM, PATCH
    model.osmids = {str(osmid): index for index, osmid in enumerate(osmids)}
    model.tiles = Everything()
    model.batch_ok = None
    return model


def straight_route(points=40, with_osmids=True):
    lng = np.linspace(91.40, 91.43, points)
    lat = np.linspace(53.70, 53.715, points)
    coords = list(zip(lng.tolist(), lat.tolist()))
    osmids = [str(index // 8) for index in range(points)]
    return SimpleNamespace(coords=coords, osmids=osmids, distance_m=1.0, speed_tte=300.0)


class VariantTests(unittest.TestCase):
    def test_rows_replace_exactly_one_thing(self):
        graph = [-1, 10, 11, 12, -1, -1]
        visual = [-1, 20, 21, 22, -1, -1]
        graphs, visuals = ex.build_variants(graph, visual, 3)
        self.assertEqual(graphs.shape, (4 + 9, 6))
        self.assertEqual(graphs[0].tolist(), graph)
        self.assertEqual(graphs[1].tolist(), [-1, -1, -1, -1, -1, -1])
        self.assertEqual(visuals[1].tolist(), visual)
        self.assertEqual(visuals[2].tolist(), [-1] * 6)
        self.assertEqual(graphs[2].tolist(), graph)
        self.assertEqual(graphs[4].tolist(), [-1, -1, 11, 12, -1, -1])      # graph, position 1
        self.assertEqual(visuals[4].tolist(), visual)
        self.assertEqual(visuals[8].tolist(), [-1, 20, -1, 22, -1, -1])     # raster, position 2
        self.assertEqual(graphs[8].tolist(), graph)
        self.assertEqual(graphs[12].tolist(), [-1, 10, 11, -1, -1, -1])     # both, position 3
        self.assertEqual(visuals[12].tolist(), [-1, 20, 21, -1, -1, -1])

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            ex.build_variants([-1, 1, 2], [-1, 1, 2], 3)
        with self.assertRaises(ValueError):
            ex.summarize([1.0, 2.0], 3)
        with self.assertRaises(ValueError):
            ex.summarize([float('nan')] * 13, 3)


class GeometryTests(unittest.TestCase):
    def test_pieces_tile_the_route(self):
        route = straight_route()
        centres = Preparation.original_route_centers(route.coords, PATCH)
        cumulative, along = ex.along_route(route.coords, [(c.lon, c.lat, c.source_index) for c in centres])
        self.assertTrue(np.all(np.diff(along) >= 0))
        pieces = ex.split_route(route.coords, cumulative, along)
        self.assertEqual(len(pieces), len(centres))
        self.assertTrue(all(len(piece) >= 2 for piece in pieces))
        # Neighbouring pieces share their end point and together cover the whole route.
        for left, right in zip(pieces[:-1], pieces[1:]):
            self.assertEqual(left[-1], right[0])
        self.assertEqual(pieces[0][0], [round(route.coords[0][1], 6), round(route.coords[0][0], 6)])
        self.assertEqual(pieces[-1][-1], [round(route.coords[-1][1], 6), round(route.coords[-1][0], 6)])
        length = sum(np.linalg.norm(ex._planar([(b[1], b[0])], 53.7)[0] - ex._planar([(a[1], a[0])], 53.7)[0])
                     for piece in pieces for a, b in zip(piece[:-1], piece[1:]))
        self.assertAlmostEqual(length, cumulative[-1], delta=1.0)

    def test_single_point_route(self):
        cumulative, along = ex.along_route([(91.4, 53.7)], [(91.4, 53.7, 0)])
        pieces = ex.split_route([(91.4, 53.7)], cumulative, along)
        self.assertEqual(pieces, [[[53.7, 91.4], [53.7, 91.4]]])

    def test_tile_position_matches_known_tile(self):
        x, y, fx, fy = ex.tile_position(0.0, 0.0, 1)
        self.assertEqual((x, y), (1, 1))
        self.assertAlmostEqual(fx, 0.0)
        self.assertAlmostEqual(fy, 0.0)
        # Greenwich observatory, zoom 10, is tile 511/340.
        self.assertEqual(ex.tile_position(-0.0014, 51.4779, 10)[:2], (511, 340))


class ExplainTests(unittest.TestCase):
    def setUp(self):
        self.route = straight_route()
        self.model = make_model(range(10))
        self.now = 1_767_000_000.0

    def run_explain(self, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            return self.model.explain(self.route, self.now, **kwargs)

    def test_contributions_recover_planted_weights(self):
        result, reason = self.run_explain()
        self.assertIsNone(reason)
        prepared, _ = self.model._prepare(self.route)
        _, graph_ids, visual_ids = prepared
        self.assertEqual(len(result['pieces']), len(graph_ids))
        for piece, g, v in zip(result['pieces'], graph_ids, visual_ids):
            self.assertAlmostEqual(piece['graph'], GRAPH_WEIGHT(g), places=3)
            self.assertAlmostEqual(piece['visual'], TILE_WEIGHT(v), places=3)
            self.assertAlmostEqual(piece['both'], GRAPH_WEIGHT(g) + TILE_WEIGHT(v), places=2)
        total_graph = sum(GRAPH_WEIGHT(g) for g in graph_ids)
        self.assertAlmostEqual(result['base'] - result['ablated']['no_graph'], total_graph, places=6)
        self.assertAlmostEqual(result['ablated']['no_both'], 600 + stand_in_time(Preparation.derive_extra_features([self.now])), places=6)

    def test_pieces_carry_tiles_and_geometry(self):
        result, _ = self.run_explain()
        for piece in result['pieces']:
            z, x, y = piece['tile']
            self.assertEqual(z, ZOOM)
            fx, fy = piece['frac']
            self.assertTrue(0 <= fx <= 1 and 0 <= fy <= 1)
            self.assertGreaterEqual(len(piece['coords']), 2)
        json.dumps(result)

    def test_curve_matches_single_predictions(self):
        moments = [self.now + step * 1800 for step in range(49)]
        result, _ = self.run_explain(curve_timestamps=moments)
        self.assertEqual(len(result['curve']), 49)
        prepared, _ = self.model._prepare(self.route)
        graph_seq, visual_seq = self.model._sequences(prepared[1], prepared[2])
        for moment, value in zip(moments, result['curve']):
            expected = self.model._estimate(graph_seq, visual_seq, len(prepared[0]), Preparation.derive_extra_features([moment]))
            self.assertAlmostEqual(value, expected, places=6)
        self.assertAlmostEqual(result['curve'][0], result['base'], places=6)
        self.assertGreater(max(result['curve']) - min(result['curve']), 1.0)

    def test_disagreeing_batch_falls_back_to_single_calls(self):
        self.model.batch_bias = 7.0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result, _ = self.model.explain(self.route, self.now)
        self.assertFalse(self.model.batch_ok)
        self.assertTrue(any('Батчевая' in str(item.message) for item in caught))
        prepared, _ = self.model._prepare(self.route)
        for piece, g in zip(result['pieces'], prepared[1]):
            self.assertAlmostEqual(piece['graph'], GRAPH_WEIGHT(g), places=3)

    def test_unavailable_reasons(self):
        long_route = straight_route(points=400)
        long_route.coords = list(zip(np.linspace(91.40, 91.60, 400).tolist(), np.linspace(53.70, 53.80, 400).tolist()))
        self.assertEqual(self.model.explain(long_route, self.now), (None, 'route_length'))
        self.route.osmids = [None] * len(self.route.osmids)
        self.assertEqual(self.model.explain(self.route, self.now), (None, 'missing_road'))


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        lng = np.linspace(91.40, 91.43, 30).tolist()
        lat = np.linspace(53.70, 53.715, 30).tolist()
        features = []
        for index, (a, b) in enumerate([(0, 15), (15, 29)]):
            features.append({'type': 'Feature', 'properties': {'unique_osmid': str(index), 'maxspeed': '40'},
                             'geometry': {'type': 'LineString', 'coordinates': list(zip(lng[a:b + 1], lat[a:b + 1]))}})
        (root / 'roads').mkdir()
        cls.geojson = root / 'roads' / 'Abakan_road_network.geojson'
        cls.geojson.write_text(json.dumps({'type': 'FeatureCollection', 'features': features}))
        (root / 'bundles' / 'abakan').mkdir(parents=True)
        (root / 'weights').mkdir()
        (root / 'weights' / 'Abakan.pt').write_bytes(b'')

        class FakeGifETA:
            osmids = {'0': 0, '1': 1}

            def __init__(self, *args, **kwargs):
                pass

            def explain(self, route, network, timestamp, moments=None, *, compact=False):
                coords = [[lat, lng] for lng, lat in route.coords]
                pieces = [dict(coords=coords[i:i + 2], seconds=10, tile=[16, 1, 1])
                          for i in range(len(coords) - 1)]
                return dict(base=timestamp % 604800, pieces=pieces, zoom=16,
                            curve=[t % 604800 for t in moments] if moments else None), None

        cls.module_name = 'application.inference.gif_eta'
        cls.original_module = sys.modules.get(cls.module_name)
        sys.modules[cls.module_name] = types.SimpleNamespace(GifETA=FakeGifETA)
        from application.app import create_app
        app = create_app(assets_dir=root)
        cls.client = app.test_client()
        cls.query = {'city': 'abakan', 'start_point': '53.7005,91.4005', 'end_point': '53.7145,91.4295'}

    @classmethod
    def tearDownClass(cls):
        if cls.original_module is None:
            sys.modules.pop(cls.module_name, None)
        else:
            sys.modules[cls.module_name] = cls.original_module
        cls.tmp.cleanup()

    def test_index_announces_explain_and_timezone(self):
        html = self.client.get('/').get_data(as_text=True)
        self.assertIn('"explain": true', html)
        self.assertIn('Asia/Krasnoyarsk', html)

    def test_explain_with_curve_then_slider_step(self):
        data = self.client.get('/getdata/', query_string=self.query).get_json()
        self.assertEqual(data['estimate'], 'gif_tte')
        self.assertEqual(len(data['explanation']['curve']), 49)
        self.assertNotIn('ablated', data['explanation'])
        first = self.client.get('/explain/', query_string={**self.query, 'curve': 1}).get_json()
        self.assertTrue(first['available'])
        self.assertEqual(len(first['curve']), 49)
        self.assertEqual(first['step_minutes'], 30)
        self.assertGreater(len(first['pieces']), 5)
        self.assertGreater(first['distance_m'], 1000)
        later = self.client.get('/explain/', query_string={**self.query, 'offset': 360, 'anchor': first['now']}).get_json()
        self.assertIsNone(later['curve'])
        self.assertEqual(later['now'], first['now'])
        self.assertAlmostEqual(later['base'], first['curve'][12], places=6)

    def test_bad_requests(self):
        for change in ({'offset': 'x'}, {'offset': -5}, {'offset': 5000}, {'start_point': 'oops'},
                       {'day': '7'}, {'day': 'today', 'offset': 1440}):
            response = self.client.get('/explain/', query_string={**self.query, **change})
            self.assertEqual(response.status_code, 400, change)
        self.assertEqual(self.client.get('/explain/', query_string={**self.query, 'city': 'omsk'}).status_code, 404)

    def test_route_can_return_before_model_forecast(self):
        response = self.client.post('/getdata/', data={**self.query, 'defer_model': '1'})
        self.assertEqual(response.status_code, 200)
        route = response.get_json()
        self.assertTrue(route['forecast_pending'])
        self.assertEqual(route['estimate'], 'speed_limit')
        self.assertIsNone(route['explanation'])
        self.assertGreater(len(route['coords']), 2)

    def test_weekday_uses_local_midnight_with_a_stable_anchor(self):
        from datetime import datetime, timedelta
        from zoneinfo import ZoneInfo

        zone = ZoneInfo('Asia/Krasnoyarsk')
        query = {**self.query, 'curve': 1, 'compact': 1}
        today = self.client.get('/explain/', query_string={**query, 'day': 'today'}).get_json()
        local_now = datetime.fromtimestamp(today['now'], zone)
        self.assertEqual(today['day'], local_now.weekday())
        self.assertEqual(today['offset'], local_now.hour * 60 + (local_now.minute // 30) * 30)
        self.assertAlmostEqual(today['base'], today['curve'][today['offset'] // 30])
        target_day = (today['day'] + 3) % 7
        target = self.client.get('/explain/', query_string={**query, 'day': target_day,
                                                          'anchor': today['now'], 'offset': 630}).get_json()
        midnight = datetime.fromtimestamp(target['day_start'], zone)
        self.assertEqual(midnight.date(), local_now.date() + timedelta(days=3))
        self.assertEqual((midnight.hour, midnight.minute, midnight.weekday()), (0, 0, target_day))
        self.assertEqual(len(target['curve']), 48)
        self.assertAlmostEqual(target['base'], target['curve'][21])


if __name__ == '__main__':
    unittest.main()
