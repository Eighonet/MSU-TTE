import argparse
import gzip
import json
import os
import time
from collections import OrderedDict
from datetime import datetime, timedelta
from functools import cached_property
from pathlib import Path
from threading import Lock
from zoneinfo import ZoneInfo

import networkx as nx
from flask import Flask, Response, jsonify, render_template, request

if __package__:
    from .mbtiles import MBTiles
    from .roads import GeoJSONNetwork, RouteError
    from .utils import LegacyNetwork
else:
    from mbtiles import MBTiles
    from roads import GeoJSONNetwork, RouteError
    from utils import LegacyNetwork


APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
CITIES = {'abakan': ('Abakan', (91.4401772, 53.7149157)),
          'omsk': ('Omsk', (73.3698403, 54.9867855)),
          'beijing': ('Beijing', (116.391907, 39.920269))}
TIMEZONES = {'abakan': 'Asia/Krasnoyarsk', 'omsk': 'Asia/Omsk', 'beijing': 'Asia/Shanghai'}
CURVE_STEP_MINUTES, CURVE_STEPS = 30, 48


class MapData:
    def __init__(self, lines):
        self.lines = lines

    @cached_property
    def json(self):
        return json.dumps(self.lines, separators=(',', ':')).encode()

    @cached_property
    def gzip(self):
        return gzip.compress(self.json, compresslevel=3)


class CityRoads:
    load_lock = Lock()

    def __init__(self, geojson=None, legacy=None):
        self.geojson = geojson
        self.legacy = legacy
        self.lock = Lock()

    @cached_property
    def _network(self):
        if self.geojson:
            with self.load_lock:
                return GeoJSONNetwork(self.geojson)
        return self.legacy

    def get(self):
        with self.lock:
            return self._network

    @cached_property
    def full_map(self):
        network = self.get()
        lines = network.map_lines() if self.geojson else network.lines
        return MapData(lines)

    @cached_property
    def bounds(self):
        network = self.get()
        if self.geojson:
            return network.bounds
        coordinates = [point for line in network.lines for point in line]
        if not coordinates:
            return None
        lng, lat = zip(*coordinates)
        return [min(lng), min(lat), max(lng), max(lat)]


def parse_bounds(value):
    try:
        west, south, east, north = map(float, value.split(','))
    except ValueError:
        raise RouteError('Enter bounds as west,south,east,north.') from None
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise RouteError('Map bounds are out of range.')
    return west, south, east, north


def coordinate(value):
    try:
        lat, lng = map(float, value.split(','))
    except (AttributeError, ValueError):
        raise RouteError('Enter coordinates as latitude,longitude.') from None
    if not (-90 <= lat <= 90 and -180 <= lng <= 180):
        raise RouteError('Coordinates are out of range.')
    return lng, lat


def create_app(abakan_geojson=None, omsk_geojson=None, data_dir=None, inference_dir=None,
               *, beijing_geojson=None, abakan_mbtiles=None, omsk_mbtiles=None, beijing_mbtiles=None,
               abakan_gct_weights=None, abakan_gct_dataset=None, gct_weights_dir=None, gct_datasets_dir=None,
               assets_dir=None, gif_weights_dir=None, gif_bundles_dir=None, gif_raster_dir=None,
               gif_regnet_weights=None):
    app = Flask(__name__)
    assets_dir = assets_dir or os.getenv('GIF_ASSETS_DIR')
    local_file = PROJECT_DIR / 'site.local.json'
    local_paths = {}
    if not assets_dir and local_file.is_file():
        local_paths = json.loads(local_file.read_text(encoding='utf-8-sig'))
    if not isinstance(local_paths, dict):
        raise ValueError(f'Expected an object of path settings in {local_file}.')

    def path_override(value, name):
        value = value or os.getenv(name)
        if value:
            return Path(value).expanduser()
        if local_value := local_paths.get(name):
            return PROJECT_DIR / Path(local_value).expanduser()
        return None

    assets = path_override(assets_dir, 'GIF_ASSETS_DIR') or PROJECT_DIR / 'assets'
    data_dir = Path(data_dir or os.getenv('GCT_DATA_DIR') or APP_DIR / 'data')
    inference_dir = Path(inference_dir or os.getenv('GCT_INFERENCE_DIR') or APP_DIR / 'inference_data')
    geojson_options = dict(abakan=abakan_geojson, omsk=omsk_geojson, beijing=beijing_geojson)
    mbtiles_options = dict(abakan=abakan_mbtiles, omsk=omsk_mbtiles, beijing=beijing_mbtiles)
    geojson_cities = set()
    networks = {}
    for city, (name, _) in CITIES.items():
        path = path_override(geojson_options[city], f'GCT_{city.upper()}_GEOJSON')
        default = assets / 'roads' / f'{name}_road_network.geojson'
        if path is None and default.is_file():
            path = default
        if path:
            if not path.is_file():
                raise FileNotFoundError(path)
            geojson_cities.add(city)
            networks[city] = CityRoads(geojson=path)
        elif city in ('abakan', 'omsk'):
            network = LegacyNetwork.load(city, data_dir, inference_dir)
            if network is not None:
                networks[city] = CityRoads(legacy=network)

    if not networks:
        raise ValueError(f'No road networks found. Add a city GeoJSON to {assets / "roads"} '
                         'or set a path with --abakan-geojson, --omsk-geojson or --beijing-geojson.')
    weights_dir = gct_weights_dir or os.getenv('GCT_WEIGHTS_DIR')
    datasets_dir = gct_datasets_dir or os.getenv('GCT_DATASETS_DIR')
    model_paths = {}
    if weights_dir or datasets_dir:
        if not (weights_dir and datasets_dir):
            raise ValueError('Укажите оба каталога: --gct-weights-dir и --gct-datasets-dir.')
        for city in networks:
            if city in geojson_cities:
                model_paths[city] = (Path(weights_dir) / f'gct_{city}.pth',
                                     Path(datasets_dir) / 'gct' / city / 'dataset.h5')
    abakan_gct_weights = abakan_gct_weights or os.getenv('GCT_ABAKAN_WEIGHTS')
    abakan_gct_dataset = abakan_gct_dataset or os.getenv('GCT_ABAKAN_DATASET')
    if abakan_gct_weights or abakan_gct_dataset:
        if not (abakan_gct_weights and abakan_gct_dataset and 'abakan' in geojson_cities):
            raise ValueError('Для GCT-TTE Raster укажите GeoJSON Abakanа, веса и dataset.h5.')
        model_paths['abakan'] = (Path(abakan_gct_weights), Path(abakan_gct_dataset))
    for files in model_paths.values():
        for file in files:
            if not file.is_file():
                raise FileNotFoundError(file)

    gif_weights = path_override(gif_weights_dir, 'GIF_WEIGHTS_DIR') or assets / 'weights'
    gif_bundles = path_override(gif_bundles_dir, 'GIF_BUNDLES_DIR') or assets / 'bundles'
    gif_rasters = path_override(gif_raster_dir, 'GIF_RASTER_DIR') or assets / 'rasters'
    regnet = path_override(gif_regnet_weights, 'GIF_REGNET_WEIGHTS') or assets / 'regnet_y_32gf-8db6d4b5.pth'
    if not regnet.is_file():
        regnet = None
    gif_paths = {}
    for city in networks:
        if city not in geojson_cities:
            continue
        bundle = gif_bundles / city
        checkpoint = gif_weights / f'{CITIES[city][0]}.pt'
        if bundle.is_dir() and checkpoint.is_file():
            raster = gif_rasters / f'{city}_new_r.mbtiles'
            gif_paths[city] = (checkpoint, bundle, raster if raster.is_file() else None, regnet)

    model_lock = Lock()
    active_model_key, active_model = None, None

    def use_model(city, network, action, gif=False):
        nonlocal active_model_key, active_model
        with model_lock:
            key = (city, gif)
            if active_model_key != key:
                active_model_key, active_model = None, None
                if gif:
                    if __package__:
                        from .inference.gif_eta import GifETA
                    else:
                        from inference.gif_eta import GifETA
                    model = GifETA(*gif_paths[city], city=city, timezone=TIMEZONES[city])
                else:
                    if __package__:
                        from .inference.raster_eta import RasterETA
                    else:
                        from inference.raster_eta import RasterETA
                    model = RasterETA(*model_paths[city], city=city)
                if not any(osmid in model.osmids for osmid in network.osmids):
                    raise ValueError('The GeoJSON has no road segments from the model graph.')
                active_model, active_model_key = model, key
            return action(active_model)

    def predict(city, network, route):
        return use_model(city, network, lambda model: model.predict(route))

    # /getdata/ and /explain/ plan the same route; keep a few so moving the time slider is cheap.
    route_cache, route_cache_lock = OrderedDict(), Lock()

    def planned_route(city, network, start, end):
        key = (city, start, end)
        with route_cache_lock:
            if key in route_cache:
                route_cache.move_to_end(key)
                return route_cache[key]
        route = network.plan_route(start, end)
        with route_cache_lock:
            route_cache[key] = route
            while len(route_cache) > 16:
                route_cache.popitem(last=False)
        return route
    tilesets = {}
    for city, override in mbtiles_options.items():
        path = path_override(override, f'GCT_{city.upper()}_MBTILES')
        default = assets / 'maps' / f'{city}.mbtiles'
        if path is None and city in networks and default.is_file():
            path = default
        if path:
            if city not in networks:
                raise ValueError(f'{CITIES[city][0]}: для подложки нужен дорожный граф.')
            tilesets[city] = MBTiles(path)

    @app.get('/')
    def index():
        return render_template('index.html', cities=[
            {'id': city, 'name': CITIES[city][0], 'center': CITIES[city][1],
             'tiles': tilesets[city].map_config() if city in tilesets else None,
             'explain': city in gif_paths, 'timezone': TIMEZONES[city],
             'compare': network.legacy is not None and network.legacy.examples is not None}
            for city, network in networks.items()
        ])

    @app.get('/roads/<city>.json')
    def roads(city):
        entry = networks.get(city.lower())
        if entry is None:
            return jsonify(error='No road network loaded for this city.'), 404
        window = request.args.get('bbox')
        if window is None:
            data = entry.full_map
        else:
            try:
                bounds = parse_bounds(window)
            except RouteError as error:
                return jsonify(error=str(error)), 400
            network = entry.get()
            if entry.geojson:
                lines = network.map_lines(bounds, limit=12000)
            else:
                lines = network.lines
            data = MapData({'lines': lines, 'bounds': entry.bounds})
        use_gzip = request.accept_encodings['gzip'] > 0
        response = Response(data.gzip if use_gzip else data.json, mimetype='application/json')
        response.vary.add('Accept-Encoding')
        if use_gzip:
            response.headers['Content-Encoding'] = 'gzip'
        return response

    @app.get('/tiles/<city>/<int:zoom>/<int:x>/<int:y>')
    def tile(city, zoom, x, y):
        tileset = tilesets.get(city.lower())
        data = tileset.read(zoom, x, y) if tileset else None
        if not data:
            return Response(status=404)
        compressed = tileset.vector and data.startswith(b'\x1f\x8b')
        use_gzip = compressed and request.accept_encodings['gzip'] > 0
        if compressed and not use_gzip:
            data = gzip.decompress(data)
        response = Response(data, mimetype=tileset.mimetype)
        if compressed:
            response.vary.add('Accept-Encoding')
        if use_gzip:
            response.headers['Content-Encoding'] = 'gzip'
        response.cache_control.max_age = 3600
        return response

    @app.route('/getdata/', methods=['GET', 'POST'])
    def data_get():
        city = request.values.get('city', '').lower()
        entry = networks.get(city)
        if entry is None:
            return jsonify(error='No road network loaded for this city.'), 404
        estimate_reason = None
        model_tte, speed_tte, explanation = None, None, None
        forecast_pending = False
        sections = []
        try:
            start = coordinate(request.values.get('start_point'))
            end = coordinate(request.values.get('end_point'))
            network = entry.get()
            if isinstance(network, GeoJSONNetwork):
                route = planned_route(city, network, start, end)
                coords, distance = route.coords, route.distance_m
                seconds = speed_tte = route.speed_tte
                source = 'speed_limit'
                sections = [dict(coords=[[lat, lng] for lng, lat in coords[piece['start']:piece['end'] + 1]],
                                 seconds=piece['seconds'], speed_kmh=piece['speed_kmh'], name=piece['name'])
                            for piece in route.sections]
                if city in gif_paths and distance > 0:
                    forecast_pending = request.values.get('defer_model') == '1'
                    if not forecast_pending:
                        now = time.time()
                        moments = [now + step * CURVE_STEP_MINUTES * 60 for step in range(CURVE_STEPS + 1)]
                        try:
                            explanation, estimate_reason = use_model(
                                city, network, lambda model: model.explain(route, network, now, moments), gif=True)
                        except (OSError, ImportError, RuntimeError, ValueError, KeyError) as error:
                            app.logger.warning('GIF-TTE (%s): %s', city, error)
                            estimate_reason = 'missing_gif_inputs'
                        if explanation is not None:
                            explanation.update(now=now, step_minutes=CURVE_STEP_MINUTES)
                            seconds = model_tte = explanation['base']
                            source = 'gif_tte'
                elif city in model_paths and distance > 0:
                    model_tte, estimate_reason = predict(city, network, route)
                    if model_tte is not None:
                        if model_tte >= speed_tte:
                            seconds, source = model_tte, 'gct_tte'
                        else:
                            estimate_reason = 'model_below_speed_limit'
                elif gif_weights and distance > 0:
                    estimate_reason = 'missing_gif_inputs'
            else:
                coords, distance, seconds = network.route(start, end)
                model_tte = seconds
                source = 'gct_tte' if seconds is not None else None
        except RouteError as error:
            return jsonify(error=str(error)), 400
        except nx.NetworkXNoPath:
            return jsonify(error='No route connects the selected roads.'), 400
        return jsonify(sections=sections, explanation=explanation, coords=[{'lat': lat, 'lng': lng} for lng, lat in coords],
                       distance_m=distance, tte=seconds, estimate=source, estimate_reason=estimate_reason,
                       model_tte=model_tte, speed_tte=speed_tte, forecast_pending=forecast_pending)

    @app.get('/explain/')
    def explain():
        city = request.args.get('city', '').lower()
        entry = networks.get(city)
        if entry is None:
            return jsonify(error='No road network loaded for this city.'), 404
        if city not in gif_paths:
            return jsonify(error='GIF-TTE input data is unavailable for this city.'), 404
        try:
            start = coordinate(request.args.get('start_point'))
            end = coordinate(request.args.get('end_point'))
            try:
                offset_arg = request.args.get('offset')
                offset = int(offset_arg) if offset_arg is not None else 0
                anchor = float(request.args.get('anchor') or 0)
            except ValueError:
                raise RouteError('Departure offset and anchor must be numbers.') from None
            server_now = time.time()
            now = anchor if abs(anchor - server_now) <= 48 * 3600 else server_now
            weekday_arg = request.args.get('day')
            day_schedule = {}
            if weekday_arg is None:
                if not 0 <= offset <= CURVE_STEPS * CURVE_STEP_MINUTES:
                    raise RouteError('Choose a departure up to 24 hours ahead.')
                start_time, steps = now, CURVE_STEPS + 1
            else:
                local_now = datetime.fromtimestamp(now, ZoneInfo(TIMEZONES[city]))
                today = local_now.weekday()
                if weekday_arg == 'today':
                    weekday = today
                elif weekday_arg in '0123456' and len(weekday_arg) == 1:
                    weekday = int(weekday_arg)
                else:
                    raise RouteError('Choose a weekday from Monday through Sunday.')
                steps = CURVE_STEPS
                if offset_arg is None and weekday == today:
                    minute = local_now.hour * 60 + local_now.minute
                    offset = minute - minute % CURVE_STEP_MINUTES
                if not 0 <= offset < steps * CURVE_STEP_MINUTES:
                    raise RouteError('Choose a departure time within the selected day.')
                midnight = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
                start_time = (midnight + timedelta(days=(weekday - today) % 7)).timestamp()
                day_schedule = dict(day=weekday, day_start=start_time)
            network = entry.get()
            if not isinstance(network, GeoJSONNetwork):
                return jsonify(error='GIF-TTE requires a GeoJSON road network.'), 404
            route = planned_route(city, network, start, end)
            if route.distance_m <= 0:
                return jsonify(available=False, reason='unavailable')
            moments = None
            if request.args.get('curve') == '1':
                moments = [start_time + step * CURVE_STEP_MINUTES * 60 for step in range(steps)]
            timestamp = start_time + offset * 60
            options = {'compact': True} if request.args.get('compact') == '1' else {}
            result, reason = use_model(
                city, network, lambda model: model.explain(route, network, timestamp, moments, **options), gif=True)
        except RouteError as error:
            return jsonify(error=str(error)), 400
        except nx.NetworkXNoPath:
            return jsonify(error='No route connects the selected roads.'), 400
        except (OSError, ImportError, RuntimeError, ValueError, KeyError) as error:
            app.logger.warning('GIF-TTE (%s): %s', city, error)
            return jsonify(error='GIF-TTE forecast is unavailable.'), 503
        if result is None:
            return jsonify(available=False, reason=reason)
        return jsonify(available=True, offset=offset, now=now, step_minutes=CURVE_STEP_MINUTES,
                       speed_tte=route.speed_tte, distance_m=route.distance_m, **day_schedule, **result)

    @app.route('/predefined_data/', methods=['GET', 'POST'])
    def predefined_get():
        entry = networks.get(request.values.get('city', '').lower())
        network = entry.legacy if entry else None
        if network is not None and network.examples is not None:
            return jsonify(predefined_routes=network.sample_examples(3))
        return jsonify(error='No saved comparisons for this city.'), 404

    return app


def main():
    parser = argparse.ArgumentParser(description='GIF-TTE route explorer.')
    parser.add_argument('--assets-dir', type=Path, help='Asset root (default: assets/ next to run.cmd)')
    parser.add_argument('--abakan-geojson', type=Path, help='Дорожная сеть Abakanа в формате GeoJSON')
    parser.add_argument('--omsk-geojson', type=Path, help='Дорожная сеть Omskа в формате GeoJSON')
    parser.add_argument('--beijing-geojson', type=Path, help='Дорожная сеть Beijingа в формате GeoJSON')
    parser.add_argument('--abakan-mbtiles', type=Path, help='Подложка Abakanа в формате MBTiles')
    parser.add_argument('--omsk-mbtiles', type=Path, help='Подложка Omskа в формате MBTiles')
    parser.add_argument('--beijing-mbtiles', type=Path, help='Подложка Beijingа в формате MBTiles')
    parser.add_argument('--abakan-gct-weights', type=Path, help='Чекпойнт GCT-TTE Raster для Abakanа')
    parser.add_argument('--abakan-gct-dataset', type=Path, help='Обучающий dataset.h5 для чекпойнта GCT-TTE')
    parser.add_argument('--gct-weights-dir', type=Path, help='Каталог с весами gct_<город>.pth')
    parser.add_argument('--gct-datasets-dir', type=Path, help='Каталог с файлами gct/<город>/dataset.h5')
    parser.add_argument('--data-dir', type=Path, help='Каталог исходных графов GCT-TTE')
    parser.add_argument('--inference-dir', type=Path, help='Каталог признаков и весов GCT-TTE')
    parser.add_argument('--gif-weights-dir', type=Path, help='Directory with GIF-TTE city checkpoints')
    parser.add_argument('--gif-bundles-dir', type=Path, help='Directory with original GIF-TTE city bundles')
    parser.add_argument('--gif-raster-dir', type=Path, help='Directory with original <city>_new_r.mbtiles rasters')
    parser.add_argument('--gif-regnet-weights', type=Path, help='Local RegNet-Y-32GF IMAGENET1K_V2 weights')
    parser.add_argument('--host', default=os.getenv('GIF_WEB_HOST', '127.0.0.1'))
    parser.add_argument('--port', type=int, default=os.getenv('PORT', '5100'))
    args = parser.parse_args()
    try:
        app = create_app(args.abakan_geojson, args.omsk_geojson, args.data_dir, args.inference_dir,
                         beijing_geojson=args.beijing_geojson, abakan_mbtiles=args.abakan_mbtiles,
                         omsk_mbtiles=args.omsk_mbtiles, beijing_mbtiles=args.beijing_mbtiles,
                         abakan_gct_weights=args.abakan_gct_weights, abakan_gct_dataset=args.abakan_gct_dataset,
                         gct_weights_dir=args.gct_weights_dir, gct_datasets_dir=args.gct_datasets_dir,
                         assets_dir=args.assets_dir, gif_weights_dir=args.gif_weights_dir,
                         gif_bundles_dir=args.gif_bundles_dir, gif_raster_dir=args.gif_raster_dir,
                         gif_regnet_weights=args.gif_regnet_weights)
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as error:
        parser.exit(2, f'Could not start the application. {error}\n')
    app.run(host=args.host, port=args.port)


if __name__ == '__main__':
    main()
