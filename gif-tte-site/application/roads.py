import json
import math
from array import array
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


METRES_PER_DEGREE = 111_195
MAX_SNAP_METRES = 500


class RouteError(ValueError):
    pass


@dataclass
class Road:
    coords: list
    distances: np.ndarray
    speed: float
    forward: bool
    backward: bool
    osmid: str | None = None
    name: str | None = None
    highway: str | None = None
    default_speed: bool = False

    @property
    def length(self):
        return float(self.distances[-1])

    def point_at(self, offset):
        if offset <= 0:
            return self.coords[0]
        if offset >= self.length:
            return self.coords[-1]
        index = bisect_right(self.distances, offset) - 1
        fraction = (offset - self.distances[index]) / (self.distances[index + 1] - self.distances[index])
        start, end = self.coords[index:index + 2]
        return tuple(a + float(fraction) * (b - a) for a, b in zip(start, end))

    def section(self, start, end):
        if start > end:
            return self.section(end, start)[::-1]
        interior = self.coords[bisect_right(self.distances, start):bisect_left(self.distances, end)]
        return [self.point_at(start), *interior, self.point_at(end)]

    def endpoints(self, offset, departing):
        for position, allowed in ((0, self.backward if departing else self.forward),
                                  (self.length, self.forward if departing else self.backward)):
            if allowed or abs(position - offset) < 1e-6:
                yield self.point_at(position), position, abs(position - offset) / self.speed


@dataclass
class PlannedRoute:
    coords: list
    osmids: list
    distance_m: float
    speed_tte: float
    offsets_m: list = field(default_factory=list)
    sections: list = field(default_factory=list)


def road_speed(properties):
    speed = properties.get('maxspeed')
    if speed is not None:
        # Multiple limits can occur in OSM exports, e.g. "40;60".
        limits = []
        for limit in str(speed).lower().split(';'):
            limit = limit.strip()
            try:
                if limit.endswith('mph'):
                    value = float(limit[:-3]) * 1.609344
                else:
                    value = float(limit.removesuffix('km/h'))
            except ValueError:
                continue
            if math.isfinite(value) and value > 0:
                limits.append(value)
        if limits:
            return min(limits) / 3.6, False
    return 40 / 3.6, True


def geojson_features(source):
    """Stream the top-level feature array, retaining at most a few input chunks."""
    decoder = json.JSONDecoder()
    buffer, position = '', 0

    def refill():
        nonlocal buffer, position
        chunk = source.read(262144)
        buffer, position = buffer[position:] + chunk, 0
        return bool(chunk)

    def peek():
        nonlocal position
        while True:
            while position < len(buffer) and buffer[position].isspace():
                position += 1
            if position < len(buffer):
                return buffer[position]
            if not refill():
                return ''

    def take(character):
        nonlocal position
        if peek() != character:
            raise ValueError('Invalid GeoJSON structure.')
        position += 1

    def value():
        nonlocal position
        peek()
        while True:
            try:
                result, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:
                if refill():
                    continue
                raise
            if end < len(buffer) or not refill():
                position = end if end < len(buffer) else len(buffer)
                return result

    take('{')
    kind, seen_features = None, False
    while peek() != '}':
        key = value()
        take(':')
        if key == 'features':
            take('[')
            seen_features = True
            while peek() != ']':
                yield value()
                if peek() == ']':
                    break
                take(',')
            take(']')
        else:
            parsed = value()
            if key == 'type':
                kind = parsed
        if peek() == '}':
            break
        take(',')
    take('}')
    if kind != 'FeatureCollection' or not seen_features:
        raise ValueError('Expected a GeoJSON FeatureCollection with WGS 84 road lines.')


def read_lines(features):
    for feature in features:
        geometry = feature.get('geometry') or {}
        if geometry.get('type') == 'LineString':
            lines = [geometry['coordinates']]
        elif geometry.get('type') == 'MultiLineString':
            lines = geometry['coordinates']
        else:
            continue
        properties = feature.get('properties') or {}
        for line in lines:
            coords = []
            for lng, lat, *_ in line:
                if not (-180 <= lng <= 180 and -90 <= lat <= 90):
                    raise ValueError('GeoJSON coordinates must use WGS 84 degrees.')
                if not coords or coords[-1] != (lng, lat):
                    coords.append((lng, lat))
            if len(coords) > 1:
                yield coords, properties


class GeoJSONNetwork:
    def __init__(self, path):
        coords_buffer, offsets, speeds, forward, backward = array('d'), array('i', [0]), [], [], []
        self.osmids = []
        self.names, self.highways, default_speeds = [], [], []
        with open(path, encoding='utf-8-sig') as source:
            for coords, properties in read_lines(geojson_features(source)):
                for point in coords:
                    coords_buffer.extend(point)
                offsets.append(offsets[-1] + len(coords))
                speed, default_speed = road_speed(properties)
                speeds.append(speed)
                default_speeds.append(default_speed)
                self.names.append(properties.get('name') or properties.get('ref'))
                self.highways.append(properties.get('highway'))
                oneway = str(properties.get('oneway', '')).lower().strip()
                forward.append(oneway != '-1')
                backward.append(oneway not in {'yes', 'true', '1'})
                self.osmids.append(next((str(properties[key]).strip() for key in
                                        ('unique_osmid', 'osmid', 'osm_id', 'id', 'original_osmid')
                                        if properties.get(key) is not None), None))
        if not speeds:
            raise ValueError(f'No non-empty road lines in {path}.')

        self.coords = np.frombuffer(coords_buffer, dtype=np.float64).reshape(-1, 2)
        self.offsets = np.asarray(offsets)
        self.speeds = np.asarray(speeds)
        self.default_speeds = np.asarray(default_speeds)
        self.forward = np.asarray(forward)
        self.backward = np.asarray(backward)
        low, high = self.coords.min(axis=0), self.coords.max(axis=0)
        self.bounds = [*low.tolist(), *high.tolist()]
        self.centre = (low + high) / 2
        self.scale = METRES_PER_DEGREE * np.array([math.cos(math.radians(self.centre[1])), 1])
        first, last = self.offsets[:-1], self.offsets[1:] - 1
        vectors = np.diff(self.coords, axis=0) * self.scale
        length = np.linalg.norm(vectors, axis=1)
        length[last[:-1]] = 0
        self.distances = np.r_[0.0, np.cumsum(length)]
        self.max_half_segment = float(length.max() / 2)
        self.segment_points = np.flatnonzero(length)
        midpoints = (self.coords[self.segment_points] - self.centre) * self.scale
        midpoints += vectors[self.segment_points] / 2
        self.tree = cKDTree(midpoints)
        self.low = np.minimum.reduceat(self.coords, first, axis=0)
        self.high = np.maximum.reduceat(self.coords, first, axis=0)
        self._build_graph(first, last)

    def _build_graph(self, first, last):
        nodes, endpoints = np.unique(np.concatenate((self.coords[first], self.coords[last])), axis=0,
                                     return_inverse=True)
        start, end = np.split(endpoints.reshape(-1), 2)
        self.start_nodes, self.end_nodes = start, end
        index = np.arange(len(first))
        sources = np.r_[start[self.forward], end[self.backward]]
        targets = np.r_[end[self.forward], start[self.backward]]
        # Positive handles represent forward segments, negative handles reverse segments.
        ids = np.r_[index[self.forward] + 1, -index[self.backward] - 1]
        weights = ((self.distances[last] - self.distances[first]) / self.speeds)[np.abs(ids) - 1]
        order = np.lexsort((np.abs(ids), weights, targets, sources))
        sources, targets = sources[order], targets[order]
        keep = np.r_[True, (sources[1:] != sources[:-1]) | (targets[1:] != targets[:-1])]
        offsets = np.r_[0, np.cumsum(np.bincount(sources[keep], minlength=len(nodes)))]
        self.graph = csr_matrix((weights[order[keep]], targets[keep], offsets), shape=(len(nodes), len(nodes)))
        self.arc_ids = ids[order[keep]]

    def map_lines(self, bounds=None, limit=None):
        if bounds is None:
            indices = range(len(self.osmids))
        else:
            west, south, east, north = bounds
            indices = np.flatnonzero((self.high[:, 0] >= west) & (self.low[:, 0] <= east)
                                     & (self.high[:, 1] >= south) & (self.low[:, 1] <= north))
        if limit and len(indices) > limit:
            indices = indices[::math.ceil(len(indices) / limit)]
        return [self.coords[self.offsets[i]:self.offsets[i + 1]].tolist() for i in indices]

    def road(self, index):
        start, end = self.offsets[index:index + 2]
        return Road([tuple(point) for point in self.coords[start:end]],
                    self.distances[start:end] - self.distances[start], self.speeds[index],
                    self.forward[index], self.backward[index], self.osmids[index],
                    self.names[index], self.highways[index], bool(self.default_speeds[index]))

    def snap(self, point):
        projected = (np.array(point) - self.centre) * self.scale
        nearest_midpoint, _ = self.tree.query(projected)
        # A segment's nearest point can be at most half its length away from its midpoint.
        radius = min(nearest_midpoint, MAX_SNAP_METRES) + self.max_half_segment + 1e-6
        candidates = self.tree.query_ball_point(projected, radius)
        if not candidates:
            raise RouteError('Select a point within 500 m of a road.')
        positions = self.segment_points[candidates]
        starts = (self.coords[positions] - self.centre) * self.scale
        vectors = (self.coords[positions + 1] - self.coords[positions]) * self.scale
        fractions = np.clip(np.einsum('ij,ij->i', projected - starts, vectors) /
                            np.einsum('ij,ij->i', vectors, vectors), 0, 1)
        distances = np.linalg.norm(starts + fractions[:, None] * vectors - projected, axis=1)
        closest = int(distances.argmin())
        if distances[closest] > MAX_SNAP_METRES:
            raise RouteError('Select a point within 500 m of a road.')
        position = positions[closest]
        road_index = int(np.searchsorted(self.offsets, position, side='right')) - 1
        origin = self.distances[self.offsets[road_index]]
        offset = self.distances[position] - origin + fractions[closest] * np.linalg.norm(vectors[closest])
        return road_index, min(float(offset), float(self.distances[self.offsets[road_index + 1] - 1] - origin))

    def route(self, start, end):
        trip = self.plan_route(start, end)
        return trip.coords, trip.distance_m, trip.speed_tte

    def plan_route(self, start, end):
        start_index, start_offset = self.snap(start)
        end_index, end_offset = self.snap(end)
        first, last = self.road(start_index), self.road(end_index)
        best_time, best_sections = math.inf, []
        delta = end_offset - start_offset
        if start_index == end_index and (delta == 0 or (delta > 0 and first.forward) or (delta < 0 and first.backward)):
            best_time = abs(delta) / first.speed
            best_sections = [(first, start_offset, end_offset)]

        starts = {first.coords[0]: self.start_nodes[start_index], first.coords[-1]: self.end_nodes[start_index]}
        ends = {last.coords[0]: self.start_nodes[end_index], last.coords[-1]: self.end_nodes[end_index]}
        for point, exit_at, entry_cost in first.endpoints(start_offset, departing=True):
            if entry_cost >= best_time:
                continue
            source = starts[point]
            times, predecessors = dijkstra(self.graph, indices=source, return_predecessors=True,
                                           limit=best_time - entry_cost)
            for point, enter_at, exit_cost in last.endpoints(end_offset, departing=False):
                target = ends[point]
                total = entry_cost + times[target] + exit_cost
                if total < best_time:
                    best_time = total
                    steps = []
                    while target != source:
                        parent = predecessors[target]
                        lo, hi = self.graph.indptr[parent:parent + 2]
                        arc = self.arc_ids[lo + np.searchsorted(self.graph.indices[lo:hi], target)]
                        road = self.road(abs(arc) - 1)
                        offsets = (0, road.length) if arc > 0 else (road.length, 0)
                        steps.append((road, *offsets))
                        target = parent
                    best_sections = [(first, start_offset, exit_at), *reversed(steps)]
                    best_sections.append((last, enter_at, end_offset))

        if not best_sections:
            raise RouteError('No route connects the selected roads in this direction.')
        coords, osmids, distances, sections, distance = [], [], [], [], 0
        lng_scale, lat_scale = map(float, self.scale)
        for road, begin, finish in best_sections:
            if begin == finish:
                continue
            first_index = max(0, len(coords) - 1)
            offset = distance
            segment_distance = abs(finish - begin)
            section = road.section(begin, finish)
            for index, point in enumerate(section):
                if not coords or coords[-1] != point:
                    if index:
                        lng, lat = section[index - 1]
                        offset += math.hypot((point[0] - lng) * lng_scale, (point[1] - lat) * lat_scale)
                    coords.append(point)
                    osmids.append(road.osmid)
                    distances.append(offset)
                else:
                    # At a shared endpoint, the road ahead owns the next segment.
                    osmids[-1] = road.osmid
            distance += segment_distance
            distances[-1] = distance
            sections.append(dict(
                start=first_index, end=len(coords) - 1, start_m=distance - segment_distance, end_m=distance,
                speed_kmh=float(road.speed * 3.6), seconds=float(segment_distance / road.speed),
                name=road.name, highway=road.highway, default_speed=road.default_speed, osmid=road.osmid,
            ))
        if not coords:
            coords.append(first.point_at(start_offset))
            osmids.append(first.osmid)
            distances.append(0)
        return PlannedRoute(coords, osmids, distance, best_time, distances, sections)

