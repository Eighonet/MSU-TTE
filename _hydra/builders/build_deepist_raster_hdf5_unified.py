#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Universal inode-efficient HDF5 raster DeepIST dataset builder for the Hydra baseline used in this project.

Accelerated version: multiprocessing by trip, per-worker readonly MBTiles connections,
SQLite mmap/page-cache tuning, decoded-tile LRU reuse without redundant Image.copy(),
compact HDF5 output, and bounded shared-mosaic cropping for nearby sub-paths.

Input trip schema (one row = one trip):
    Id, Coordinates, OSMids, Timestamps, Total_time

`--trips` may point either to a CSV file or to a ZIP containing such a CSV.
Raster MBTiles are supplied separately with `--raster-mbtiles`.

Output (directly consumable by experiment=deepist):
    OUT_DIR/
      metadata.json
      train.h5
      val.h5
      test.h5
      splits.csv
      failed.csv

The HDF5 files store only the useful R and B channels. The leakage-prone G/speed
channel is not stored at all and Hydra reconstructs it as zeros at load time.

DeepIST generalized image channels produced here:
    R = current sub-path geometry
    G = speed/traffic channel; OFF by default (all zeros, target-leakage safe)
    B = local raster-map context sampled from MBTiles

Hydra reads the HDF5 files directly. Each split contains flat frames/sub_times arrays plus
sample_offsets, so every trip remains random-access without creating one file per frame.

Important methodological choice:
The old Abakan raster builder encoded observed sub-path speed as distance / target_time
into G, which leaks the target. This builder permanently omits that channel from storage.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import math
import multiprocessing as mp
import shutil
import sqlite3
import sys
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import h5py
from PIL import Image, ImageDraw

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None

csv.field_size_limit(sys.maxsize)

EARTH_RADIUS_KM = 6371.0088
LEGACY_GEO_X_RANGE = 0.0117398  # original public DeepIST preprocessing constants
LEGACY_GEO_Y_RANGE = 0.0089932
REQUIRED_COLUMNS = {"Id", "Coordinates", "Timestamps", "Total_time"}


# -----------------------------------------------------------------------------
# Parsing / geometry
# -----------------------------------------------------------------------------

def parse_list(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    text = str(value).strip()
    if not text:
        return []
    try:
        obj = json.loads(text)
    except Exception:
        obj = ast.literal_eval(text)
    if not isinstance(obj, (list, tuple)):
        raise ValueError("expected a list-like value")
    return list(obj)


def haversine_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    lon1, lat1 = a
    lon2, lat2 = b
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    h = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(h)))


def interpolate(a: Tuple[float, float], b: Tuple[float, float], ratio: float):
    return (a[0] + (b[0] - a[0]) * ratio, a[1] + (b[1] - a[1]) * ratio)


def deduplicate_consecutive(coords: Sequence[Tuple[float, float]], times: Sequence[float]):
    """Keep timestamps monotonic while collapsing exact coordinate+timestamp duplicates.

    Repeated coordinates at different timestamps are preserved because they represent
    stationary time and therefore contribute to the target duration.
    """
    out_c: List[Tuple[float, float]] = []
    out_t: List[float] = []
    for c, t in zip(coords, times):
        if out_c and c == out_c[-1] and float(t) == float(out_t[-1]):
            continue
        out_c.append(c)
        out_t.append(float(t))
    return out_c, out_t


def split_path(coords: Sequence[Tuple[float, float]], times_rel: Sequence[float], window_km: float):
    """Distance-window splitting compatible with the prior DeepIST builder.

    A boundary is linearly interpolated when a segment crosses a window boundary.
    Returns sub-path geometries and sub-path durations in seconds.
    """
    if len(coords) < 2:
        return [], []

    out_parts: List[List[Tuple[float, float]]] = []
    out_durations: List[float] = []

    part = [coords[0]]
    cur_dist = 0.0
    cur_duration = 0.0
    i = 0
    p = coords[0]
    t = float(times_rel[0])

    while i + 1 < len(coords):
        q = coords[i + 1]
        nt = float(times_rel[i + 1])
        dt = nt - t
        if dt < -1e-9:
            raise ValueError("timestamps are not monotonic")
        d = haversine_km(p, q)

        if d < 1e-12:
            part.append(q)
            cur_duration += max(0.0, dt)
            p, t = q, nt
            i += 1
            continue

        if d + cur_dist <= window_km + 1e-12:
            part.append(q)
            cur_duration += max(0.0, dt)
            cur_dist += d
            p, t = q, nt
            i += 1
        else:
            remain = window_km - cur_dist
            ratio = min(1.0, max(0.0, remain / d))
            cut = interpolate(p, q, ratio)
            ct = t + dt * ratio
            part.append(cut)
            cur_duration += max(0.0, ct - t)

            if len(part) >= 2 and cur_duration > 0:
                out_parts.append(part)
                out_durations.append(cur_duration)

            part = [cut]
            cur_dist = 0.0
            cur_duration = 0.0
            p, t = cut, ct

    if len(part) >= 2 and cur_duration > 0:
        out_parts.append(part)
        out_durations.append(cur_duration)

    return out_parts, out_durations


def trip_distance_km(coords: Sequence[Tuple[float, float]]) -> float:
    return sum(haversine_km(a, b) for a, b in zip(coords, coords[1:]))


# -----------------------------------------------------------------------------
# Input CSV / ZIP
# -----------------------------------------------------------------------------

def _matches_schema(fieldnames: Optional[Sequence[str]]) -> bool:
    if not fieldnames:
        return False
    names = {str(v).strip() for v in fieldnames}
    return REQUIRED_COLUMNS.issubset(names)


def find_trip_csv_in_zip(zf: zipfile.ZipFile) -> str:
    candidates = []
    for name in zf.namelist():
        if not name.lower().endswith(".csv"):
            continue
        try:
            with zf.open(name) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline="")
                reader = csv.DictReader(text)
                if _matches_schema(reader.fieldnames):
                    candidates.append((zf.getinfo(name).file_size, name))
        except Exception:
            continue
    if not candidates:
        raise FileNotFoundError(
            "ZIP does not contain a CSV with columns: Id, Coordinates, Timestamps, Total_time"
        )
    candidates.sort(reverse=True)
    return candidates[0][1]


class TripRows:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._zip = None
        self._handle = None
        self.source_name = str(self.path)

    def __enter__(self):
        if self.path.suffix.lower() == ".zip":
            self._zip = zipfile.ZipFile(self.path)
            member = find_trip_csv_in_zip(self._zip)
            self.source_name = f"{self.path}::{member}"
            raw = self._zip.open(member)
            self._handle = io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline="")
        else:
            self._handle = self.path.open("r", encoding="utf-8-sig", errors="replace", newline="")
        reader = csv.DictReader(self._handle)
        if not _matches_schema(reader.fieldnames):
            raise ValueError(
                f"trip CSV schema mismatch: got {reader.fieldnames}; "
                "need Id, Coordinates, Timestamps, Total_time"
            )
        return reader

    def __exit__(self, exc_type, exc, tb):
        if self._handle is not None:
            self._handle.close()
        if self._zip is not None:
            self._zip.close()


# -----------------------------------------------------------------------------
# Raster MBTiles reader
# -----------------------------------------------------------------------------

def lonlat_to_world_pixel(lon: float, lat: float, zoom: int, tile_size: int):
    lat = max(-85.05112878, min(85.05112878, float(lat)))
    scale = (2 ** int(zoom)) * int(tile_size)
    x = (float(lon) + 180.0) / 360.0 * scale
    phi = math.radians(lat)
    y = (1.0 - math.asinh(math.tan(phi)) / math.pi) / 2.0 * scale
    return x, y


class RasterMBTiles:
    def __init__(
        self,
        path: Path,
        scheme: str = "auto",
        cache_tiles: int = 512,
        mmap_mb: int = 1024,
        sqlite_cache_mb: int = 64,
        immutable: bool = True,
    ):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"raster MBTiles not found: {self.path}")

        uri = f"file:{self.path}?mode=ro"
        if immutable:
            uri += "&immutable=1"
        self.conn = sqlite3.connect(uri, uri=True)
        self.conn.execute("PRAGMA query_only=ON")
        self.conn.execute("PRAGMA temp_store=MEMORY")
        if int(mmap_mb) > 0:
            self.conn.execute(f"PRAGMA mmap_size={int(mmap_mb) * 1024 * 1024}")
        if int(sqlite_cache_mb) > 0:
            # Negative cache_size is KiB, not pages.
            self.conn.execute(f"PRAGMA cache_size={-int(sqlite_cache_mb) * 1024}")

        self.metadata = self._read_metadata()
        self.zooms = self._read_zooms()
        if not self.zooms:
            raise ValueError("MBTiles contains no tiles")

        fmt = str(self.metadata.get("format", "")).lower()
        if fmt in {"pbf", "mvt"}:
            raise ValueError(f"expected raster MBTiles, got vector format={fmt!r}")

        meta_scheme = str(self.metadata.get("scheme", "")).strip().lower()
        if scheme == "auto":
            self.scheme = meta_scheme if meta_scheme in {"xyz", "tms"} else "tms"
            self.try_fallback = True
        elif scheme in {"xyz", "tms"}:
            self.scheme = scheme
            self.try_fallback = False
        else:
            raise ValueError("--mbtiles-scheme must be auto, xyz, or tms")

        self.cache_tiles = max(0, int(cache_tiles))
        self.cache: OrderedDict[Tuple[int, int, int], Optional[Image.Image]] = OrderedDict()
        self.missing_unique = set()
        self.missing_pending = set()
        self.tile_size = self._detect_tile_size()

    def _read_metadata(self) -> Dict[str, str]:
        try:
            return {str(k): str(v) for k, v in self.conn.execute("SELECT name,value FROM metadata")}
        except sqlite3.Error:
            return {}

    def _read_zooms(self) -> List[int]:
        return [int(r[0]) for r in self.conn.execute(
            "SELECT DISTINCT zoom_level FROM tiles ORDER BY zoom_level"
        )]

    def _detect_tile_size(self) -> int:
        row = self.conn.execute("SELECT tile_data FROM tiles LIMIT 1").fetchone()
        if row is None:
            return 256
        try:
            with Image.open(io.BytesIO(bytes(row[0]))) as img:
                return int(img.size[0])
        except Exception:
            return 256

    def choose_zoom(self, requested: Optional[int]) -> int:
        if requested is None:
            return max(self.zooms)
        return min(self.zooms, key=lambda z: (abs(z - int(requested)), -z))

    def _rows_for_xyz_y(self, z: int, y_xyz: int):
        y_tms = (1 << z) - 1 - int(y_xyz)
        if self.scheme == "xyz":
            first, second = int(y_xyz), y_tms
        else:
            first, second = y_tms, int(y_xyz)
        return [first, second] if self.try_fallback and first != second else [first]

    def _record_missing(self, key: Tuple[int, int, int]):
        self.missing_unique.add(key)
        self.missing_pending.add(key)

    def drain_missing(self):
        pending = tuple(self.missing_pending)
        self.missing_pending.clear()
        return pending

    def _read_tile(self, z: int, x: int, y_xyz: int) -> Optional[Image.Image]:
        n = 1 << z
        if x < 0 or x >= n or y_xyz < 0 or y_xyz >= n:
            return None
        key = (z, x, y_xyz)
        if key in self.cache:
            # Images stored in the cache are never mutated; mosaic.paste only reads them.
            # Avoiding Image.copy() here removes a large amount of memory bandwidth.
            img = self.cache.pop(key)
            self.cache[key] = img
            return img

        blob = None
        for row_y in self._rows_for_xyz_y(z, y_xyz):
            row = self.conn.execute(
                "SELECT tile_data FROM tiles WHERE zoom_level=? AND tile_column=? AND tile_row=? LIMIT 1",
                (z, x, row_y),
            ).fetchone()
            if row is not None:
                blob = bytes(row[0])
                break

        img: Optional[Image.Image]
        if blob is None:
            img = None
            self._record_missing(key)
        else:
            try:
                with Image.open(io.BytesIO(blob)) as decoded:
                    img = decoded.convert("RGB").copy()
                    if img.size != (self.tile_size, self.tile_size):
                        img = img.resize((self.tile_size, self.tile_size), Image.Resampling.BILINEAR)
            except Exception:
                img = None
                self._record_missing(key)

        if self.cache_tiles > 0:
            self.cache[key] = img
            while len(self.cache) > self.cache_tiles:
                self.cache.popitem(last=False)
        return img

    def _bbox_info(self, bbox: Tuple[float, float, float, float], zoom: int):
        west, south, east, north = bbox
        x0, y0 = lonlat_to_world_pixel(west, north, zoom, self.tile_size)
        x1, y1 = lonlat_to_world_pixel(east, south, zoom, self.tile_size)
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0

        tx0 = int(math.floor(x0 / self.tile_size))
        ty0 = int(math.floor(y0 / self.tile_size))
        tx1 = int(math.floor(max(x0, x1 - 1e-9) / self.tile_size))
        ty1 = int(math.floor(max(y0, y1 - 1e-9) / self.tile_size))
        return (x0, y0, x1, y1, tx0, ty0, tx1, ty1)

    def _make_mosaic(self, zoom: int, tx0: int, ty0: int, tx1: int, ty1: int) -> Image.Image:
        width_tiles = max(1, tx1 - tx0 + 1)
        height_tiles = max(1, ty1 - ty0 + 1)
        mosaic = Image.new(
            "RGB",
            (width_tiles * self.tile_size, height_tiles * self.tile_size),
            (0, 0, 0),
        )
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                tile = self._read_tile(zoom, tx, ty)
                if tile is not None:
                    mosaic.paste(tile, ((tx - tx0) * self.tile_size, (ty - ty0) * self.tile_size))
        return mosaic

    def _crop_info_from_mosaic(
        self,
        mosaic: Image.Image,
        mosaic_tx0: int,
        mosaic_ty0: int,
        info,
        out_size: int,
    ) -> Image.Image:
        x0, y0, x1, y1, _tx0, _ty0, _tx1, _ty1 = info
        left = x0 - mosaic_tx0 * self.tile_size
        top = y0 - mosaic_ty0 * self.tile_size
        right = x1 - mosaic_tx0 * self.tile_size
        bottom = y1 - mosaic_ty0 * self.tile_size
        if right - left < 1.0:
            right = left + 1.0
        if bottom - top < 1.0:
            bottom = top + 1.0
        crop = mosaic.crop((left, top, right, bottom))
        return crop.resize((out_size, out_size), Image.Resampling.BILINEAR)

    def crop_bbox(self, bbox: Tuple[float, float, float, float], zoom: int, out_size: int) -> Image.Image:
        info = self._bbox_info(bbox, zoom)
        _x0, _y0, _x1, _y1, tx0, ty0, tx1, ty1 = info
        mosaic = self._make_mosaic(zoom, tx0, ty0, tx1, ty1)
        return self._crop_info_from_mosaic(mosaic, tx0, ty0, info, out_size)

    def crop_bboxes(
        self,
        bboxes: Sequence[Tuple[float, float, float, float]],
        zoom: int,
        out_size: int,
        batch_size: int = 16,
        max_mosaic_tiles: int = 64,
    ) -> List[Image.Image]:
        """Crop several nearby viewports while reusing one tile-aligned mosaic.

        Groups are built greedily and capped both by number of viewports and by the
        number of source tiles in the union mosaic. This keeps the optimization safe
        for long routes: a distant next window starts a new group instead of creating
        a huge city-wide bitmap.
        """
        if not bboxes:
            return []
        if batch_size <= 1 or max_mosaic_tiles <= 1:
            return [self.crop_bbox(b, zoom, out_size) for b in bboxes]

        infos = [self._bbox_info(b, zoom) for b in bboxes]
        results: List[Optional[Image.Image]] = [None] * len(infos)

        def flush(group):
            if not group:
                return
            gx0 = min(infos[i][4] for i in group)
            gy0 = min(infos[i][5] for i in group)
            gx1 = max(infos[i][6] for i in group)
            gy1 = max(infos[i][7] for i in group)
            mosaic = self._make_mosaic(zoom, gx0, gy0, gx1, gy1)
            for i in group:
                results[i] = self._crop_info_from_mosaic(mosaic, gx0, gy0, infos[i], out_size)

        group: List[int] = []
        gx0 = gy0 = gx1 = gy1 = None
        for i, info in enumerate(infos):
            _x0, _y0, _x1, _y1, tx0, ty0, tx1, ty1 = info
            if not group:
                group = [i]
                gx0, gy0, gx1, gy1 = tx0, ty0, tx1, ty1
                continue

            nx0, ny0 = min(gx0, tx0), min(gy0, ty0)
            nx1, ny1 = max(gx1, tx1), max(gy1, ty1)
            union_tiles = (nx1 - nx0 + 1) * (ny1 - ny0 + 1)
            if len(group) >= batch_size or union_tiles > max_mosaic_tiles:
                flush(group)
                group = [i]
                gx0, gy0, gx1, gy1 = tx0, ty0, tx1, ty1
            else:
                group.append(i)
                gx0, gy0, gx1, gy1 = nx0, ny0, nx1, ny1
        flush(group)

        # All slots are filled by flush(); the cast-by-construction keeps the public
        # return type simple without importing typing.cast.
        return [img for img in results if img is not None]

    def close(self):
        self.cache.clear()
        self.conn.close()


# -----------------------------------------------------------------------------
# DeepIST image rendering
# -----------------------------------------------------------------------------

def viewport_bbox(points: Sequence[Tuple[float, float]], window_km: float, mode: str, scale: float):
    lon_c = (min(p[0] for p in points) + max(p[0] for p in points)) / 2.0
    lat_c = (min(p[1] for p in points) + max(p[1] for p in points)) / 2.0

    if mode == "legacy":
        lon_span = LEGACY_GEO_X_RANGE * window_km * scale
        lat_span = LEGACY_GEO_Y_RANGE * window_km * scale
    else:
        # Physically consistent viewport: `window_km * scale` on each side.
        lat_span = (window_km * scale) / 111.32
        cos_lat = max(0.05, abs(math.cos(math.radians(lat_c))))
        lon_span = (window_km * scale) / (111.32 * cos_lat)

    return (
        lon_c - lon_span / 2.0,
        lat_c - lat_span / 2.0,
        lon_c + lon_span / 2.0,
        lat_c + lat_span / 2.0,
    )


def point_to_pixel(point, bbox, size):
    west, south, east, north = bbox
    lon, lat = point
    dx = max(east - west, 1e-12)
    dy = max(north - south, 1e-12)
    x = int(round((lon - west) / dx * (size - 1)))
    y = int(round((north - lat) / dy * (size - 1)))
    return (max(-size, min(2 * size, x)), max(-size, min(2 * size, y)))


def map_to_blue_channel(map_rgb: Image.Image, mode: str, threshold: int) -> Image.Image:
    if mode == "luma":
        return map_rgb.convert("L")
    if mode == "blue":
        return map_rgb.getchannel("B")
    if mode == "nonblack":
        gray = np.asarray(map_rgb.convert("L"), dtype=np.uint8)
        mask = (gray > int(threshold)).astype(np.uint8) * 255
        return Image.fromarray(mask, mode="L")
    raise ValueError(f"unsupported --map-channel-mode={mode}")


def _compose_generalized_image(
    local_map: Image.Image,
    bbox: Tuple[float, float, float, float],
    points: Sequence[Tuple[float, float]],
    image_size: int,
    map_channel_mode: str,
    map_threshold: int,
    speed_channel: str,
    observed_subpath_seconds: float,
    max_speed_kmh: float,
    path_width: int,
):
    blue = map_to_blue_channel(local_map, map_channel_mode, map_threshold)

    red = Image.new("L", (image_size, image_size), 0)
    red_draw = ImageDraw.Draw(red)
    pixels = [point_to_pixel(p, bbox, image_size) for p in points]
    if len(pixels) >= 2:
        red_draw.line(pixels, fill=255, width=max(1, int(path_width)))

    green = Image.new("L", (image_size, image_size), 0)
    if speed_channel == "observed":
        # Reproduction/debug only. This directly uses the target and therefore leaks it.
        distance = sum(haversine_km(a, b) for a, b in zip(points, points[1:]))
        speed = distance / max(observed_subpath_seconds / 3600.0, 1e-9)
        intensity = max(0, min(255, int(round(speed / max_speed_kmh * 255.0))))
        gd = ImageDraw.Draw(green)
        if len(pixels) >= 2:
            gd.line(pixels, fill=intensity, width=max(1, int(path_width)))

    return Image.merge("RGB", (red, green, blue))


def render_generalized_image(
    mbtiles: RasterMBTiles,
    points: Sequence[Tuple[float, float]],
    zoom: int,
    image_size: int,
    window_km: float,
    viewport_mode: str,
    viewport_scale: float,
    map_channel_mode: str,
    map_threshold: int,
    speed_channel: str,
    observed_subpath_seconds: float,
    max_speed_kmh: float,
    path_width: int,
):
    bbox = viewport_bbox(points, window_km, viewport_mode, viewport_scale)
    local_map = mbtiles.crop_bbox(bbox, zoom=zoom, out_size=image_size)
    return _compose_generalized_image(
        local_map=local_map,
        bbox=bbox,
        points=points,
        image_size=image_size,
        map_channel_mode=map_channel_mode,
        map_threshold=map_threshold,
        speed_channel=speed_channel,
        observed_subpath_seconds=observed_subpath_seconds,
        max_speed_kmh=max_speed_kmh,
        path_width=path_width,
    )


def render_generalized_images(
    mbtiles: RasterMBTiles,
    parts: Sequence[Sequence[Tuple[float, float]]],
    durations: Sequence[float],
    zoom: int,
    image_size: int,
    window_km: float,
    viewport_mode: str,
    viewport_scale: float,
    map_channel_mode: str,
    map_threshold: int,
    speed_channel: str,
    max_speed_kmh: float,
    path_width: int,
    raster_batch_size: int,
    max_mosaic_tiles: int,
):
    bboxes = [viewport_bbox(points, window_km, viewport_mode, viewport_scale) for points in parts]
    local_maps = mbtiles.crop_bboxes(
        bboxes,
        zoom=zoom,
        out_size=image_size,
        batch_size=raster_batch_size,
        max_mosaic_tiles=max_mosaic_tiles,
    )
    if len(local_maps) != len(parts):
        raise RuntimeError("internal raster batch error: crop count mismatch")

    return [
        _compose_generalized_image(
            local_map=local_map,
            bbox=bbox,
            points=points,
            image_size=image_size,
            map_channel_mode=map_channel_mode,
            map_threshold=map_threshold,
            speed_channel=speed_channel,
            observed_subpath_seconds=dt,
            max_speed_kmh=max_speed_kmh,
            path_width=path_width,
        )
        for local_map, bbox, points, dt in zip(local_maps, bboxes, parts, durations)
    ]


# -----------------------------------------------------------------------------
# Splits
# -----------------------------------------------------------------------------

def hash_uniform(trip_id: str, seed: int) -> float:
    payload = f"{seed}:{trip_id}".encode("utf-8", errors="replace")
    value = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")
    return value / float(2**64)


def hash_split(trip_id: str, seed: int, train_ratio: float, val_ratio: float):
    u = hash_uniform(trip_id, seed)
    if u < train_ratio:
        return "train"
    if u < train_ratio + val_ratio:
        return "val"
    return "test"


def load_split_map(path: Optional[Path]) -> Dict[str, str]:
    if path is None:
        return {}
    mapping = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "Id" not in reader.fieldnames or "split" not in reader.fieldnames:
            raise ValueError("--split-csv must contain columns Id,split")
        for row in reader:
            split = str(row["split"]).strip().lower()
            if split not in {"train", "val", "test"}:
                continue
            mapping[str(row["Id"]).strip()] = split
    return mapping


# -----------------------------------------------------------------------------
# Main build
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# HDF5 output / main build
# -----------------------------------------------------------------------------
@dataclass
class Stats:
    processed: int = 0
    ok: int = 0
    failed: int = 0
    max_len: int = 0
    image_count: int = 0
    train: int = 0
    val: int = 0
    test: int = 0


def safe_prepare_output(out: Path, overwrite: bool):
    out.mkdir(parents=True, exist_ok=True)
    known = [
        out / "train.h5", out / "val.h5", out / "test.h5",
        out / "metadata.json", out / "splits.csv", out / "failed.csv",
    ]
    has_content = any(p.exists() for p in known)
    if has_content and not overwrite:
        raise SystemExit(f"output is not empty: {out}; use --overwrite")
    if overwrite:
        for p in known:
            if p.exists():
                p.unlink()
    return out


class H5SplitWriter:
    """Buffered append-only writer: many logical samples, one filesystem inode."""
    def __init__(
        self,
        path: Path,
        *,
        image_size: int,
        compression: str,
        gzip_level: int,
        chunk_images: int,
        buffer_trips: int,
    ):
        self.path = Path(path)
        self.image_size = int(image_size)
        self.buffer_trips = max(1, int(buffer_trips))
        self.h5 = h5py.File(self.path, "w", libver="latest")

        self.h5.attrs["format"] = "hydra_deepist_raster_hdf5_v1"
        self.h5.attrs["image_size"] = self.image_size
        self.h5.attrs["channels"] = 2
        self.h5.attrs["channel_layout"] = "RB"
        self.h5.attrs["speed_channel"] = "off_not_stored"
        self.h5.attrs["max_len"] = 0

        compression = str(compression).lower()
        if compression == "none":
            comp_kwargs = {}
        elif compression == "lzf":
            comp_kwargs = {"compression": "lzf", "shuffle": True}
        elif compression == "gzip":
            comp_kwargs = {
                "compression": "gzip",
                "compression_opts": int(gzip_level),
                "shuffle": True,
            }
        else:
            raise ValueError(f"unsupported HDF5 compression: {compression}")

        ci = max(1, int(chunk_images))
        self.frames = self.h5.create_dataset(
            "frames",
            shape=(0, self.image_size, self.image_size, 2),
            maxshape=(None, self.image_size, self.image_size, 2),
            dtype=np.uint8,
            chunks=(ci, self.image_size, self.image_size, 2),
            **comp_kwargs,
        )
        self.sub_times = self.h5.create_dataset(
            "sub_times", shape=(0,), maxshape=(None,), dtype=np.float32,
            chunks=(max(1024, ci * 16),), **comp_kwargs,
        )
        self.sample_offsets = self.h5.create_dataset(
            "sample_offsets", shape=(1,), maxshape=(None,), dtype=np.int64,
            chunks=(4096,),
        )
        self.sample_offsets[0] = 0
        self.path_times = self.h5.create_dataset(
            "path_times", shape=(0,), maxshape=(None,), dtype=np.float32, chunks=(4096,)
        )
        self.lengths = self.h5.create_dataset(
            "lengths", shape=(0,), maxshape=(None,), dtype=np.int32, chunks=(4096,)
        )
        self.source_rows = self.h5.create_dataset(
            "source_rows", shape=(0,), maxshape=(None,), dtype=np.int64, chunks=(4096,)
        )
        self.distance_km = self.h5.create_dataset(
            "distance_km", shape=(0,), maxshape=(None,), dtype=np.float32, chunks=(4096,)
        )
        string_dtype = h5py.string_dtype(encoding="utf-8")
        self.trip_ids = self.h5.create_dataset(
            "trip_ids", shape=(0,), maxshape=(None,), dtype=string_dtype, chunks=(4096,)
        )

        self._buffer = []
        self._image_count = 0
        self._trip_count = 0
        self._max_len = 0

    @property
    def trip_count(self):
        return self._trip_count + len(self._buffer)

    @property
    def image_count(self):
        return self._image_count + sum(int(x["frames"].shape[0]) for x in self._buffer)

    def append(self, result: Dict[str, object]):
        self._buffer.append(result)
        self._max_len = max(self._max_len, int(result["seq_len"]))
        if len(self._buffer) >= self.buffer_trips:
            self.flush()

    @staticmethod
    def _resize_1d(ds, new_size: int):
        ds.resize((int(new_size),))

    def flush(self):
        if not self._buffer:
            return

        lengths = np.asarray([int(x["seq_len"]) for x in self._buffer], dtype=np.int32)
        frames = np.concatenate([np.asarray(x["frames"], dtype=np.uint8) for x in self._buffer], axis=0)
        sub_times = np.concatenate([np.asarray(x["durations"], dtype=np.float32) for x in self._buffer])
        if frames.shape[0] != sub_times.shape[0] or frames.shape[0] != int(lengths.sum()):
            raise RuntimeError("HDF5 writer invariant failed: frames/sub_times/lengths disagree")

        old_i = self._image_count
        new_i = old_i + int(frames.shape[0])
        self.frames.resize((new_i, self.image_size, self.image_size, 2))
        self.frames[old_i:new_i] = frames
        self._resize_1d(self.sub_times, new_i)
        self.sub_times[old_i:new_i] = sub_times

        old_t = self._trip_count
        n_t = len(self._buffer)
        new_t = old_t + n_t
        for ds in (self.path_times, self.lengths, self.source_rows, self.distance_km, self.trip_ids):
            self._resize_1d(ds, new_t)

        self.path_times[old_t:new_t] = np.asarray([float(x["total_time"]) for x in self._buffer], dtype=np.float32)
        self.lengths[old_t:new_t] = lengths
        self.source_rows[old_t:new_t] = np.asarray([int(x["source_row"]) for x in self._buffer], dtype=np.int64)
        self.distance_km[old_t:new_t] = np.asarray([float(x["distance_km"]) for x in self._buffer], dtype=np.float32)
        self.trip_ids[old_t:new_t] = [str(x["Id"]) for x in self._buffer]

        # Existing offsets already end at old_i. Append one end-offset per new trip.
        new_offsets = old_i + np.cumsum(lengths, dtype=np.int64)
        self.sample_offsets.resize((new_t + 1,))
        self.sample_offsets[old_t + 1:new_t + 1] = new_offsets

        self._image_count = new_i
        self._trip_count = new_t
        self._buffer.clear()

    def close(self):
        self.flush()
        self.h5.attrs["max_len"] = int(self._max_len)
        self.h5.attrs["trip_count"] = int(self._trip_count)
        self.h5.attrs["image_count"] = int(self._image_count)
        self.h5.flush()
        self.h5.close()


_WORKER_RASTER: Optional[RasterMBTiles] = None
_WORKER_CFG: Optional[Dict[str, object]] = None
_WORKER_ZOOM: Optional[int] = None


def _init_worker(cfg: Dict[str, object], mbtiles_path: str, zoom: int):
    global _WORKER_RASTER, _WORKER_CFG, _WORKER_ZOOM
    _WORKER_CFG = cfg
    _WORKER_ZOOM = int(zoom)
    _WORKER_RASTER = RasterMBTiles(
        Path(mbtiles_path),
        scheme=str(cfg["mbtiles_scheme"]),
        cache_tiles=int(cfg["tile_cache"]),
        mmap_mb=int(cfg["sqlite_mmap_mb"]),
        sqlite_cache_mb=int(cfg["sqlite_cache_mb"]),
        immutable=bool(cfg["sqlite_immutable"]),
    )


def _close_worker_raster():
    global _WORKER_RASTER
    if _WORKER_RASTER is not None:
        try:
            _WORKER_RASTER.close()
        finally:
            _WORKER_RASTER = None


def _process_trip_task(task):
    """Render one trip and return compact uint8 RB frames to the single HDF5 writer."""
    if _WORKER_RASTER is None or _WORKER_CFG is None or _WORKER_ZOOM is None:
        raise RuntimeError("worker is not initialized")

    row_idx, row, split = task
    cfg = _WORKER_CFG
    trip_id = str(row.get("Id", row_idx)).strip() or str(row_idx)

    try:
        coords_raw = parse_list(row["Coordinates"])
        ts_raw = parse_list(row["Timestamps"])
        coords = [(float(p[0]), float(p[1])) for p in coords_raw]
        timestamps = [float(v) for v in ts_raw]
        total_time = float(row["Total_time"])

        if len(coords) != len(timestamps):
            raise ValueError(f"Coordinates/Timestamps length mismatch: {len(coords)} vs {len(timestamps)}")
        if len(coords) < int(cfg["min_points"]):
            raise ValueError(f"too few points: {len(coords)}")
        if not math.isfinite(total_time) or total_time <= 0:
            raise ValueError(f"invalid Total_time={total_time}")
        if float(cfg["min_total_time"]) and total_time < float(cfg["min_total_time"]):
            raise ValueError(f"Total_time below minimum: {total_time}")
        if float(cfg["max_total_time"]) and total_time > float(cfg["max_total_time"]):
            raise ValueError(f"Total_time above maximum: {total_time}")
        if any(not (math.isfinite(lon) and math.isfinite(lat)) for lon, lat in coords):
            raise ValueError("non-finite coordinate")
        if any(lat < -90 or lat > 90 or lon < -180 or lon > 180 for lon, lat in coords):
            raise ValueError("coordinate outside lon/lat range")
        if any(b < a for a, b in zip(timestamps, timestamps[1:])):
            raise ValueError("timestamps are not monotonic")

        coords, timestamps = deduplicate_consecutive(coords, timestamps)
        if len(coords) < 2:
            raise ValueError("trip collapsed to <2 points")

        timestamp_duration = timestamps[-1] - timestamps[0]
        if timestamp_duration <= 0:
            raise ValueError("non-positive timestamp duration")
        max_target_diff = float(cfg["max_target_timestamp_diff"])
        if max_target_diff >= 0 and abs(timestamp_duration - total_time) > max_target_diff:
            raise ValueError(
                f"Total_time differs from timestamp duration by {abs(timestamp_duration-total_time):.3f}s"
            )

        distance_km = trip_distance_km(coords)
        if float(cfg["min_distance_km"]) and distance_km < float(cfg["min_distance_km"]):
            raise ValueError(f"distance below minimum: {distance_km:.6f} km")
        if float(cfg["max_overall_speed_kmh"]) > 0:
            overall_speed = distance_km / max(total_time / 3600.0, 1e-9)
            if overall_speed > float(cfg["max_overall_speed_kmh"]):
                raise ValueError(f"overall speed too high: {overall_speed:.2f} km/h")

        rel = [t - timestamps[0] for t in timestamps]
        parts, durations = split_path(coords, rel, float(cfg["window_size_km"]))
        if not parts or len(parts) != len(durations):
            raise ValueError("failed to create sub-paths")
        if any(dt <= 0 for dt in durations):
            raise ValueError("non-positive sub-path duration")
        if int(cfg["max_len"]) > 0 and len(parts) > int(cfg["max_len"]):
            raise ValueError(f"sequence length {len(parts)} exceeds --max-len={cfg['max_len']}")
        if split is None:
            raise ValueError("trip Id is missing from --split-csv")

        rendered = render_generalized_images(
            mbtiles=_WORKER_RASTER,
            parts=parts,
            durations=durations,
            zoom=_WORKER_ZOOM,
            image_size=int(cfg["image_size"]),
            window_km=float(cfg["window_size_km"]),
            viewport_mode=str(cfg["viewport_mode"]),
            viewport_scale=float(cfg["viewport_scale"]),
            map_channel_mode=str(cfg["map_channel_mode"]),
            map_threshold=int(cfg["map_threshold"]),
            speed_channel="off",
            max_speed_kmh=float(cfg["max_speed_kmh"]),
            path_width=int(cfg["path_width"]),
            raster_batch_size=int(cfg["raster_batch_size"]),
            max_mosaic_tiles=int(cfg["max_mosaic_tiles"]),
        )

        image_size = int(cfg["image_size"])
        frames = np.empty((len(rendered), image_size, image_size, 2), dtype=np.uint8)
        for i, image in enumerate(rendered):
            rgb = np.asarray(image, dtype=np.uint8)
            frames[i, :, :, 0] = rgb[:, :, 0]  # R: path geometry
            frames[i, :, :, 1] = rgb[:, :, 2]  # B: raster map context

        return {
            "status": "ok",
            "source_row": row_idx,
            "Id": trip_id,
            "split": split,
            "seq_len": len(parts),
            "total_time": total_time,
            "distance_km": distance_km,
            "durations": np.asarray(durations, dtype=np.float32),
            "frames": frames,
            "missing_tiles": _WORKER_RASTER.drain_missing(),
        }
    except Exception as exc:
        return {
            "status": "failed",
            "source_row": row_idx,
            "Id": trip_id,
            "split": split or "",
            "seq_len": "",
            "total_time": row.get("Total_time", ""),
            "distance_km": "",
            "error": repr(exc),
            "missing_tiles": _WORKER_RASTER.drain_missing(),
        }


def build(args):
    trips_path = Path(args.trips)
    mbtiles_path = Path(args.raster_mbtiles)
    out = Path(args.out_dir)
    safe_prepare_output(out, args.overwrite)

    if not math.isclose(args.train_ratio + args.val_ratio + args.test_ratio, 1.0, abs_tol=1e-9):
        raise ValueError("train/val/test ratios must sum to 1")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.worker_chunksize < 1:
        raise ValueError("--worker-chunksize must be >= 1")
    if args.raster_batch_size < 1:
        raise ValueError("--raster-batch-size must be >= 1")
    if args.max_mosaic_tiles < 1:
        raise ValueError("--max-mosaic-tiles must be >= 1")
    if args.image_size != 100:
        print(
            "WARNING: the current Hydra DeepIST architecture expects 100x100 tensors. "
            "Use --image-size 100 unless you also modify the model.",
            file=sys.stderr,
        )

    split_map = load_split_map(Path(args.split_csv) if args.split_csv else None)

    probe = RasterMBTiles(
        mbtiles_path,
        scheme=args.mbtiles_scheme,
        cache_tiles=0,
        mmap_mb=args.sqlite_mmap_mb,
        sqlite_cache_mb=args.sqlite_cache_mb,
        immutable=args.sqlite_immutable,
    )
    try:
        zoom = probe.choose_zoom(args.zoom)
        raster_zooms = list(probe.zooms)
        raster_tile_size = probe.tile_size
        raster_metadata = dict(probe.metadata)
    finally:
        probe.close()

    writers = {
        split: H5SplitWriter(
            out / f"{split}.h5",
            image_size=args.image_size,
            compression=args.h5_compression,
            gzip_level=args.gzip_level,
            chunk_images=args.h5_chunk_images,
            buffer_trips=args.writer_batch_trips,
        )
        for split in ("train", "val", "test")
    }

    split_log = (out / "splits.csv").open("w", encoding="utf-8", newline="")
    split_writer = csv.DictWriter(
        split_log,
        fieldnames=["Id", "split", "status", "source_row", "seq_len", "total_time", "distance_km"],
    )
    split_writer.writeheader()
    failed_log = (out / "failed.csv").open("w", encoding="utf-8", newline="")
    failed_writer = csv.DictWriter(failed_log, fieldnames=["source_row", "Id", "error"])
    failed_writer.writeheader()

    stats = Stats()
    missing_unique = set()
    cfg = vars(args).copy()

    def iter_tasks(reader):
        for row_idx, row in enumerate(reader):
            if args.limit and row_idx >= args.limit:
                break
            trip_id = str(row.get("Id", row_idx)).strip() or str(row_idx)
            split = split_map.get(trip_id)
            if split is None:
                if args.require_split_csv and split_map:
                    split = None
                else:
                    split = hash_split(trip_id, args.seed, args.train_ratio, args.val_ratio)
            yield (row_idx, row, split)

    def consume_result(result):
        stats.processed += 1
        missing_unique.update(result.get("missing_tiles", ()))
        if result["status"] == "ok":
            split = str(result["split"])
            writers[split].append(result)
            stats.ok += 1
            stats.max_len = max(stats.max_len, int(result["seq_len"]))
            stats.image_count += int(result["seq_len"])
            setattr(stats, split, getattr(stats, split) + 1)
            split_writer.writerow({
                "Id": result["Id"], "split": split, "status": "ok",
                "source_row": result["source_row"], "seq_len": result["seq_len"],
                "total_time": result["total_time"],
                "distance_km": f"{float(result['distance_km']):.9f}",
            })
        else:
            stats.failed += 1
            split_writer.writerow({
                "Id": result["Id"], "split": result.get("split", ""), "status": "failed",
                "source_row": result["source_row"], "seq_len": "",
                "total_time": result.get("total_time", ""), "distance_km": "",
            })
            failed_writer.writerow({
                "source_row": result["source_row"], "Id": result["Id"],
                "error": result.get("error", "unknown error"),
            })

        if args.print_every and stats.processed % args.print_every == 0:
            print(
                f"processed={stats.processed} ok={stats.ok} failed={stats.failed} "
                f"train={stats.train} val={stats.val} test={stats.test} frames={stats.image_count}",
                flush=True,
            )

    try:
        with TripRows(trips_path) as reader:
            tasks = iter_tasks(reader)
            if args.workers == 1:
                _init_worker(cfg, str(mbtiles_path), zoom)
                try:
                    results = map(_process_trip_task, tasks)
                    if tqdm is not None:
                        results = tqdm(results, desc="DeepIST HDF5 build", unit="trip")
                    for result in results:
                        consume_result(result)
                finally:
                    _close_worker_raster()
            else:
                ctx = mp.get_context() if args.mp_start_method == "auto" else mp.get_context(args.mp_start_method)
                with ctx.Pool(
                    processes=args.workers,
                    initializer=_init_worker,
                    initargs=(cfg, str(mbtiles_path), zoom),
                ) as pool:
                    results = pool.imap(_process_trip_task, tasks, chunksize=args.worker_chunksize)
                    if tqdm is not None:
                        results = tqdm(results, desc="DeepIST HDF5 build", unit="trip")
                    for result in results:
                        consume_result(result)
    finally:
        for writer in writers.values():
            writer.close()
        split_log.close()
        failed_log.close()

    file_sizes = {f"{s}.h5": (out / f"{s}.h5").stat().st_size for s in ("train", "val", "test")}
    metadata = {
        "builder": "build_deepist_raster_hdf5_unified.py",
        "format": "hydra_deepist_raster_hdf5_v1",
        "input": {
            "trips": str(trips_path),
            "raster_mbtiles": str(mbtiles_path),
            "required_columns": ["Id", "Coordinates", "OSMids", "Timestamps", "Total_time"],
        },
        "storage": {
            "type": "hdf5",
            "files": ["train.h5", "val.h5", "test.h5"],
            "stored_channels": ["R_path_geometry", "B_raster_map"],
            "omitted_channel": "G_speed=zeros; reconstructed by Hydra and never stored",
            "dtype": "uint8",
            "compression": args.h5_compression,
            "gzip_level": args.gzip_level if args.h5_compression == "gzip" else None,
            "chunk_images": args.h5_chunk_images,
            "bytes": file_sizes,
        },
        "deepist_channels": {
            "R": "current sub-path geometry",
            "G": "zeros; NOT stored in HDF5",
            "B": f"local raster MBTiles context ({args.map_channel_mode})",
        },
        "leakage_guard": "speed channel is disabled and not stored; no Timestamps/Total_time-derived quantity enters image input",
        "stats": {
            "processed": stats.processed, "ok": stats.ok, "failed": stats.failed,
            "splits": {"train": stats.train, "val": stats.val, "test": stats.test},
            "max_len": stats.max_len, "image_count": stats.image_count,
        },
        "split": {
            "strategy": "external Id->split CSV with hash fallback" if split_map else "stable blake2b(Id, seed)",
            "seed": args.seed, "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio, "test_ratio": args.test_ratio,
            "split_csv": args.split_csv,
        },
        "image": {
            "size": args.image_size, "window_size_km": args.window_size_km,
            "viewport_mode": args.viewport_mode, "viewport_scale": args.viewport_scale,
            "path_width": args.path_width,
        },
        "mbtiles": {
            "scheme": args.mbtiles_scheme, "selected_zoom": zoom,
            "available_zooms": raster_zooms, "tile_size": raster_tile_size,
            "metadata": raster_metadata, "missing_unique_tiles": len(missing_unique),
        },
        "performance": {
            "workers": args.workers, "worker_chunksize": args.worker_chunksize,
            "mp_start_method": args.mp_start_method, "tile_cache_per_worker": args.tile_cache,
            "sqlite_mmap_mb_per_worker": args.sqlite_mmap_mb,
            "sqlite_cache_mb_per_worker": args.sqlite_cache_mb,
            "sqlite_immutable": args.sqlite_immutable,
            "raster_batch_size": args.raster_batch_size,
            "max_mosaic_tiles": args.max_mosaic_tiles,
            "writer_batch_trips": args.writer_batch_trips,
        },
        "filters": {
            "min_points": args.min_points, "min_total_time": args.min_total_time,
            "max_total_time": args.max_total_time, "min_distance_km": args.min_distance_km,
            "max_overall_speed_kmh": args.max_overall_speed_kmh,
            "max_target_timestamp_diff": args.max_target_timestamp_diff, "max_len": args.max_len,
        },
    }
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(metadata["stats"], ensure_ascii=False, indent=2))
    print(f"dataset: {out}")
    print(f"Hydra: dataset.data_dir={out}")
    print("storage: HDF5 (3 split files; no images/ directory)")
    print("speed channel: OFF and not stored (target-leakage safe)")
    return 0


def make_parser():
    p = argparse.ArgumentParser(
        description="Build inode-efficient HDF5 raster DeepIST data from Abakan-format trips + raster MBTiles."
    )
    p.add_argument("--trips", required=True, help="CSV or ZIP with Id,Coordinates,OSMids,Timestamps,Total_time")
    p.add_argument("--raster-mbtiles", required=True, help="separate raster .mbtiles file")
    p.add_argument("--out-dir", required=True)

    p.add_argument("--window-size-km", type=float, default=0.5)
    p.add_argument("--image-size", type=int, default=100)
    p.add_argument("--path-width", type=int, default=1)
    p.add_argument("--viewport-mode", choices=["metric", "legacy"], default="metric")
    p.add_argument("--viewport-scale", type=float, default=1.0)
    p.add_argument("--map-channel-mode", choices=["luma", "blue", "nonblack"], default="luma")
    p.add_argument("--map-threshold", type=int, default=8)
    p.add_argument("--max-speed-kmh", type=float, default=150.0,
                   help="kept for renderer API compatibility; speed channel is always OFF")

    p.add_argument("--zoom", type=int, default=None, help="requested MBTiles zoom; default=max available")
    p.add_argument("--mbtiles-scheme", choices=["auto", "xyz", "tms"], default="auto")
    p.add_argument("--tile-cache", type=int, default=512)
    p.add_argument("--sqlite-mmap-mb", type=int, default=1024)
    p.add_argument("--sqlite-cache-mb", type=int, default=64)
    p.add_argument("--sqlite-immutable", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--raster-batch-size", type=int, default=16)
    p.add_argument("--max-mosaic-tiles", type=int, default=64)

    p.add_argument("--h5-compression", choices=["gzip", "lzf", "none"], default="gzip",
                   help="gzip gives the smallest datasets; lzf is faster; none is fastest/largest")
    p.add_argument("--gzip-level", type=int, default=1, help="gzip level 0..9; level 1 is a good speed/size tradeoff")
    p.add_argument("--h5-chunk-images", type=int, default=16,
                   help="number of 100x100x2 frames per HDF5 chunk")
    p.add_argument("--writer-batch-trips", type=int, default=128,
                   help="parent-process trip buffer before each HDF5 append")

    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--test-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=12)
    p.add_argument("--split-csv", default=None)
    p.add_argument("--require-split-csv", action="store_true")

    p.add_argument("--min-points", type=int, default=2)
    p.add_argument("--min-total-time", type=float, default=1.0)
    p.add_argument("--max-total-time", type=float, default=0.0, help="0 disables")
    p.add_argument("--min-distance-km", type=float, default=0.001)
    p.add_argument("--max-overall-speed-kmh", type=float, default=200.0, help="0 disables")
    p.add_argument("--max-target-timestamp-diff", type=float, default=5.0,
                   help="allowed abs((last_ts-first_ts)-Total_time), seconds; <0 disables")
    p.add_argument("--max-len", type=int, default=0,
                   help="0 = no builder cap; Hydra reads actual stats.max_len from metadata")

    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--worker-chunksize", type=int, default=1)
    p.add_argument("--mp-start-method", choices=["auto", "fork", "spawn", "forkserver"], default="auto")
    p.add_argument("--limit", type=int, default=0, help="0 = all trips")
    p.add_argument("--print-every", type=int, default=1000)
    p.add_argument("--overwrite", action="store_true")
    return p


def main():
    args = make_parser().parse_args()
    if not 0 <= args.gzip_level <= 9:
        raise ValueError("--gzip-level must be in [0,9]")
    if args.h5_chunk_images < 1:
        raise ValueError("--h5-chunk-images must be >= 1")
    if args.writer_batch_trips < 1:
        raise ValueError("--writer-batch-trips must be >= 1")
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())
