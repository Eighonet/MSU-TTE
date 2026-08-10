from __future__ import annotations

"""Read-only Mapbox Vector Tile (MVT/PBF) MBTiles renderer for DeepI2T.

Important: this module is a *data adapter*, not a learned model component.
DeepI2T 2019 requires a 3x436x373 morphological-layout tensor before its
ConvNet.  Vector MBTiles are decoded and deterministically drawn to that tensor
in memory; no PNG/JPEG/raster-MBTiles files are required or written.

The MVT protobuf decoder below implements only the published Tile schema fields
needed for geometry/properties.  This keeps DataSphere dependencies small and
avoids requiring GDAL/Mapnik/mapbox-vector-tile.
"""

from collections import OrderedDict
from functools import lru_cache
from dataclasses import dataclass
import gzip
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import struct
import warnings
import zlib
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer


TILE = 256
ORIGIN_SHIFT = 20037508.342789244


# -------------------------- minimal protobuf / MVT --------------------------

def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    value = 0
    shift = 0
    n = len(buf)
    while True:
        if pos >= n:
            raise ValueError("Truncated protobuf varint")
        b = buf[pos]
        pos += 1
        value |= (b & 0x7F) << shift
        if not (b & 0x80):
            return value, pos
        shift += 7
        if shift > 70:
            raise ValueError("Invalid protobuf varint")


def _zigzag(v: int) -> int:
    return (v >> 1) ^ (-(v & 1))


def _iter_fields(buf: bytes) -> Iterator[tuple[int, int, Any]]:
    pos = 0
    n = len(buf)
    while pos < n:
        key, pos = _read_varint(buf, pos)
        field_no = key >> 3
        wire = key & 7
        if field_no <= 0:
            raise ValueError("Invalid protobuf field number")
        if wire == 0:
            val, pos = _read_varint(buf, pos)
            yield field_no, wire, val
        elif wire == 1:
            if pos + 8 > n:
                raise ValueError("Truncated fixed64")
            yield field_no, wire, buf[pos:pos+8]
            pos += 8
        elif wire == 2:
            size, pos = _read_varint(buf, pos)
            end = pos + size
            if end > n:
                raise ValueError("Truncated length-delimited field")
            yield field_no, wire, buf[pos:end]
            pos = end
        elif wire == 5:
            if pos + 4 > n:
                raise ValueError("Truncated fixed32")
            yield field_no, wire, buf[pos:pos+4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")


def _packed_varints(raw: bytes) -> list[int]:
    vals: list[int] = []
    pos = 0
    while pos < len(raw):
        v, pos = _read_varint(raw, pos)
        vals.append(v)
    return vals


def _parse_value(raw: bytes) -> Any:
    # vector_tile.proto Value: string=1 float=2 double=3 int=4 uint=5 sint=6 bool=7
    out: Any = None
    for field, wire, value in _iter_fields(raw):
        if field == 1 and wire == 2:
            out = bytes(value).decode("utf-8", errors="replace")
        elif field == 2 and wire == 5:
            out = struct.unpack("<f", bytes(value))[0]
        elif field == 3 and wire == 1:
            out = struct.unpack("<d", bytes(value))[0]
        elif field == 4 and wire == 0:
            # int64 protobuf varint; negative values are encoded as 10-byte two's complement.
            out = int(value if value < (1 << 63) else value - (1 << 64))
        elif field == 5 and wire == 0:
            out = int(value)
        elif field == 6 and wire == 0:
            out = _zigzag(int(value))
        elif field == 7 and wire == 0:
            out = bool(value)
    return out


def _decode_geometry(commands: Sequence[int]) -> list[list[tuple[int, int]]]:
    x = 0
    y = 0
    i = 0
    paths: list[list[tuple[int, int]]] = []
    current: Optional[list[tuple[int, int]]] = None
    while i < len(commands):
        cmd_int = int(commands[i]); i += 1
        cmd = cmd_int & 0x7
        count = cmd_int >> 3
        if count <= 0:
            raise ValueError("Invalid MVT geometry command count")
        if cmd in (1, 2):  # MoveTo / LineTo
            for _ in range(count):
                if i + 1 >= len(commands):
                    raise ValueError("Truncated MVT geometry")
                x += _zigzag(int(commands[i])); y += _zigzag(int(commands[i+1])); i += 2
                if cmd == 1:
                    current = [(x, y)]
                    paths.append(current)
                else:
                    if current is None:
                        raise ValueError("MVT LineTo before MoveTo")
                    current.append((x, y))
        elif cmd == 7:  # ClosePath
            for _ in range(count):
                if current and len(current) >= 2 and current[-1] != current[0]:
                    current.append(current[0])
        else:
            raise ValueError(f"Unsupported MVT geometry command {cmd}")
    return paths


def decode_mvt(tile_bytes: bytes) -> list[dict[str, Any]]:
    """Decode an MVT tile into layers with local tile-grid coordinates."""
    if tile_bytes[:2] == b"\x1f\x8b":
        tile_bytes = gzip.decompress(tile_bytes)
    elif len(tile_bytes) >= 2 and tile_bytes[0] == 0x78:
        # Some producers store a zlib stream rather than gzip/raw protobuf.
        try:
            tile_bytes = zlib.decompress(tile_bytes)
        except zlib.error:
            pass
    layers: list[dict[str, Any]] = []
    for field, wire, raw_layer in _iter_fields(tile_bytes):
        if field != 3 or wire != 2:
            continue
        name = ""
        extent = 4096
        version = None
        keys: list[str] = []
        values: list[Any] = []
        feature_raw: list[bytes] = []
        for lf, lw, lv in _iter_fields(bytes(raw_layer)):
            if lf == 1 and lw == 2:
                name = bytes(lv).decode("utf-8", errors="replace")
            elif lf == 2 and lw == 2:
                feature_raw.append(bytes(lv))
            elif lf == 3 and lw == 2:
                keys.append(bytes(lv).decode("utf-8", errors="replace"))
            elif lf == 4 and lw == 2:
                values.append(_parse_value(bytes(lv)))
            elif lf == 5 and lw == 0:
                extent = int(lv)
            elif lf == 15 and lw == 0:
                version = int(lv)

        features: list[dict[str, Any]] = []
        for fr in feature_raw:
            fid: Optional[int] = None
            tags: list[int] = []
            geom_type = 0
            geom_cmds: list[int] = []
            for ff, fw, fv in _iter_fields(fr):
                if ff == 1 and fw == 0:
                    fid = int(fv)
                elif ff == 2:
                    if fw == 2:
                        tags.extend(_packed_varints(bytes(fv)))
                    elif fw == 0:
                        tags.append(int(fv))
                elif ff == 3 and fw == 0:
                    geom_type = int(fv)
                elif ff == 4:
                    if fw == 2:
                        geom_cmds.extend(_packed_varints(bytes(fv)))
                    elif fw == 0:
                        geom_cmds.append(int(fv))
            props: dict[str, Any] = {}
            for j in range(0, len(tags) - 1, 2):
                ki, vi = tags[j], tags[j+1]
                if ki < len(keys) and vi < len(values):
                    props[keys[ki]] = values[vi]
            features.append({
                "id": fid,
                "type": geom_type,  # 1 point, 2 line, 3 polygon
                "properties": props,
                "geometry": _decode_geometry(geom_cmds),
            })
        layers.append({"name": name, "extent": extent, "version": version, "features": features})
    return layers


# ------------------------------- visual style -------------------------------

@dataclass(frozen=True)
class DrawStyle:
    z: int
    fill: Optional[tuple[int, int, int]] = None
    line: Optional[tuple[int, int, int]] = None
    width: float = 1.0
    casing: Optional[tuple[int, int, int]] = None
    casing_extra: float = 1.5
    point: Optional[tuple[int, int, int]] = None
    radius: float = 1.5


_BG = (242, 239, 233)
_WATER = (170, 211, 223)
_GREEN = (205, 230, 190)
_BUILDING = (216, 207, 198)
_ROAD_CASE = (215, 205, 190)
_ROAD_MAJOR = (245, 185, 105)
_ROAD_MEDIUM = (250, 221, 150)
_ROAD_MINOR = (255, 255, 255)
_RAIL = (135, 135, 135)
_BOUNDARY = (170, 120, 170)
_WATERWAY = (115, 180, 205)
_DEFAULT_LINE = (170, 170, 165)
_DEFAULT_POINT = (120, 120, 115)


def _tokens(layer: str, props: Mapping[str, Any]) -> str:
    vals = [layer]
    for k in ("class", "subclass", "type", "kind", "highway", "railway", "natural", "landuse", "waterway"):
        if k in props and props[k] is not None:
            vals.append(str(props[k]))
    return " ".join(vals).lower().replace("_", "-")


def osm_morphology_style(layer: str, props: Mapping[str, Any], geom_type: int) -> Optional[DrawStyle]:
    """Schema-tolerant, label-free OSM-like morphology style.

    The IJCAI paper specifies OSM/Leaflet morphological layout imagery but does
    not publish the exact tile provider/style JSON.  Therefore this style is an
    explicit data-layer approximation, while tensor dimensions and model logic
    remain paper-faithful.  Users can replace this function with a renderer for
    their exact vector-tile style without changing DeepI2T itself.
    """
    t = _tokens(layer, props)

    if geom_type == 3:  # polygons first
        if any(k in t for k in ("water", "river", "lake", "ocean", "reservoir")):
            return DrawStyle(10, fill=_WATER)
        if any(k in t for k in ("park", "grass", "wood", "forest", "green", "cemetery", "recreation")):
            return DrawStyle(20, fill=_GREEN)
        if "building" in t:
            return DrawStyle(35, fill=_BUILDING)
        if any(k in t for k in ("landuse", "landcover")):
            return DrawStyle(15, fill=(232, 228, 216))
        return None

    if geom_type == 2:
        if any(k in t for k in ("motorway", "trunk", "expressway")):
            return DrawStyle(80, line=_ROAD_MAJOR, width=4.0, casing=_ROAD_CASE, casing_extra=2.2)
        if "primary" in t:
            return DrawStyle(78, line=_ROAD_MAJOR, width=3.4, casing=_ROAD_CASE, casing_extra=1.8)
        if "secondary" in t:
            return DrawStyle(76, line=_ROAD_MEDIUM, width=2.8, casing=_ROAD_CASE, casing_extra=1.5)
        if any(k in t for k in ("tertiary", "street", "road", "transportation")):
            return DrawStyle(74, line=_ROAD_MINOR, width=2.0, casing=_ROAD_CASE, casing_extra=1.0)
        if any(k in t for k in ("rail", "railway")):
            return DrawStyle(65, line=_RAIL, width=1.2)
        if any(k in t for k in ("waterway", "river", "stream", "canal")):
            return DrawStyle(60, line=_WATERWAY, width=1.4)
        if "boundary" in t:
            return DrawStyle(50, line=_BOUNDARY, width=0.8)
        return DrawStyle(45, line=_DEFAULT_LINE, width=0.7)

    if geom_type == 1:
        # Labels/glyphs are intentionally not invented. Small structural POIs
        # can still contribute a weak point signal if present in the tileset.
        return DrawStyle(90, point=_DEFAULT_POINT, radius=1.0)
    return None


# ------------------------------- MBTiles I/O --------------------------------

class VectorMBTilesReader:
    def __init__(
        self,
        path: str | Path,
        zoom: Optional[int] = None,
        allow_missing: bool = False,
        style_profile: str = "osm_morphology",
        cache_tiles: int = 64,
    ):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.conn = sqlite3.connect(f"file:{self.path}?mode=ro&immutable=1", uri=True)
        self.meta = self._metadata()
        fmt = self.meta.get("format", "pbf").lower()
        if fmt not in {"pbf", "mvt", "vector", "application/x-protobuf"}:
            raise ValueError(
                f"Expected vector MBTiles (metadata format=pbf/mvt), got format={fmt!r}. "
                "Raster MBTiles are deliberately unsupported in this project."
            )
        self.scheme = self.meta.get("scheme", "tms").lower()
        if self.scheme not in {"tms", "xyz"}:
            self.scheme = "tms"
        self.zoom = int(zoom) if zoom is not None else self._max_zoom()
        self.allow_missing = bool(allow_missing)
        self.cache_tiles = max(0, int(cache_tiles))
        self._decoded_cache: OrderedDict[tuple[int, int], list[dict[str, Any]]] = OrderedDict()
        self._missing_tiles_seen: set[tuple[int, int, int]] = set()
        self._missing_tile_requests = 0
        self._warned_missing = False
        if style_profile != "osm_morphology":
            raise ValueError("Only style_profile=osm_morphology is bundled; add an explicit renderer for other styles.")
        self.style_profile = style_profile

    def _metadata(self) -> Dict[str, str]:
        try:
            rows = self.conn.execute("SELECT name, value FROM metadata").fetchall()
            return {str(k): str(v) for k, v in rows}
        except sqlite3.OperationalError:
            return {}

    def _max_zoom(self) -> int:
        row = self.conn.execute("SELECT MAX(zoom_level) FROM tiles").fetchone()
        if row is None or row[0] is None:
            raise ValueError(f"No tiles found in {self.path}")
        return int(row[0])

    def _world_pixel(self, mx: float, my: float) -> tuple[float, float]:
        world = TILE * (2 ** self.zoom)
        px = (mx + ORIGIN_SHIFT) / (2 * ORIGIN_SHIFT) * world
        py = (ORIGIN_SHIFT - my) / (2 * ORIGIN_SHIFT) * world
        return px, py

    def _tile_bytes(self, tx: int, ty_xyz: int) -> Optional[bytes]:
        n = 2 ** self.zoom
        if tx < 0 or tx >= n or ty_xyz < 0 or ty_xyz >= n:
            return None
        row = (n - 1 - ty_xyz) if self.scheme == "tms" else ty_xyz
        rec = self.conn.execute(
            "SELECT tile_data FROM tiles WHERE zoom_level=? AND tile_column=? AND tile_row=?",
            (self.zoom, tx, row),
        ).fetchone()
        return None if rec is None else bytes(rec[0])

    def _decoded_tile(self, tx: int, ty_xyz: int) -> Optional[list[dict[str, Any]]]:
        key = (int(tx), int(ty_xyz))
        if key in self._decoded_cache:
            decoded = self._decoded_cache.pop(key)
            self._decoded_cache[key] = decoded
            return decoded
        blob = self._tile_bytes(*key)
        if blob is None:
            return None
        decoded = decode_mvt(blob)
        if self.cache_tiles > 0:
            self._decoded_cache[key] = decoded
            while len(self._decoded_cache) > self.cache_tiles:
                self._decoded_cache.popitem(last=False)
        return decoded

    def inspect(self) -> dict[str, Any]:
        row = self.conn.execute(
            "SELECT zoom_level, tile_column, tile_row, tile_data FROM tiles WHERE zoom_level=? LIMIT 1",
            (self.zoom,),
        ).fetchone()
        layers: list[dict[str, Any]] = []
        if row is not None:
            decoded = decode_mvt(bytes(row[3]))
            layers = [
                {
                    "name": l["name"],
                    "extent": l["extent"],
                    "version": l["version"],
                    "feature_count_in_sample": len(l["features"]),
                }
                for l in decoded
            ]
        return {
            "path": str(self.path),
            "metadata": self.meta,
            "scheme": self.scheme,
            "selected_zoom": self.zoom,
            "sample_layers": layers,
        }

    def check_mercator_bbox(self, bbox_3857: tuple[float, float, float, float]) -> dict[str, Any]:
        minx, miny, maxx, maxy = bbox_3857
        left, top = self._world_pixel(minx, maxy)
        right, bottom = self._world_pixel(maxx, miny)
        tx0, ty0 = math.floor(left / TILE), math.floor(top / TILE)
        tx1, ty1 = math.floor((right - 1e-9) / TILE), math.floor((bottom - 1e-9) / TILE)
        missing: list[tuple[int, int, int]] = []
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                if self._tile_bytes(tx, ty) is None:
                    missing.append((self.zoom, tx, ty))
        return {"tile_count": (tx1-tx0+1)*(ty1-ty0+1), "missing": missing}

    @staticmethod
    def _map_paths(paths: Sequence[Sequence[tuple[int, int]]], extent: int, ox: int, oy: int) -> list[list[tuple[float, float]]]:
        scale = TILE / float(extent or 4096)
        return [[(ox + x * scale, oy + y * scale) for x, y in path] for path in paths]

    def _draw_tile(self, decoded_layers: Sequence[Mapping[str, Any]], ox: int, oy: int, canvas: Image.Image) -> None:
        draw = ImageDraw.Draw(canvas)
        commands: list[tuple[int, DrawStyle, int, list[list[tuple[float, float]]]]] = []
        for layer in decoded_layers:
            lname = str(layer["name"])
            extent = int(layer["extent"] or 4096)
            for feat in layer["features"]:
                style = osm_morphology_style(lname, feat["properties"], int(feat["type"]))
                if style is None:
                    continue
                paths = self._map_paths(feat["geometry"], extent, ox, oy)
                commands.append((style.z, style, int(feat["type"]), paths))
        commands.sort(key=lambda x: x[0])
        for _, st, gtype, paths in commands:
            if gtype == 3 and st.fill is not None:
                for path in paths:
                    if len(path) >= 3:
                        draw.polygon(path, fill=st.fill)
            elif gtype == 2 and st.line is not None:
                for path in paths:
                    if len(path) >= 2:
                        if st.casing is not None:
                            draw.line(path, fill=st.casing, width=max(1, int(round(st.width + st.casing_extra))), joint="curve")
                        draw.line(path, fill=st.line, width=max(1, int(round(st.width))), joint="curve")
            elif gtype == 1 and st.point is not None:
                r = st.radius
                for path in paths:
                    for x, y in path:
                        draw.ellipse((x-r, y-r, x+r, y+r), fill=st.point)

    def render_mercator_bbox(
        self,
        bbox_3857: tuple[float, float, float, float],
        out_width: int,
        out_height: int,
    ) -> np.ndarray:
        minx, miny, maxx, maxy = bbox_3857
        left, top = self._world_pixel(minx, maxy)
        right, bottom = self._world_pixel(maxx, miny)
        tx0 = math.floor(left / TILE); ty0 = math.floor(top / TILE)
        tx1 = math.floor((right - 1e-9) / TILE); ty1 = math.floor((bottom - 1e-9) / TILE)
        canvas = Image.new("RGB", ((tx1-tx0+1)*TILE, (ty1-ty0+1)*TILE), _BG)
        missing: list[tuple[int, int, int]] = []
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                decoded = self._decoded_tile(tx, ty)
                if decoded is None:
                    missing.append((self.zoom, tx, ty))
                    continue
                self._draw_tile(decoded, (tx-tx0)*TILE, (ty-ty0)*TILE, canvas)
        if missing:
            if not self.allow_missing:
                raise RuntimeError(f"Vector MBTiles does not cover requested bbox; first missing tiles: {missing[:5]}")
            self._missing_tile_requests += len(missing)
            self._missing_tiles_seen.update(missing)
            if not self._warned_missing:
                warnings.warn(
                    "Vector MBTiles has uncovered tiles; allow_missing_tiles=true, so those "
                    f"areas are rendered as background. First missing tiles: {missing[:5]}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._warned_missing = True
        # Use floor/ceil rather than round so a geographically small bbox never
        # collapses to a zero-pixel crop at a low source zoom. At normal city
        # vector zooms (typically >=14) this is equivalent up to subpixel edge
        # placement and avoids silent all-black tensors.
        cl = int(math.floor(left - tx0*TILE))
        ct = int(math.floor(top - ty0*TILE))
        cr = int(math.ceil(right - tx0*TILE))
        cb = int(math.ceil(bottom - ty0*TILE))
        cr = max(cr, cl + 1); cb = max(cb, ct + 1)
        crop = (cl, ct, cr, cb)
        im = canvas.crop(crop).resize((int(out_width), int(out_height)), Image.Resampling.BICUBIC)
        return np.asarray(im, dtype=np.uint8)

    def missing_stats(self) -> dict[str, Any]:
        """Per-reader diagnostics; with DataLoader workers these stats are per process."""
        return {
            "missing_tile_requests": int(self._missing_tile_requests),
            "unique_missing_tiles": int(len(self._missing_tiles_seen)),
            "examples": sorted(self._missing_tiles_seen)[:10],
        }

    def close(self) -> None:
        self._decoded_cache.clear()
        try:
            self.conn.close()
        except Exception:
            pass



@lru_cache(maxsize=16)
def _metric_to_mercator_transformer(metric_epsg: int) -> Transformer:
    return Transformer.from_crs(f"EPSG:{int(metric_epsg)}", "EPSG:3857", always_xy=True)


def metric_bbox_to_mercator(bbox_metric: Sequence[float], metric_epsg: int) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = map(float, bbox_metric)
    t = _metric_to_mercator_transformer(int(metric_epsg))
    pts = [t.transform(x0, y0), t.transform(x0, y1), t.transform(x1, y0), t.transform(x1, y1)]
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


class GridVectorMapProvider:
    """Per-process, read-only renderer with a bounded in-RAM LRU tensor cache."""
    def __init__(
        self,
        mbtiles_path: str | Path,
        grid_meta: Mapping[str, Any],
        *,
        zoom: Optional[int],
        width: int = 373,
        height: int = 436,
        allow_missing: bool = False,
        cache_grids: int = 256,
        cache_tiles: int = 64,
        style_profile: str = "osm_morphology",
    ):
        self.mbtiles_path = str(Path(mbtiles_path).resolve())
        self.grid_meta = dict(grid_meta)
        self.zoom = None if zoom is None else int(zoom)
        self.width = int(width); self.height = int(height)
        self.allow_missing = bool(allow_missing)
        self.cache_grids = max(0, int(cache_grids))
        self.cache_tiles = max(0, int(cache_tiles))
        self.style_profile = style_profile
        self._reader: Optional[VectorMBTilesReader] = None
        self._reader_pid: Optional[int] = None
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_reader"] = None; d["_reader_pid"] = None; d["_cache"] = OrderedDict()
        return d

    def _get_reader(self) -> VectorMBTilesReader:
        pid = os.getpid()
        if self._reader is None or self._reader_pid != pid:
            if self._reader is not None:
                self._reader.close()
            self._reader = VectorMBTilesReader(
                self.mbtiles_path,
                zoom=self.zoom,
                allow_missing=self.allow_missing,
                style_profile=self.style_profile,
                cache_tiles=self.cache_tiles,
            )
            self._reader_pid = pid
            self._cache.clear()
        return self._reader

    def _bbox_metric(self, gid: int) -> tuple[float, float, float, float]:
        nx = int(self.grid_meta["nx"])
        iy, ix = divmod(int(gid), nx)
        if ix < 0 or iy < 0 or ix >= nx or iy >= int(self.grid_meta["ny"]):
            raise IndexError(f"grid id outside extent: {gid}")
        cell = float(self.grid_meta["cell_m"])
        x0 = float(self.grid_meta["origin_x"]) + ix*cell
        y0 = float(self.grid_meta["origin_y"]) + iy*cell
        return x0, y0, x0+cell, y0+cell

    def get_chw_u8(self, gid: int) -> np.ndarray:
        gid = int(gid)
        if gid in self._cache:
            arr = self._cache.pop(gid)
            self._cache[gid] = arr
            return arr
        bbox3857 = metric_bbox_to_mercator(self._bbox_metric(gid), int(self.grid_meta["crs_epsg"]))
        hwc = self._get_reader().render_mercator_bbox(bbox3857, self.width, self.height)
        if hwc.shape != (self.height, self.width, 3):
            raise RuntimeError(f"Renderer produced {hwc.shape}, expected {(self.height,self.width,3)}")
        arr = np.transpose(hwc, (2, 0, 1)).copy()
        if self.cache_grids > 0:
            self._cache[gid] = arr
            while len(self._cache) > self.cache_grids:
                self._cache.popitem(last=False)
        return arr
