"""Raster keys and crop centers from the unique2 preparation recipe."""

import numpy as np


def global_pixels(coords, zoom):
    lon = coords[:, 0].astype(np.float64, copy=False)
    lat = np.clip(coords[:, 1].astype(np.float64, copy=False), -85.05112878, 85.05112878)
    world = float(2 ** int(zoom) * 256)
    x = (lon + 180.0) / 360.0 * world
    lat_rad = np.radians(lat)
    y = (1.0 - np.arcsinh(np.tan(lat_rad)) / np.pi) / 2.0 * world
    return x, y, world


def crop_keys(coords, zoom, window):
    """Pack the two signed pixel coordinates of each crop origin into a key."""
    x, y, _ = global_pixels(coords, zoom)
    left = np.floor(x - int(window) / 2).astype(np.int64)
    top = np.floor(y - int(window) / 2).astype(np.int64)
    int32 = np.iinfo(np.int32)
    if (left.min(initial=0) < int32.min or left.max(initial=0) > int32.max
            or top.min(initial=0) < int32.min or top.max(initial=0) > int32.max):
        raise ValueError('Raster crop origin does not fit int32')
    return ((left.astype(np.uint64) & np.uint64(0xFFFFFFFF)) << np.uint64(32)) | (
        top.astype(np.uint64) & np.uint64(0xFFFFFFFF))


def tile_keys(coords, zoom):
    x, y, _ = global_pixels(coords, zoom)
    limit = 2 ** int(zoom)
    tile_x = np.floor(x / 256).astype(np.int64) % limit
    tile_y = np.clip(np.floor(y / 256).astype(np.int64), 0, limit - 1)
    return (tile_x.astype(np.uint64) << np.uint64(32)) | tile_y.astype(np.uint64)


def tile_centres(keys, zoom):
    tile_x = (keys >> np.uint64(32)).astype(np.float64)
    tile_y = (keys & np.uint64(0xFFFFFFFF)).astype(np.float64)
    world = float(2 ** int(zoom) * 256)
    pixel_x = (tile_x + 0.5) * 256.0
    pixel_y = (tile_y + 0.5) * 256.0
    lon = pixel_x / world * 360.0 - 180.0
    mercator = np.pi * (1.0 - 2.0 * pixel_y / world)
    lat = np.degrees(np.arctan(np.sinh(mercator)))
    return np.stack([lon, lat], axis=1).astype(np.float32)
