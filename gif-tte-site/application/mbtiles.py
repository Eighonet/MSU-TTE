import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path


class MBTiles:
    """Read MBTiles and expose tiles using XYZ coordinates."""

    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        file_info = self.path.stat()
        stamp = f'{self.path}:{file_info.st_size}:{file_info.st_mtime_ns}'
        self.revision = sha256(stamp.encode()).hexdigest()[:16]
        self.uri = self.path.as_uri() + '?mode=ro'
        try:
            with closing(sqlite3.connect(self.uri, uri=True)) as db:
                metadata = dict(db.execute('SELECT name, value FROM metadata'))
                format_name = metadata.get('format', '').lower()
                self.vector = format_name == 'pbf'
                self.mimetype = {
                    'png': 'image/png', 'jpg': 'image/jpeg', 'jpeg': 'image/jpeg', 'webp': 'image/webp',
                    'pbf': 'application/vnd.mapbox-vector-tile',
                }.get(format_name)
                if not self.mimetype:
                    raise ValueError('Ожидаются MBTiles с тайлами PNG, JPEG, WebP или MVT (PBF).')
                minzoom = metadata.get('minzoom')
                maxzoom = metadata.get('maxzoom')
                if minzoom is None or maxzoom is None:
                    minzoom, maxzoom = db.execute('SELECT min(zoom_level), max(zoom_level) FROM tiles').fetchone()
                else:
                    # Validate the tile schema without reading the images.
                    db.execute('SELECT zoom_level, tile_column, tile_row, tile_data FROM tiles LIMIT 0')
                self.minzoom, self.maxzoom = int(minzoom), int(maxzoom)
                if not 0 <= self.minzoom <= self.maxzoom <= 30:
                    raise ValueError('Некорректный диапазон масштабов MBTiles.')

                self.bounds = None
                if metadata.get('bounds'):
                    west, south, east, north = map(float, metadata['bounds'].split(','))
                    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
                        raise ValueError('Некорректные границы покрытия MBTiles.')
                    self.bounds = (west, south, east, north)
        except (sqlite3.Error, ValueError, TypeError) as error:
            raise ValueError(f'{self.path}: {error}') from error

    def map_config(self):
        return {'type': 'vector' if self.vector else 'raster',
                'minzoom': self.minzoom, 'maxzoom': self.maxzoom, 'bounds': self.bounds,
                'revision': self.revision}

    def read(self, zoom, x, y):
        if not self.minzoom <= zoom <= self.maxzoom:
            return None
        size = 1 << zoom
        if not (0 <= x < size and 0 <= y < size):
            return None
        # The browser uses XYZ (north to south); MBTiles stores Y in TMS order.
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            row = db.execute(
                'SELECT tile_data FROM tiles WHERE zoom_level = ? AND tile_column = ? AND tile_row = ?',
                (zoom, x, size - 1 - y),
            ).fetchone()
        return row[0] if row else None
