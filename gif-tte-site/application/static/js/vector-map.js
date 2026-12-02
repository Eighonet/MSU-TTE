// Colors, line widths (CSS pixels at z14), and visibility for the vector basemap.
const vectorMapStyle = {
    background: '#f6f4ed',
    areas: {
        land: {color: '#ece9df', minZoom: 0},
        industrial: {color: '#e6e3e5', minZoom: 0},
        green: {color: '#dbe7d4', minZoom: 0},
        water: {color: '#b8d9e6', minZoom: 0},
        building: {color: '#d8cdbd', minZoom: 14},
    },
    lines: {
        stream: {color: '#8bbbcf', width: 1.5, minZoom: 0},
        rail: {color: '#8b8c92', width: 1.15, minZoom: 0, dash: [4, 3]},
        foot: {color: '#a9a498', width: 0.8, minZoom: 15, dash: [2, 2]},
        service: {color: '#fffcf7', casing: '#dad5c9', width: 1, minZoom: 14},
        local: {color: '#fffdf9', casing: '#d6cfc1', width: 1.9, minZoom: 0},
        main: {color: '#fff0d1', casing: '#d0bb95', width: 3.4, minZoom: 0},
        major: {color: '#f6ddab', casing: '#c3a77a', width: 4.8, minZoom: 0},
    },
    labels: {
        place: {color: '#263943', font: '600 14px system-ui', minZoom: 0},
        major: {color: '#504c46', font: '600 11px system-ui', minZoom: 13},
        local: {color: '#504c46', font: '11px system-ui', minZoom: 15},
    },
};

const majorHighways = new Set(['motorway', 'trunk', 'primary']);
const mainHighways = new Set(['secondary', 'tertiary']);
const footHighways = new Set(['footway', 'path', 'cycleway', 'steps', 'pedestrian', 'bridleway']);
const serviceHighways = new Set(['service', 'track']);
const greenLand = new Set(['forest', 'grass', 'meadow', 'recreation_ground', 'village_green', 'orchard', 'cemetery']);
const greenNature = new Set(['wood', 'scrub', 'grassland', 'heath', 'wetland']);
const namedPlaces = new Set(['city', 'town', 'village', 'suburb', 'hamlet', 'neighbourhood']);

function vectorStyleGroup({type, properties: p}) {
    if (type === 3) {
        if (p.natural === 'water' || p.landuse === 'reservoir' || p.landuse === 'basin') return 'water';
        if (p.building && p.building !== 'no') return 'building';
        if (greenLand.has(p.landuse) || greenNature.has(p.natural) || p.leisure) return 'green';
        if (p.landuse === 'industrial' || p.landuse === 'railway') return 'industrial';
        if (p.landuse) return 'land';
    } else if (type === 2) {
        if (p.highway) {
            const road = p.highway.replace(/_link$/, '');
            if (majorHighways.has(road)) return 'major';
            if (mainHighways.has(road)) return 'main';
            if (footHighways.has(road)) return 'foot';
            if (serviceHighways.has(road)) return 'service';
            if (road !== 'proposed' && road !== 'construction') return 'local';
        }
        if (p.railway && p.railway !== 'abandoned') return 'rail';
        if (p.waterway) return 'stream';
    }
    return null;
}

const cyrillic = [...'абвгдеёжзийклмнопрстуфхцчшщъыьэюя'];
const latin = ['a', 'b', 'v', 'g', 'd', 'e', 'yo', 'zh', 'z', 'i', 'y', 'k', 'l', 'm',
    'n', 'o', 'p', 'r', 's', 't', 'u', 'f', 'kh', 'ts', 'ch', 'sh', 'shch', '', 'y', '', 'e', 'yu', 'ya'];
const letterNames = new Map(cyrillic.map((letter, index) => [letter, latin[index]]));
const roadTerms = {улица: 'Street', проспект: 'Avenue', переулок: 'Lane', проезд: 'Drive',
    бульвар: 'Boulevard', шоссе: 'Highway', набережная: 'Embankment', площадь: 'Square'};

// The GDAL export can store localized OSM names together in an HSTORE string.
const localizedMapTag = /(?:^|,)\s*"(name:en|name_en|name:latin|name:zh-Latn|name:pinyin|int_name)"\s*=>\s*"((?:\\.|[^"\\])*)"/g;

function englishMapName(properties) {
    const names = new Map();
    for (const [, key, value] of (properties.other_tags || '').matchAll(localizedMapTag)) {
        names.set(key, value.replace(/\\(["\\])/g, '$1'));
    }
    const displayable = (value) => typeof value === 'string' && value && !/\p{Script=Han}/u.test(value);
    const name = [...vectorNameKeys.flatMap((key) => [properties[key], names.get(key)]), properties.name].find(displayable);
    if (!name) return '';
    const words = name.split(' ');
    const title = roadTerms[words[0].toLowerCase()];
    if (title && words.length > 1) {
        words.shift();
        words.push(title);
    } else {
        const last = words.length - 1;
        words[last] = roadTerms[words[last].toLowerCase()] || words[last];
    }
    return words.join(' ').replace(/[А-Яа-яЁё]/g, (letter) => {
        const lower = letter.toLowerCase();
        const mapped = letterNames.get(lower);
        return letter === lower ? mapped : mapped.charAt(0).toUpperCase() + mapped.slice(1);
    });
}

function vectorRoadLabel(paths, size, name, kind) {
    let best = null;
    for (const {points} of paths) {
        for (let i = 1; i < points.length; i++) {
            const [x0, y0] = points[i - 1], [x1, y1] = points[i];
            const x = (x0 + x1) / 2, y = (y0 + y1) / 2;
            if (x < 0 || x >= size || y < 0 || y >= size) continue;
            const length = Math.hypot(x1 - x0, y1 - y0);
            if (best && length <= best.length) continue;
            let angle = Math.atan2(y1 - y0, x1 - x0);
            if (angle > Math.PI / 2) angle -= Math.PI;
            if (angle < -Math.PI / 2) angle += Math.PI;
            best = {x, y, name, kind, angle, length};
        }
    }
    return best;
}

function prepareVectorMapTile(buffer, size) {
    const groups = new Map();
    const labels = [];
    for (const feature of decodeVectorTile(buffer)) {
        const group = vectorStyleGroup(feature);
        const roadLabel = group === 'major' || group === 'main' || group === 'local';
        const placeLabel = feature.type === 1 && namedPlaces.has(feature.properties.place);
        const name = roadLabel || placeLabel ? englishMapName(feature.properties) : '';
        if (!group && !name) continue;
        const minPoints = feature.type === 3 ? 3 : feature.type;
        const geometry = vectorGeometry(feature.geometry, feature.extent, size)
            .filter(({points}) => points.length >= minPoints);
        if (!geometry.length) continue;
        if (group) {
            if (!groups.has(group)) groups.set(group, new Path2D());
            const drawing = groups.get(group);
            for (const {points, closed} of geometry) {
                drawing.moveTo(...points[0]);
                for (let i = 1; i < points.length; i++) drawing.lineTo(...points[i]);
                if (closed) drawing.closePath();
            }
        }
        if (!name) continue;
        if (roadLabel) {
            const label = vectorRoadLabel(geometry, size, name, group === 'local' ? 'local' : 'major');
            if (label) labels.push(label);
        } else if (placeLabel) {
            for (const {points: [[x, y]]} of geometry) {
                if (x >= 0 && x < size && y >= 0 && y < size) labels.push({x, y, name, kind: 'place', angle: 0});
            }
        }
    }
    return {groups, labels};
}

function drawVectorMapTile(context, tile, x, y, width, height, size, zoom) {
    const sx = width / size, sy = height / size;
    if (sx <= 0 || sy <= 0) return;
    context.save();
    context.beginPath();
    context.rect(x, y, width, height);
    context.clip();
    context.fillStyle = vectorMapStyle.background;
    context.fillRect(x, y, width, height);
    context.translate(x, y);
    context.scale(sx, sy);
    for (const [kind, style] of Object.entries(vectorMapStyle.areas)) {
        const path = tile.groups.get(kind);
        if (!path || zoom < style.minZoom) continue;
        context.fillStyle = style.color;
        context.fill(path);
    }
    const lineScale = Math.max(0.55, Math.min(3, 1.4 ** (zoom - 14))) / sx;
    const lines = Object.entries(vectorMapStyle.lines);
    for (const casing of [true, false]) {
        for (const [kind, style] of lines) {
            const path = tile.groups.get(kind);
            if (!path || zoom < style.minZoom || (casing && !style.casing)) continue;
            context.strokeStyle = casing ? style.casing : style.color;
            context.lineWidth = (style.width + (casing ? 1.2 : 0)) * lineScale;
            context.setLineDash((style.dash || []).map((length) => length * lineScale));
            context.stroke(path);
        }
    }
    context.restore();
}

function vectorTileLabels(tileLabels, x, y, width, height, size, zoom, labels) {
    const sx = width / size, sy = height / size;
    for (const label of tileLabels) {
        if (zoom >= vectorMapStyle.labels[label.kind].minZoom) {
            labels.push({...label, x: x + label.x * sx, y: y + label.y * sy,
                         length: label.length === undefined ? Infinity : label.length * sx});
        }
    }
}

function renderVectorBitmap(buffer, surface, tileSize, tileZoom, styleZoom, pixelRatio) {
    const size = tileSize * 2 ** (styleZoom - tileZoom);
    const pixels = Math.max(128, Math.min(1024, Math.round(size * pixelRatio)));
    surface.width = surface.height = pixels;
    const context = surface.getContext('2d');
    context.setTransform(pixels / size, 0, 0, pixels / size, 0, 0);
    context.lineCap = context.lineJoin = 'round';
    const tile = prepareVectorMapTile(buffer, tileSize);
    drawVectorMapTile(context, tile, 0, 0, size, size, tileSize, styleZoom);
    return tile.labels;
}

function drawVectorMapLabels(context, labels, width, height) {
    const ranks = {place: 0, major: 1, local: 2};
    const seen = new Set(), boxes = [];
    context.save();
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    for (const {x, y, name, kind, angle, length} of labels.sort((a, b) => ranks[a.kind] - ranks[b.kind])) {
        if (seen.has(name) || x < 0 || y < 0 || x >= width || y >= height) continue;
        const style = vectorMapStyle.labels[kind];
        context.font = style.font;
        const halfText = context.measureText(name).width / 2;
        if (length < halfText) continue;
        const dx = Math.abs(Math.cos(angle)), dy = Math.abs(Math.sin(angle));
        const rx = dx * halfText + dy * 8 + 4, ry = dy * halfText + dx * 8 + 4;
        if (boxes.some((box) => Math.abs(x - box.x) < rx + box.rx && Math.abs(y - box.y) < ry + box.ry)) continue;
        boxes.push({x, y, rx, ry});
        seen.add(name);
        context.save();
        context.translate(x, y);
        context.rotate(angle);
        context.lineWidth = 3.4;
        context.strokeStyle = vectorMapStyle.background;
        context.strokeText(name, 0, 0);
        context.fillStyle = style.color;
        context.fillText(name, 0, 0);
        context.restore();
    }
    context.restore();
}
