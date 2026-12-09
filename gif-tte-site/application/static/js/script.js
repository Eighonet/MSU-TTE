const cities = JSON.parse(document.querySelector('#cities').textContent);
const selector = document.querySelector('#city');
const compare = document.querySelector('#compare');
const statusText = document.querySelector('#status');
const results = document.querySelector('#results');
const canvas = document.querySelector('#map');
const context = canvas.getContext('2d');
const formatter = new Intl.NumberFormat('en-GB', {minimumFractionDigits: 1, maximumFractionDigits: 1});

const mercatorRadius = 6378137;
const halfWorld = Math.PI * mercatorRadius;
const worldWidth = 2 * halfWorld;
const degrees = 180 / Math.PI;
const tileSize = 256;
const routeColor = '#1676cf';
const tileCache = new Map();
const maxTilePixels = 16 * 1024 * 1024;
const roadChunkSize = 2048;
const view = {x: 0, y: 0, scale: 0.12, width: 1, height: 1};
let city, tileBounds, roads, bounds, drag, start, finish;
let tileFrame = 0;
let tilePixels = 0;
let vectorRequests = 0;
let routes = [];
let revision = 0;
let cityRevision = 0;
let mapReady = false;
let roadWindow = null;
let roadScale = 0;
let roadPending = false;
let roadTimer;
let busy = false;
let redrawPending = false;
const hint = 'Click the map to set a start and destination.';

function project(lng, lat) {
    const latitude = Math.max(-85.0511287798, Math.min(85.0511287798, lat));
    return [mercatorRadius * lng / degrees, mercatorRadius * Math.asinh(Math.tan(latitude / degrees))];
}

function toScreen([x, y]) {
    return [(x - view.x) * view.scale + view.width / 2, (view.y - y) * view.scale + view.height / 2];
}

function fromScreen(x, y) {
    return [(x - view.width / 2) / view.scale + view.x, (view.height / 2 - y) / view.scale + view.y];
}

function readTile(z, x, y, styleZoom) {
    const id = city.id + '/' + z + '/' + x + '/' + y;
    const vector = city.tiles.type === 'vector';
    const pixelRatio = Math.min(2, window.devicePixelRatio || 1);
    const key = vector ? id + '/' + styleZoom + '/' + pixelRatio : id;
    const cached = tileCache.get(key);
    if (cached) {
        tileCache.delete(key);
        tileCache.set(key, cached);
        cached.frame = tileFrame;
        return cached;
    }
    if (vector && vectorRequests >= 4) return null;
    const tile = {ready: false, frame: tileFrame, pixels: 0};
    const url = '/tiles/' + id + '?v=' + city.tiles.revision;
    tileCache.set(key, tile);
    if (vector) {
        vectorRequests++;
        loadVectorBitmap(url, tileSize, z, styleZoom, pixelRatio)
            .then((result) => {
                if (!result) return;
                if (tileCache.get(key) !== tile) {
                    result.image.close?.();
                    return;
                }
                tile.image = result.image;
                tile.labels = result.labels;
                tile.pixels = tile.image.width * tile.image.height;
                tilePixels += tile.pixels;
                tile.ready = true;
            })
            .catch((error) => console.warn('Vector tile unavailable', id, error))
            .finally(() => {
                vectorRequests--;
                redraw();
            });
    } else {
        tile.image = new Image();
        tile.image.onload = () => {
            tile.ready = true;
            if (tileCache.get(key) === tile) redraw();
        };
        tile.image.src = url;
    }
    return tile;
}

function trimTileCache() {
    if (tileCache.size <= 384 && tilePixels <= maxTilePixels) return;
    for (const [key, tile] of tileCache) {
        if (tile.frame === tileFrame) continue;
        tilePixels -= tile.pixels;
        tile.image?.close?.();
        tileCache.delete(key);
        if (tileCache.size <= 384 && tilePixels <= maxTilePixels) break;
    }
}

function drawTiles() {
    if (!tileBounds) return;
    const {minzoom, maxzoom} = city.tiles;
    const zoom = Math.log2(worldWidth * view.scale / tileSize) + 1e-8;
    if (city.tiles.type === 'vector' && zoom < minzoom - 1) return;
    const styleZoom = Math.round(zoom);
    const z = Math.max(minzoom, Math.min(maxzoom, styleZoom));
    const span = worldWidth / 2 ** z;
    const [left, bottom, right, top] = tileBounds;
    const [viewLeft, viewTop] = fromScreen(0, 0);
    const [viewRight, viewBottom] = fromScreen(view.width, view.height);
    const west = Math.max(left, viewLeft), east = Math.min(right, viewRight);
    const south = Math.max(bottom, viewBottom), north = Math.min(top, viewTop);
    if (west >= east || south >= north) return;

    const firstX = Math.max(0, Math.floor((west + halfWorld) / span));
    const lastX = Math.min(2 ** z - 1, Math.ceil((east + halfWorld) / span) - 1);
    const firstY = Math.max(0, Math.floor((halfWorld - north) / span));
    const lastY = Math.min(2 ** z - 1, Math.ceil((halfWorld - south) / span) - 1);
    if ((lastX - firstX + 1) * (lastY - firstY + 1) > 256) return;

    const [clipX, clipY] = toScreen([west, north]);
    const [clipEndX, clipEndY] = toScreen([east, south]);
    context.save();
    context.beginPath();
    context.rect(clipX, clipY, clipEndX - clipX, clipEndY - clipY);
    context.clip();
    const labels = [];
    const covered = [];
    let coveredArea = 0;
    const tiles = [];
    for (let x = firstX; x <= lastX; x++) {
        for (let y = firstY; y <= lastY; y++) {
            tiles.push([x, y]);
        }
    }
    if (city.tiles.type === 'vector') {
        const centreX = (view.x + halfWorld) / span - 0.5, centreY = (halfWorld - view.y) / span - 0.5;
        const distance = ([x, y]) => (x - centreX) ** 2 + (y - centreY) ** 2;
        tiles.sort((a, b) => distance(a) - distance(b));
    }
    for (const [x, y] of tiles) {
        const tile = readTile(z, x, y, styleZoom);
        if (!tile?.ready) continue;
        const [startX, startY] = toScreen([x * span - halfWorld, halfWorld - y * span]);
        const [endX, endY] = toScreen([(x + 1) * span - halfWorld, halfWorld - (y + 1) * span]);
        const pixelX = Math.round(startX), pixelY = Math.round(startY);
        const width = Math.round(endX) - pixelX, height = Math.round(endY) - pixelY;
        if (tile.labels) {
            vectorTileLabels(tile.labels, pixelX, pixelY, width, height, tileSize, zoom, labels);
        } else {
            context.fillStyle = '#eeeee7';
            context.fillRect(pixelX, pixelY, width, height);
        }
        context.drawImage(tile.image, pixelX, pixelY, width, height);
        const left = Math.max(0, clipX, pixelX), top = Math.max(0, clipY, pixelY);
        const w = Math.min(view.width, clipEndX, pixelX + width) - left;
        const h = Math.min(view.height, clipEndY, pixelY + height) - top;
        if (w > 0 && h > 0) {
            covered.push([left, top, w, h]);
            coveredArea += w * h;
        }
    }
    if (labels.length) drawVectorMapLabels(context, labels, view.width, view.height);
    context.restore();
    return {covered, coveredArea};
}

function buildRoadSketch(lines) {
    const chunks = new Map();
    for (const line of lines) {
        const coordinates = line.map(([lng, lat]) => project(lng, lat));
        const [firstX, firstY] = coordinates[0];
        const x = Math.floor(firstX / roadChunkSize) * roadChunkSize;
        const y = Math.floor(firstY / roadChunkSize) * roadChunkSize;
        const key = x + '/' + y;
        if (!chunks.has(key)) {
            chunks.set(key, {x, y, path: new Path2D(), minX: firstX, minY: firstY, maxX: firstX, maxY: firstY});
        }
        const chunk = chunks.get(key);
        chunk.path.moveTo(firstX - x, firstY - y);
        for (let i = 0; i < coordinates.length; i++) {
            const [px, py] = coordinates[i];
            if (i > 0) chunk.path.lineTo(px - x, py - y);
            chunk.minX = Math.min(chunk.minX, px);
            chunk.minY = Math.min(chunk.minY, py);
            chunk.maxX = Math.max(chunk.maxX, px);
            chunk.maxY = Math.max(chunk.maxY, py);
        }
    }
    return [...chunks.values()];
}

function drawRoadSketch(coverage) {
    if (!roads || coverage?.coveredArea >= view.width * view.height - 1) return;
    context.save();
    if (coverage?.covered.length) {
        const uncovered = new Path2D();
        uncovered.rect(0, 0, view.width, view.height);
        for (const rect of coverage.covered) uncovered.rect(...rect);
        context.clip(uncovered, 'evenodd');
    }
    const [west, north] = fromScreen(-2, -2);
    const [east, south] = fromScreen(view.width + 2, view.height + 2);
    context.strokeStyle = '#7d8588';
    context.lineWidth = (view.scale > 0.06 ? 1.35 : 0.75) / view.scale;
    for (const chunk of roads) {
        if (chunk.minX > east || chunk.maxX < west || chunk.minY > north || chunk.maxY < south) continue;
        context.save();
        context.translate(...toScreen([chunk.x, chunk.y]));
        context.scale(view.scale, -view.scale);
        context.stroke(chunk.path);
        context.restore();
    }
    context.restore();
}

function paths(lines, color, width) {
    context.beginPath();
    for (const line of lines) {
        context.moveTo(...toScreen(line[0]));
        for (let i = 1; i < line.length; i++) {
            context.lineTo(...toScreen(line[i]));
        }
    }
    context.strokeStyle = color;
    context.lineWidth = width;
    context.stroke();
}

function marker(point, letter, color) {
    if (!point) return;
    const [x, y] = toScreen(point);
    context.beginPath();
    context.arc(x, y, 11.5, 0, Math.PI * 2);
    context.save();
    context.shadowColor = 'rgba(16, 32, 52, .35)';
    context.shadowBlur = 4;
    context.shadowOffsetY = 1;
    context.fillStyle = color;
    context.fill();
    context.restore();
    context.strokeStyle = '#fff';
    context.lineWidth = 2;
    context.stroke();
    context.fillStyle = '#fff';
    context.font = '650 12px system-ui, sans-serif';
    context.textAlign = 'center';
    context.textBaseline = 'alphabetic';
    // Centre the letter's own outline, not its line box, so A and B sit in the middle of the disc.
    const box = context.measureText(letter);
    context.fillText(letter, x + (box.actualBoundingBoxLeft - box.actualBoundingBoxRight) / 2,
        y + (box.actualBoundingBoxAscent - box.actualBoundingBoxDescent) / 2);
}

function redraw() {
    if (redrawPending) return;
    redrawPending = true;
    requestAnimationFrame(() => {
        redrawPending = false;
        context.clearRect(0, 0, view.width, view.height);
        context.lineCap = 'round';
        context.lineJoin = 'round';
        tileFrame++;
        const coverage = drawTiles();
        drawRoadSketch(coverage);
        scheduleRoadWindow(coverage);
        trimTileCache();
        insight.drawGrid(context);
        if (!insight.drawRoute()) {
            for (const {line, color} of routes) {
                paths([line], '#fff', 8);
                paths([line], color, 5);
            }
        }
        for (const {line, color} of routes) {
            marker(line[0], 'A', color);
            if (line.length > 1) marker(line.at(-1), 'B', color);
        }
        marker(start, 'A', routeColor);
        marker(finish, 'B', routeColor);
    });
}

function resize() {
    const pixelRatio = window.devicePixelRatio || 1;
    view.width = canvas.clientWidth;
    view.height = canvas.clientHeight;
    canvas.width = Math.round(view.width * pixelRatio);
    canvas.height = Math.round(view.height * pixelRatio);
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    redraw();
}

function fit() {
    if (!bounds) return;
    const [minX, minY, maxX, maxY] = bounds;
    view.x = (minX + maxX) / 2;
    view.y = (minY + maxY) / 2;
    view.scale = Math.min(view.width / Math.max(1, maxX - minX),
                          view.height / Math.max(1, maxY - minY), 2) * 0.88;
    redraw();
}

function zoom(factor, x = view.width / 2, y = view.height / 2) {
    if (!city) return;
    const [beforeX, beforeY] = fromScreen(x, y);
    view.scale = Math.max(0.0001, Math.min(3, view.scale * factor));
    const [afterX, afterY] = fromScreen(x, y);
    view.x += beforeX - afterX;
    view.y += beforeY - afterY;
    redraw();
}

function clearSelection() {
    revision++;
    insight.clear();
    start = finish = null;
    routes = [];
    busy = false;
    results.replaceChildren();
    results.hidden = true;
}

async function getJSON(url, options) {
    const response = await fetch(url, options);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || 'Request failed.');
    return data;
}

function loadCity() {
    clearSelection();
    cityRevision++;
    clearTimeout(roadTimer);
    roadTimer = undefined;
    mapReady = roadPending = false;
    roadWindow = null;
    roads = bounds = null;
    city = cities.find((item) => item.id === selector.value);
    tileBounds = null;
    if (city.tiles?.bounds) {
        const [west, south, east, north] = city.tiles.bounds;
        tileBounds = [...project(west, south), ...project(east, north)];
    } else if (city.tiles) {
        tileBounds = [-halfWorld, -halfWorld, halfWorld, halfWorld];
    }
    const [x, y] = project(...city.center);
    view.x = x;
    view.y = y;
    const mapScale = 0.12 * Math.cos(city.center[1] / degrees);
    const tilesZoom = city.tiles && Math.max(city.tiles.minzoom, Math.min(city.tiles.maxzoom, 14));
    view.scale = city.tiles ? Math.max(mapScale, tileSize * 2 ** tilesZoom / worldWidth) : mapScale;
    compare.hidden = !city.compare;
    compare.disabled = true;
    statusText.textContent = 'Preparing the road network…';
    redraw();
    loadRoadWindow();
}

function viewportBounds(margin = 0) {
    const [west, north] = fromScreen(-view.width * margin, -view.height * margin);
    const [east, south] = fromScreen(view.width * (1 + margin), view.height * (1 + margin));
    return [west, south, east, north];
}

function scheduleRoadWindow(coverage) {
    if (!mapReady || roadPending || roadTimer || drag?.moved ||
        coverage?.coveredArea >= view.width * view.height - 1) return;
    const [west, south, east, north] = viewportBounds();
    if (roadWindow && west >= roadWindow[0] && south >= roadWindow[1] &&
        east <= roadWindow[2] && north <= roadWindow[3] && view.scale <= roadScale * 1.8) return;
    roadTimer = setTimeout(() => {
        roadTimer = undefined;
        loadRoadWindow();
    }, 160);
}

async function loadRoadWindow() {
    const current = cityRevision;
    const windowBounds = viewportBounds(0.4);
    const currentScale = view.scale;
    const [west, south] = unproject(windowBounds.slice(0, 2));
    const [east, north] = unproject(windowBounds.slice(2));
    if (west >= 180 || east <= -180) return;
    const box = [Math.max(-180, west), south, Math.min(180, east), north].join(',');
    roadPending = true;
    try {
        const data = await getJSON('/roads/' + city.id + '.json?bbox=' + encodeURIComponent(box));
        if (current !== cityRevision) return;
        const fullGraph = Array.isArray(data);
        if (fullGraph ? !data.length : !data.bounds) throw new Error('The road network has no lines to display.');
        roads = buildRoadSketch(fullGraph ? data : data.lines);
        roadWindow = fullGraph ? [-Infinity, -Infinity, Infinity, Infinity] : windowBounds;
        roadScale = fullGraph ? Infinity : currentScale;
        if (!mapReady) {
            if (fullGraph) {
                bounds = roads.reduce(([west, south, east, north], chunk) => [
                    Math.min(west, chunk.minX), Math.min(south, chunk.minY),
                    Math.max(east, chunk.maxX), Math.max(north, chunk.maxY),
                ], [Infinity, Infinity, -Infinity, -Infinity]);
            } else {
                const [a, b, c, d] = data.bounds;
                bounds = [...project(a, b), ...project(c, d)];
            }
            const [x, y] = project(...city.center);
            if (x < bounds[0] || x > bounds[2] || y < bounds[1] || y > bounds[3]) fit();
            mapReady = true;
            statusText.textContent = hint;
            compare.disabled = false;
        }
        redraw();
    } catch (error) {
        if (current === cityRevision && !mapReady) statusText.textContent = 'Unable to load the map. ' + error.message;
    } finally {
        if (current === cityRevision) roadPending = false;
    }
}

function unproject([x, y]) {
    return [x / mercatorRadius * degrees, Math.atan(Math.sinh(y / mercatorRadius)) * degrees];
}

function formPoint([x, y]) {
    const [lng, lat] = unproject([x, y]);
    return [lat, lng].join(',');
}

function routeLine(coords) {
    return coords.map(({lng, lat}) => project(lng, lat));
}

function duration(value) {
    const seconds = Math.round(value);
    return seconds < 60 ? seconds + ' s' : Math.floor(seconds / 60) + ' min ' + seconds % 60 + ' s';
}

function showTime(seconds, distance, source = 'gif_tte', reason) {
    const labels = {gct_tte: 'GCT-TTE estimate', speed_limit: 'Speed-limit estimate'};
    const notes = {
        model_below_speed_limit: 'The GCT-TTE estimate is below the speed-limit estimate.',
        missing_tile: 'Model tile coverage is incomplete for this route.',
        missing_road: 'Model road coverage is incomplete for this route.',
        route_length: 'This route is outside the model’s supported length.',
        missing_gif_inputs: 'GIF-TTE inputs are unavailable for this city.',
        unavailable: 'The model forecast is unavailable for this route.',
    };
    const timeLabel = document.createElement('strong');
    timeLabel.className = 'route-time';
    timeLabel.textContent = Number.isFinite(seconds) ? duration(seconds) : 'Time unavailable';
    // The model's own estimate needs no label; a fallback estimate says what it is.
    const details = source === 'gif_tte' ? [] : [labels[source] || 'Travel time'];
    if (Number.isFinite(distance)) {
        if (details.length) details.push(' · ');
        details.push(distance < 1000 ? Math.round(distance) + ' m' : formatter.format(distance / 1000) + ' km');
    }
    statusText.replaceChildren(...details, timeLabel);
    if (reason) {
        const note = document.createElement('span');
        note.className = 'estimate-note';
        note.textContent = notes[reason] || notes.unavailable;
        statusText.append(note);
    }
}

function fitLine(line, maxScale = 1.4, padding = .8) {
    if (!line.length) return;
    const [west, south, east, north] = line.reduce(([a, b, c, d], [x, y]) => [
        Math.min(a, x), Math.min(b, y), Math.max(c, x), Math.max(d, y),
    ], [Infinity, Infinity, -Infinity, -Infinity]);
    view.x = (west + east) / 2;
    view.y = (south + north) / 2;
    view.scale = Math.min(maxScale, padding * view.width / Math.max(1, east - west),
        padding * view.height / Math.max(1, north - south));
    redraw();
}

async function pick(point) {
    if (!mapReady || busy) return;
    if (!start) {
        clearSelection();
        start = point;
        statusText.textContent = 'Select the destination.';
        redraw();
        return;
    }
    finish = point;
    busy = true;
    const current = revision;
    const body = new URLSearchParams({city: city.id, start_point: formPoint(start), end_point: formPoint(finish)});
    body.set('defer_model', '1');
    statusText.textContent = 'Finding the route…';
    redraw();
    try {
        const data = await getJSON('/getdata/', {method: 'POST', body});
        if (current !== revision) return;
        routes = [{line: routeLine(data.coords), color: routeColor}];
        showTime(data.tte, data.distance_m, data.estimate, data.estimate_reason);
        body.delete('defer_model');
        insight.displayRoute(data, routes[0].line, Object.fromEntries(body));
        fitLine(routes[0].line);
    } catch (error) {
        if (current === revision) statusText.textContent = error.message;
    } finally {
        if (current === revision) {
            start = finish = null;
            busy = false;
            redraw();
        }
    }
}

compare.addEventListener('click', async () => {
    clearSelection();
    const current = revision;
    statusText.textContent = 'Loading saved trips…';
    redraw();
    try {
        const body = new URLSearchParams({city: city.id});
        const {predefined_routes: examples} = await getJSON('/predefined_data/', {method: 'POST', body});
        if (current !== revision) return;
        const colors = [routeColor, '#7251a4', '#a95313'];
        routes = examples.map((example, index) => ({line: routeLine(example.coords), color: colors[index]}));
        for (const [index, {preds}] of examples.entries()) {
            const li = document.createElement('li');
            li.style.color = colors[index];
            li.textContent = 'Actual ' + preds.rta + ' s · GCT-TTE ' + Math.floor(preds.mtte) +
                ' s · MURAT ' + Math.floor(preds.murat) + ' s · WDR ' + Math.floor(preds.wdr) +
                ' s · DeepI2T ' + Math.floor(preds.deepit2) + ' s';
            results.append(li);
        }
        results.hidden = examples.length === 0;
        statusText.textContent = examples.length ? 'Saved trips and forecasts' : 'No saved trips.';
        redraw();
    } catch (error) {
        if (current === revision) statusText.textContent = error.message;
    }
});

canvas.addEventListener('pointerdown', (event) => {
    if (!event.isPrimary || event.button !== 0) return;
    drag = {x: event.clientX, y: event.clientY, viewX: view.x, viewY: view.y, moved: false};
    canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener('pointermove', (event) => {
    if (!event.isPrimary) return;
    if (!drag) {
        const rect = canvas.getBoundingClientRect();
        insight.hover(fromScreen(event.clientX - rect.left, event.clientY - rect.top));
        return;
    }
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 5) return;
    if (!drag.moved) insight.hover([Infinity, Infinity]);
    drag.moved = true;
    canvas.classList.add('dragging');
    view.x = drag.viewX - dx / view.scale;
    view.y = drag.viewY + dy / view.scale;
    redraw();
});
canvas.addEventListener('pointerup', (event) => {
    if (!drag || !event.isPrimary) return;
    if (!drag.moved) {
        const rect = canvas.getBoundingClientRect();
        const point = fromScreen(event.clientX - rect.left, event.clientY - rect.top);
        if (start || !insight.hover(point) || !insight.pickTile()) pick(point);
    }
    drag = null;
    canvas.classList.remove('dragging');
    redraw();
});
canvas.addEventListener('pointerleave', () => insight.hover([Infinity, Infinity]));
canvas.addEventListener('pointercancel', () => {
    drag = null;
    canvas.classList.remove('dragging');
    redraw();
});
canvas.addEventListener('wheel', (event) => {
    event.preventDefault();
    const rect = canvas.getBoundingClientRect();
    zoom(event.deltaY < 0 ? 1.18 : 1 / 1.18, event.clientX - rect.left, event.clientY - rect.top);
}, {passive: false});
canvas.addEventListener('keydown', (event) => {
    if (!city) return;
    const step = 55 / view.scale;
    const moves = {ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step]};
    if (event.key === 'Enter') {
        pick([view.x, view.y]);
    } else if (moves[event.key]) {
        view.x += moves[event.key][0];
        view.y += moves[event.key][1];
        redraw();
    } else {
        return;
    }
    event.preventDefault();
});

selector.addEventListener('change', loadCity);
document.querySelector('#zoom-in').addEventListener('click', () => zoom(1.4));
document.querySelector('#zoom-out').addEventListener('click', () => zoom(1 / 1.4));
document.querySelector('#fit').addEventListener('click', () => {
    const line = routes.flatMap((route) => route.line);
    if (line.length > 1) fitLine(line); else fit();
});
document.querySelector('#clear').addEventListener('click', () => {
    if (!mapReady) return;
    clearSelection();
    statusText.textContent = hint;
    redraw();
});
new ResizeObserver(resize).observe(canvas);
insight.init();
loadCity();
