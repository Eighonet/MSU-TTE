// The map and sidebar share a selection. The departure control updates the same route in place.
const insight = (() => {
    const panel = document.querySelector('#insight');
    const gridButton = document.querySelector('#tile-grid');
    const list = document.querySelector('#segments');
    const layer = document.querySelector('#layer');
    const weekday = document.querySelector('#departure-day');
    const slider = document.querySelector('#departure');
    const curve = document.querySelector('#curve');
    const departureSection = document.querySelector('#departure-section');
    const departureLabel = document.querySelector('#departure-label');
    const departureStatus = document.querySelector('#departure-status');
    const tileDetail = document.querySelector('#tile-detail');
    const timeColors = {faster: [48, 185, 154], slower: [172, 61, 19]};
    let state, controller, timer;
    let showGrid = true;
    let selected = -1;
    let selectedTile;
    let hoveredCard = -1;
    let hoveredRoute = -1;
    let hoveredTile = '';

    function tileCoordinates([x, y], z) {
        const span = worldWidth / 2 ** z;
        return [(x + halfWorld) / span, (halfWorld - y) / span];
    }

    function tileAt(point, z) {
        return [z, ...tileCoordinates(point, z).map(Math.floor)];
    }

    function routeTiles(line, z) {
        const tiles = new Map();
        const limit = 2 ** z;
        const add = (x, y) => {
            const tile = [z, Math.floor(x), Math.floor(y)];
            if (tile.slice(1).every((coordinate) => coordinate >= 0 && coordinate < limit)) tiles.set(tile.join(), tile);
        };
        if (line.length === 1) add(...tileCoordinates(line[0], z));
        for (let i = 1; i < line.length; i++) {
            const from = tileCoordinates(line[i - 1], z);
            const to = tileCoordinates(line[i], z);
            const cuts = [0, 1];
            // Each interval between grid crossings lies entirely inside one tile.
            for (let axis = 0; axis < 2; axis++) {
                const low = Math.min(from[axis], to[axis]);
                const high = Math.max(from[axis], to[axis]);
                for (let boundary = Math.floor(low) + 1; boundary < high; boundary++) {
                    cuts.push((boundary - from[axis]) / (to[axis] - from[axis]));
                }
            }
            cuts.sort((a, b) => a - b);
            for (let j = 1; j < cuts.length; j++) {
                if (cuts[j] - cuts[j - 1] <= 1e-12) continue;
                const midpoint = (cuts[j] + cuts[j - 1]) / 2;
                add(...from.map((value, axis) => value + (to[axis] - value) * midpoint));
            }
        }
        return tiles;
    }

    function lineMidpoint(line) {
        const lengths = line.slice(1).map(([x, y], i) => Math.hypot(x - line[i][0], y - line[i][1]));
        let remaining = lengths.reduce((sum, length) => sum + length, 0) / 2;
        for (let i = 0; i < lengths.length; i++) {
            if (lengths[i] > 0 && remaining <= lengths[i]) {
                return line[i].map((value, axis) => value + (line[i + 1][axis] - value) * remaining / lengths[i]);
            }
            remaining -= lengths[i];
        }
        return line[0];
    }

    function geometry(pieces) {
        return pieces.map((piece) => piece.coords.map(([lat, lng]) => project(lng, lat)));
    }

    function initialize(line, pieces, zoomLevel) {
        Object.assign(state, {line, pieces, zoomLevel, lines: geometry(pieces), tiles: routeTiles(line, zoomLevel)});
        if (state.model) {
            state.baselineSpeed = averageSpeed(pieces);
            state.speedRanges = speedRanges(speedDifferences(pieces, state.baselineSpeed));
        }
        state.midpoints = state.lines.map(lineMidpoint);
        state.segmentTiles = pieces.map((piece, index) => {
            const crossed = routeTiles(state.lines[index], zoomLevel);
            const middle = tileAt(state.midpoints[index], zoomLevel);
            if (piece.tile && crossed.has(piece.tile.join())) return piece.tile;
            return crossed.get(middle.join()) || crossed.values().next().value || middle;
        });
        panel.hidden = false;
        list.replaceChildren();
        pieces.forEach((_, index) => {
            const item = document.createElement('li');
            const button = document.createElement('button');
            button.type = 'button';
            button.setAttribute('aria-pressed', 'false');
            const number = document.createElement('span');
            number.className = 'segment-number';
            number.textContent = index + 1;
            const label = document.createElement('span');
            label.className = 'segment-label';
            button.append(number, label);
            item.append(button);
            list.append(item);
            button.addEventListener('pointerenter', () => highlight(index));
            button.addEventListener('pointerleave', () => highlight(-1));
            button.addEventListener('focus', () => highlight(index));
            button.addEventListener('blur', () => highlight(-1));
            button.addEventListener('click', () => select(index));
        });
        render();
    }

    function displayRoute(data, line, params) {
        state = {params, line, base: data.tte, source: data.estimate, distance: data.distance_m, curves: new Map()};
        const zoomLevel = data.tile_zoom ?? 16;
        initialize(line, data.sections || [], zoomLevel);
        if (data.forecast_pending) {
            departureSection.hidden = false;
            weekday.value = '';
            weekday.disabled = slider.disabled = true;
            requestForecast({day: 'today'});
        }
    }

    function apply(data) {
        const first = !state.model;
        state.model = data;
        state.now ??= data.now;
        state.step = data.step_minutes;
        if (data.curve) state.curves.set(String(data.day), {values: data.curve, start: data.day_start});
        if (first) {
            selected = hoveredCard = hoveredRoute = -1;
            selectedTile = null;
            initialize(state.line, data.pieces, data.zoom);
        } else {
            state.pieces = data.pieces;
        }
        weekday.value = data.day;
        slider.value = Math.floor(data.offset / state.step);
        weekday.disabled = slider.disabled = false;
        showTime(data.base, state.distance);
        render();
        drawCurve();
    }

    function averageSpeed(pieces) {
        let distance = 0, seconds = 0;
        for (const piece of pieces) {
            if (!Number.isFinite(piece.speed_kmh) || piece.speed_kmh <= 0 ||
                !Number.isFinite(piece.seconds) || piece.seconds <= 0) continue;
            distance += piece.speed_kmh * piece.seconds;
            seconds += piece.seconds;
        }
        return seconds ? distance / seconds : null;
    }

    function speedDifferences(pieces, baseline) {
        return pieces.map(({speed_kmh}) => baseline && Number.isFinite(speed_kmh) && speed_kmh > 0 ?
            Math.log(speed_kmh / baseline) : null);
    }

    function speedRanges(differences) {
        return {faster: Math.max(.18, ...differences), slower: Math.max(.18, ...differences.map((difference) => -difference))};
    }

    function rgb(channels) { return `rgb(${channels.join(',')})`; }

    function ramp(from, to, strength) {
        return rgb(from.map((channel, i) => Math.round(channel + (to[i] - channel) * strength)));
    }

    function normalizeAttention(values) {
        const valid = values.filter(Number.isFinite);
        const low = Math.min(...valid), high = Math.max(...valid);
        return values.map((value) => {
            if (!Number.isFinite(value)) return null;
            return high - low > 1e-8 ? (value - low) / (high - low) : .5;
        });
    }

    function segmentStyles(scores) {
        const neutral = {color: routeColor, ink: '#fff', width: 5};
        const routeAttention = layer.value === 'pool';
        if (routeAttention || layer.value === 'tile') {
            const values = routeAttention ? state.pieces.map(({pool_attention}) => pool_attention) :
                state.pieces.map((piece, i) => scores.get((piece.tile || state.segmentTiles[i]).join()));
            const [low, high] = routeAttention ? [[240, 180, 69], [132, 69, 3]] : [[136, 203, 249], [21, 70, 127]];
            return normalizeAttention(values).map((strength) => strength === null ? neutral : ({
                color: ramp(low, high, strength), ink: strength < (routeAttention ? .67 : .56) ? '#15203a' : '#fff',
                width: 4.5 + 3 * strength,
            }));
        }
        if (layer.value !== 'time' || !state.baselineSpeed) return state.pieces.map(() => neutral);
        const blue = routeColor.match(/[\da-f]{2}/gi).map((hex) => Number.parseInt(hex, 16));
        const differences = speedDifferences(state.pieces, state.baselineSpeed);
        const ranges = speedRanges(differences);
        return differences.map((difference) => {
            if (difference === null) return neutral;
            const faster = difference > 0;
            const direction = faster ? 'faster' : 'slower';
            const range = Math.max(ranges[direction], state.speedRanges[direction]);
            const strength = (Math.abs(difference) / range) ** .65;
            return {
                color: ramp(blue, timeColors[direction], strength),
                ink: faster && strength > .55 ? '#092d29' : '#fff', width: 5,
            };
        });
    }

    function percent(value) { return Number.isFinite(value) ? formatter.format(value * 100) + '%' : ''; }

    function render() {
        const model = state.model;
        const pool = model?.pool != null;
        const tile = model?.tiles?.length > 0;
        const layers = {pool, tile};
        Object.entries(layers).forEach(([name, available]) => {
            const option = layer.querySelector(`option[value="${name}"]`);
            option.hidden = option.disabled = !available;
        });
        if (layer.selectedOptions[0]?.disabled) layer.value = 'time';
        document.querySelector('#layer-control').hidden = !Object.values(layers).some(Boolean);
        document.querySelector('#insight-legend').hidden = !state.baselineSpeed || layer.value !== 'time';
        const scores = new Map((model?.tiles || []).map(({tile, attention}) => [tile.join(), attention]));
        state.styles = segmentStyles(scores);
        state.pieces.forEach((piece, index) => {
            const button = list.children[index].firstElementChild;
            const label = `Segment ${index + 1}`;
            let description = Number.isFinite(piece.seconds) ? `${Math.round(piece.seconds)}\u00a0s` : '';
            if (Number.isFinite(piece.speed_kmh)) description += ` · ${formatter.format(piece.speed_kmh)}\u00a0km/h`;
            if (layer.value === 'pool') description = percent(piece.pool_attention) + ' attention';
            if (layer.value === 'tile') {
                const attention = scores.get((piece.tile || state.segmentTiles[index]).join());
                if (Number.isFinite(attention)) description = percent(attention) + ' tile attention';
            }
            const {color, ink} = state.styles[index];
            button.style.setProperty('--indicator-color', color);
            button.style.setProperty('--indicator-ink', ink);
            button.setAttribute('aria-label', [label, description].filter(Boolean).join(', '));
            button.lastElementChild.textContent = description || label;
            button.title = label;
        });
        showTileDetail();
        redraw();
    }

    function highlight(index) {
        if (!state) return;
        hoveredCard = index;
        redraw();
    }

    function select(index, tile = state.segmentTiles[index]) {
        list.children[selected]?.firstElementChild.setAttribute('aria-pressed', 'false');
        selected = index;
        selectedTile = tile;
        list.children[index].firstElementChild.setAttribute('aria-pressed', 'true');
        const [nw, se] = tileCorners(tile);
        const span = se[0] - nw[0];
        fitLine([nw, se], 1.75 * tileSize / span, .7);
    }

    function hitLine(lines, [x, y], limit) {
        let index = -1, distance = limit ** 2;
        if (!Number.isFinite(x) || !Number.isFinite(y)) return index;
        for (let i = 0; i < lines.length; i++) {
            const line = lines[i];
            for (let j = 1; j < line.length; j++) {
                const [a, b] = line[j - 1];
                const [c, d] = line[j];
                const dx = c - a, dy = d - b;
                const projection = ((x - a) * dx + (y - b) * dy) / (dx * dx + dy * dy || 1);
                const t = Math.max(0, Math.min(1, projection));
                const squared = (x - (a + t * dx)) ** 2 + (y - (b + t * dy)) ** 2;
                if (squared < distance) {
                    index = i;
                    distance = squared;
                }
            }
        }
        return index;
    }

    function hover(point) {
        if (!state) return false;
        const key = showGrid || layer.value === 'tile' ? tileAt(point, state.zoomLevel).join() : '';
        const match = state.tiles.has(key) ? key : '';
        const tolerance = 8 / view.scale;
        const segment = hitLine(state.lines, point, tolerance);
        const selectable = Boolean(match) || segment >= 0;
        if (match === hoveredTile && segment === hoveredRoute) return selectable;
        hoveredTile = match;
        hoveredRoute = segment;
        canvas.classList.toggle('tile-hover', selectable);
        showTileDetail();
        redraw();
        return selectable;
    }

    function showTileDetail() {
        const tile = layer.value === 'tile' && state?.model?.tiles?.find(({tile}) => tile.join() === hoveredTile);
        tileDetail.hidden = !tile;
        if (tile) tileDetail.textContent = `Tile ${tile.tile.join('/')} · ${percent(tile.attention)} CLS attention`;
    }

    function pickTile() {
        let index = hoveredRoute;
        if (index < 0 && hoveredTile) {
            index = state.segmentTiles.findIndex((tile) => tile.join() === hoveredTile);
            if (index < 0) index = state.lines.findIndex((line) => routeTiles(line, state.zoomLevel).has(hoveredTile));
        }
        if (index < 0) return false;
        select(index, state.tiles.get(hoveredTile));
        list.children[index].scrollIntoView({block: 'nearest'});
        return true;
    }

    function tileCorners([z, x, y]) {
        const span = worldWidth / 2 ** z;
        const left = -halfWorld + x * span;
        const top = halfWorld - y * span;
        return [[left, top], [left + span, top - span]];
    }

    function tileRect(tile) {
        const [nw, se] = tileCorners(tile);
        const [left, top] = toScreen(nw);
        const size = (se[0] - nw[0]) * view.scale;
        if (left > view.width || top > view.height || left + size < 0 || top + size < 0) return null;
        return [left, top, size, size];
    }

    function drawGrid(ctx) {
        if (!state) return;
        ctx.save();
        ctx.lineWidth = 1;
        ctx.strokeStyle = '#294f7a30';
        if (showGrid) {
            for (const tile of state.tiles.values()) {
                const rect = tileRect(tile);
                if (rect) ctx.strokeRect(...rect);
            }
        }
        if (layer.value === 'tile') {
            const scores = state.model.tiles;
            const peak = Math.max(...scores.map(({attention}) => attention), 1e-8);
            for (const {tile, attention} of scores) {
                const rect = tileRect(tile);
                if (!rect) continue;
                ctx.fillStyle = `rgba(27, 86, 174, ${.06 + .50 * attention / peak})`;
                ctx.fillRect(...rect);
            }
        }
        const highlightedTile = hoveredCard >= 0 ? state.segmentTiles[hoveredCard] : selectedTile;
        const tile = state.tiles.get(hoveredTile) || (highlightedTile && state.tiles.get(highlightedTile.join()));
        const rect = tile && tileRect(tile);
        if (showGrid && rect) {
            ctx.lineWidth = 2;
            ctx.strokeStyle = routeColor;
            ctx.strokeRect(...rect);
        }
        ctx.restore();
    }

    function drawRoute() {
        if (!state?.model || !state.lines.length) return false;
        paths([state.line], '#fff', 9);
        state.lines.forEach((line, index) => {
            const {color, width} = state.styles[index];
            paths([line], color, width);
        });
        const index = hoveredCard >= 0 ? hoveredCard : hoveredRoute >= 0 ? hoveredRoute : selected;
        if (index >= 0) {
            const line = state.lines[index];
            const {color, width} = state.styles[index];
            paths([line], '#173264', width + 5);
            paths([line], color, width + 2);
        }
        return true;
    }

    function drawCurve() {
        curve.replaceChildren();
        const daily = state.curves.get(weekday.value);
        const offset = Number(slider.value) * state.step;
        const hhmm = [Math.floor(offset / 60), offset % 60].map((value) => String(value).padStart(2, '0')).join(':');
        const clock = daily ? new Intl.DateTimeFormat('en-GB', {
            weekday: 'short', day: 'numeric', month: 'short',
            hour: '2-digit', minute: '2-digit', timeZone: city.timezone,
        }).format((daily.start + offset * 60) * 1000) : `${weekday.selectedOptions[0].textContent} ${hhmm}`;
        departureLabel.textContent = clock;
        slider.setAttribute('aria-valuetext', clock);
        if (!daily) return;
        const values = daily.values;
        const finite = values.filter(Number.isFinite);
        if (finite.length < 2) return;
        const min = Math.min(...finite), max = Math.max(...finite);
        const x = (index) => 5 + 270 * index / (values.length - 1);
        const y = (value) => max === min ? 30 : 54 - 48 * (value - min) / (max - min);
        const point = (tag, cls, attrs) => {
            const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
            node.setAttribute('class', cls);
            Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
            curve.append(node);
        };
        const d = values.map((value, index) => Number.isFinite(value) ?
            `${Number.isFinite(values[index - 1]) ? 'L' : 'M'}${x(index)} ${y(value)}` : '').join(' ');
        point('path', 'curve-line', {d});
        if (Number.isFinite(values[slider.value])) point('circle', 'marker-dot', {cx: x(slider.value), cy: y(values[slider.value]), r: 4});
    }

    function requestForecast(selection, delay = 0) {
        const current = state;
        controller?.abort();
        clearTimeout(timer);
        departureStatus.textContent = current.model ? 'Updating forecast…' : 'Calculating GIF-TTE forecast…';
        timer = setTimeout(async () => {
            controller = new AbortController();
            const signal = controller.signal;
            const query = new URLSearchParams({...current.params, ...selection, compact: '1'});
            if (current.now !== undefined) query.set('anchor', current.now);
            if (!current.curves.has(selection.day)) query.set('curve', '1');
            try {
                const data = await getJSON('/explain/?' + query, {signal});
                if (!signal.aborted && state === current) {
                    if (!data.available && !current.model) {
                        showTime(current.base, current.distance, current.source, data.reason || 'unavailable');
                        departureSection.hidden = true;
                        return;
                    }
                    if (!data.available) throw new Error('Forecast unavailable at this time.');
                    apply(data);
                    departureStatus.textContent = '';
                }
            } catch (error) {
                if (signal.aborted || state !== current) return;
                if (!current.model) {
                    showTime(current.base, current.distance, current.source, 'unavailable');
                    departureSection.hidden = true;
                    return;
                }
                weekday.value = current.model.day;
                slider.value = Math.floor(current.model.offset / current.step);
                drawCurve();
                departureStatus.textContent = error.message;
            }
        }, delay);
    }

    function changeDeparture(delay) {
        if (!state?.model) return;
        drawCurve();
        requestForecast({day: weekday.value, offset: Number(slider.value) * state.step}, delay);
    }

    function clear() {
        controller?.abort();
        clearTimeout(timer);
        state = null;
        selected = hoveredCard = hoveredRoute = -1;
        selectedTile = null;
        hoveredTile = '';
        canvas.classList.remove('tile-hover');
        slider.value = 0;
        curve.replaceChildren();
        departureLabel.textContent = '';
        departureStatus.textContent = '';
        layer.value = 'time';
        departureSection.hidden = true;
        panel.hidden = true;
    }

    function init() {
        const palette = {faster: rgb(timeColors.faster), slower: rgb(timeColors.slower), base: routeColor};
        document.querySelectorAll('[data-time-key]').forEach((swatch) => {
            swatch.style.setProperty('--swatch', palette[swatch.dataset.timeKey]);
        });
        gridButton.addEventListener('click', () => {
            showGrid = !showGrid;
            gridButton.setAttribute('aria-pressed', showGrid);
            gridButton.textContent = showGrid ? 'Hide tile grid' : 'Show tile grid';
            if (!showGrid) hover([Infinity, Infinity]);
            redraw();
        });
        document.querySelector('#fit-route').addEventListener('click', () => fitLine(state.line));
        layer.addEventListener('change', render);
        weekday.addEventListener('change', () => changeDeparture(0));
        slider.addEventListener('input', () => changeDeparture(140));
        const main = document.querySelector('main');
        const grip = document.querySelector('#panel-resize');
        const mobile = matchMedia('(max-width: 740px)');
        function resizePanel(value) {
            const min = mobile.matches ? 130 : 220;
            const max = mobile.matches ? Math.round(main.clientHeight * .68) : Math.min(460, Math.round(main.clientWidth * .55));
            value = Math.max(min, Math.min(max, value));
            main.style.setProperty(mobile.matches ? '--panel-height' : '--panel-width', `${value}px`);
            grip.setAttribute('aria-valuemin', min);
            grip.setAttribute('aria-valuemax', max);
            grip.setAttribute('aria-valuenow', value);
        }
        function orient() {
            grip.setAttribute('aria-orientation', mobile.matches ? 'horizontal' : 'vertical');
            const box = document.querySelector('#route-panel').getBoundingClientRect();
            resizePanel(mobile.matches ? box.height : box.width);
        }
        grip.addEventListener('pointerdown', (event) => grip.setPointerCapture(event.pointerId));
        grip.addEventListener('pointermove', (event) => {
            if (!grip.hasPointerCapture(event.pointerId)) return;
            const box = main.getBoundingClientRect();
            resizePanel(mobile.matches ? box.bottom - event.clientY : box.right - event.clientX);
        });
        grip.addEventListener('keydown', (event) => {
            const keys = mobile.matches ? ['ArrowUp', 'ArrowDown'] : ['ArrowLeft', 'ArrowRight'];
            if (!keys.includes(event.key)) return;
            event.preventDefault();
            resizePanel(Number(grip.getAttribute('aria-valuenow')) + (event.key === keys[0] ? 20 : -20));
        });
        mobile.addEventListener('change', orient);
        orient();
    }

    return {init, clear, displayRoute, drawGrid, drawRoute, hover, pickTile};
})();
