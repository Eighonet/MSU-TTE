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
    const attentionLegend = document.querySelector('#attention-legend');
    const readout = document.querySelector('#curve-readout');
    const timeColors = {faster: [48, 185, 154], average: [112, 124, 140], slower: [172, 61, 19]};
    const attentionRamps = {pool: [[240, 180, 69], [132, 69, 3]], tile: [[136, 203, 249], [21, 70, 127]]};
    let state, controller, timer;
    let showGrid = false;
    let press = null, hoverIndex = null; // pointer held on the day curve; slot under the pointer
    let keyboardMode = false; // the last input was a key press: the curve shows its focus ring and readout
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
        gridButton.disabled = false;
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
            const [low, high] = attentionRamps[layer.value];
            return normalizeAttention(values).map((strength) => strength === null ? neutral : ({
                color: ramp(low, high, strength), ink: strength < (routeAttention ? .67 : .56) ? '#15203a' : '#fff',
                width: 4.5 + 3 * strength,
            }));
        }
        if (layer.value !== 'time' || !state.baselineSpeed) return state.pieces.map(() => neutral);
        const differences = speedDifferences(state.pieces, state.baselineSpeed);
        const ranges = speedRanges(differences);
        return differences.map((difference) => {
            if (difference === null) return neutral;
            const faster = difference > 0;
            const direction = faster ? 'faster' : 'slower';
            const range = Math.max(ranges[direction], state.speedRanges[direction]);
            const strength = (Math.abs(difference) / range) ** .65;
            return {
                color: ramp(timeColors.average, timeColors[direction], strength),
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
        const colors = attentionRamps[layer.value];
        attentionLegend.hidden = !colors;
        if (colors) attentionLegend.style.setProperty('--stops', colors.map(rgb).join(', '));
        const scores = new Map((model?.tiles || []).map(({tile, attention}) => [tile.join(), attention]));
        state.styles = segmentStyles(scores);
        const unit = layer.value === 'time' ? '' : ' ' + layer.selectedOptions[0].textContent.toLowerCase();
        state.pieces.forEach((piece, index) => {
            const button = list.children[index].firstElementChild;
            let values = [Number.isFinite(piece.seconds) ? `${Math.round(piece.seconds)}\u00a0s` : '',
                Number.isFinite(piece.speed_kmh) ? `${formatter.format(piece.speed_kmh)}\u00a0km/h` : ''];
            if (layer.value === 'pool') values = [percent(piece.pool_attention)];
            if (layer.value === 'tile') values = [percent(scores.get((piece.tile || state.segmentTiles[index]).join()))];
            const {color, ink} = state.styles[index];
            button.style.setProperty('--indicator-color', color);
            button.style.setProperty('--indicator-ink', ink);
            const spoken = values.filter(Boolean).join(', ');
            button.setAttribute('aria-label', `Segment ${index + 1}` + (spoken ? `, ${spoken}${unit}` : ''));
            button.lastElementChild.replaceChildren(...values.map((text) => {
                const span = document.createElement('span');
                span.textContent = text || '–';
                return span;
            }));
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
        if ((showGrid || layer.value === 'tile') && rect) {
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

    function hhmm(minutes) {
        return [Math.floor(minutes / 60), minutes % 60].map((value) => String(value).padStart(2, '0')).join(':');
    }

    // The day curve is also the departure control: one point per half hour from local midnight.
    // It is drawn in CSS pixels, so a pointer position maps straight onto a slot at any panel width.
    // The line above it reads out the day's range, or the travel time under the pointer.
    function drawCurve() {
        curve.replaceChildren();
        readout.replaceChildren();
        if (!state) return;
        const index = Number(slider.value);
        const step = state.step ?? 30;
        const loaded = state.curves.get(weekday.value);
        const value = loaded?.values[index];
        const clock = loaded ? new Intl.DateTimeFormat('en-GB', {
            day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', timeZone: city.timezone,
        }).format((loaded.start + index * step * 60) * 1000) : hhmm(index * step);
        departureLabel.textContent = state.model ? clock : '';
        slider.setAttribute('aria-valuetext', [`${weekday.selectedOptions[0]?.textContent ?? ''} ${clock}`.trim(),
            Number.isFinite(value) ? duration(value) : ''].filter(Boolean).join(', '));
        const {width, height} = curve.getBoundingClientRect();
        if (!width) return;
        curve.setAttribute('viewBox', `0 0 ${width} ${height}`);
        const slots = Number(slider.max) + 1;
        const axis = Math.round(height - 20) + .5; // hour labels sit 8 px under the axis
        const x = (slot) => width * slot / slots;
        const add = (tag, cls, attrs, text) => {
            const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
            node.setAttribute('class', cls);
            Object.entries(attrs).forEach(([key, attr]) => node.setAttribute(key, attr));
            if (text) node.textContent = text;
            curve.append(node);
        };
        for (const hour of [6, 12, 18]) {
            const at = Math.round(x(hour * 60 / step)) + .5;
            add('line', 'curve-grid', {x1: at, x2: at, y1: 0, y2: axis});
            add('text', 'curve-hour', {x: at, y: axis + 16, 'text-anchor': 'middle'}, hhmm(hour * 60));
        }
        add('line', 'curve-axis', {x1: 0, x2: width, y1: axis, y2: axis});
        // While another day loads, the previous curve stays in place, dimmed.
        const daily = loaded || state.shownCurve;
        const finite = daily?.values.filter(Number.isFinite) ?? [];
        curve.classList.toggle('pending', !loaded);
        if (finite.length < 2) return;
        state.shownCurve = daily;
        const values = daily.values;
        const min = Math.min(...finite), max = Math.max(...finite);
        const y = (level) => max === min ? axis / 2 : axis - 8 - (axis - 16) * (level - min) / (max - min);
        const focused = keyboardMode && document.activeElement === slider;
        const peeked = loaded ? hoverIndex ?? (focused ? index : null) : null;
        const hovered = loaded && hoverIndex !== null && Number.isFinite(values[hoverIndex]);
        if (hovered) {
            const at = Math.round(x(hoverIndex)) + .5;
            add('line', 'curve-hover', {x1: at, x2: at, y1: 0, y2: axis});
        }
        const marked = loaded && Number.isFinite(value);
        if (marked) add('line', 'curve-stem', {x1: x(index), x2: x(index), y1: y(value), y2: axis});
        const d = values.map((level, slot) => Number.isFinite(level) ?
            `${Number.isFinite(values[slot - 1]) ? 'L' : 'M'}${x(slot).toFixed(1)} ${y(level).toFixed(1)}` : '').join(' ');
        add('path', 'curve-line', {d});
        if (hovered && hoverIndex !== index) add('circle', 'hover-dot', {cx: x(hoverIndex), cy: y(values[hoverIndex]), r: 4});
        if (marked && focused) add('circle', 'marker-focus', {cx: x(index), cy: y(value), r: 8.5});
        if (marked) add('circle', 'marker-dot', {cx: x(index), cy: y(value), r: 4.5});
        if (!loaded) return;
        const part = (tag, text) => {
            const node = document.createElement(tag);
            node.textContent = text;
            return node;
        };
        if (peeked !== null && Number.isFinite(values[peeked])) {
            readout.append('Travel time ', part('strong', duration(values[peeked])), ` at ${hhmm(peeked * step)}`);
        } else if (duration(min) === duration(max)) {
            readout.append('Travel time ', part('span', duration(min)));
        } else {
            readout.append('Travel time ', part('span', duration(min)), ' \u2013 ', part('span', duration(max)));
        }
    }

    function slotAt(clientX) {
        const box = curve.getBoundingClientRect();
        const slots = Number(slider.max) + 1;
        const slot = Math.round((clientX - box.left) / box.width * slots);
        return Math.max(0, Math.min(slots - 1, slot));
    }

    function scrub(clientX) {
        hoverIndex = slotAt(clientX);
        if (String(hoverIndex) === slider.value) return drawCurve();
        slider.value = hoverIndex;
        changeDeparture(140);
    }

    function peek(slot) {
        if (slot === hoverIndex) return;
        hoverIndex = slot;
        drawCurve();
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
        press = hoverIndex = null;
        curve.replaceChildren();
        readout.replaceChildren();
        departureLabel.textContent = '';
        departureStatus.textContent = '';
        layer.value = 'time';
        departureSection.hidden = true;
        panel.hidden = true;
        gridButton.disabled = true;
    }

    function init() {
        // Segment colours run continuously from the average (grey) to the fastest and slowest segments.
        document.querySelector('#insight-legend').style.setProperty('--stops',
            [timeColors.faster, timeColors.average, timeColors.slower].map(rgb).join(', '));
        gridButton.addEventListener('click', () => {
            showGrid = !showGrid;
            gridButton.setAttribute('aria-pressed', showGrid);
            gridButton.textContent = showGrid ? 'Hide tile grid' : 'Show tile grid';
            if (!showGrid) hover([Infinity, Infinity]);
            redraw();
        });
        layer.addEventListener('change', render);
        weekday.addEventListener('change', () => changeDeparture(0));
        slider.addEventListener('input', () => changeDeparture(140));
        document.addEventListener('keydown', () => { keyboardMode = true; }, true);
        document.addEventListener('pointerdown', () => { keyboardMode = false; }, true);
        slider.addEventListener('focus', drawCurve);
        slider.addEventListener('blur', drawCurve);
        // Mouse: press, drag and hover. Touch: tap or drag sideways; a vertical swipe still scrolls the panel.
        curve.addEventListener('pointerdown', (event) => {
            if (slider.disabled || !state?.model || event.button !== 0) return;
            press = {id: event.pointerId, x: event.clientX, dragging: event.pointerType === 'mouse'};
            curve.setPointerCapture(event.pointerId);
            if (event.pointerType === 'mouse') scrub(event.clientX);
        });
        curve.addEventListener('pointermove', (event) => {
            if (press?.id === event.pointerId) {
                press.dragging ||= Math.abs(event.clientX - press.x) > 6;
                if (press.dragging) scrub(event.clientX);
            } else if (!press && event.pointerType === 'mouse') {
                peek(slider.disabled || !state?.model ? null : slotAt(event.clientX));
            }
        });
        curve.addEventListener('pointerup', (event) => {
            if (press?.id !== event.pointerId) return;
            if (!press.dragging) scrub(event.clientX);
            press = null;
            if (event.pointerType === 'mouse') slider.focus({preventScroll: true}); // arrow keys go on from here
            else peek(null);
        });
        curve.addEventListener('pointercancel', () => {
            press = null;
            peek(null);
        });
        curve.addEventListener('pointerleave', (event) => {
            if (!press && event.pointerType === 'mouse') peek(null);
        });
        new ResizeObserver(() => {
            if (state && !departureSection.hidden) drawCurve();
        }).observe(curve);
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
