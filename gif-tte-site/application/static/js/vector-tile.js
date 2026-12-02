// The parts of MVT 2.x needed to style this map: geometry and string properties.
const vectorTextDecoder = new TextDecoder();
const vectorNameKeys = ['name:en', 'name_en', 'name:latin', 'name:zh-Latn', 'name:pinyin', 'int_name'];
const vectorStyleKeys = new Set(['name', 'place', 'natural', 'landuse', 'building', 'leisure',
                                 'highway', 'railway', 'waterway', 'other_tags', ...vectorNameKeys]);

class VectorTileReader {
    constructor(bytes) {
        this.bytes = bytes;
        this.offset = 0;
    }

    get done() {
        return this.offset === this.bytes.length;
    }

    varint() {
        let value = 0;
        let multiplier = 1;
        for (let i = 0; i < 10 && !this.done; i++) {
            const byte = this.bytes[this.offset++];
            value += (byte & 127) * multiplier;
            if (byte < 128) return value;
            multiplier *= 128;
        }
        throw new Error('Invalid MVT varint');
    }

    advance(size) {
        if (size > this.bytes.length - this.offset) throw new Error('Truncated MVT field');
        this.offset += size;
    }

    block() {
        const size = this.varint();
        const start = this.offset;
        this.advance(size);
        return this.bytes.subarray(start, this.offset);
    }

    skip(wire) {
        switch (wire) {
            case 0: this.varint(); break;
            case 1: this.advance(8); break;
            case 2: this.block(); break;
            case 5: this.advance(4); break;
            default: throw new Error('Unsupported MVT field');
        }
    }
}

function vectorTileFields(bytes, fields) {
    const reader = new VectorTileReader(bytes);
    while (!reader.done) {
        const tag = reader.varint();
        const field = fields[tag >>> 3];
        const wire = tag & 7;
        if (field && field[0] === wire) {
            field[1](reader);
        } else {
            reader.skip(wire);
        }
    }
}

function decodeVectorValue(bytes) {
    let value;
    vectorTileFields(bytes, {1: [2, (reader) => { value = vectorTextDecoder.decode(reader.block()); }]});
    return value;
}

function decodeVectorFeature(bytes, keys, values, decodedValues, extent) {
    let type, geometry, tags;
    vectorTileFields(bytes, {
        2: [2, (reader) => { tags = reader.block(); }],
        3: [0, (reader) => { type = reader.varint(); }],
        4: [2, (reader) => { geometry = reader.block(); }],
    });
    if (![1, 2, 3].includes(type) || !geometry) return null;
    const properties = Object.create(null);
    if (tags) {
        const reader = new VectorTileReader(tags);
        while (!reader.done) {
            const key = keys[reader.varint()];
            const index = reader.varint();
            if (!key || !values[index]) continue;
            if (!decodedValues.has(index)) decodedValues.set(index, decodeVectorValue(values[index]));
            const value = decodedValues.get(index);
            if (value !== undefined) properties[key] = value;
        }
    }
    return {type, properties, geometry, extent};
}

function decodeVectorTile(buffer) {
    const features = [];
    vectorTileFields(new Uint8Array(buffer), {
        3: [2, (reader) => {
            const keys = [], values = [], layerFeatures = [];
            const decodedValues = new Map();
            let extent = 4096;
            vectorTileFields(reader.block(), {
                2: [2, (layer) => layerFeatures.push(layer.block())],
                3: [2, (layer) => {
                    const key = vectorTextDecoder.decode(layer.block());
                    keys.push(vectorStyleKeys.has(key) ? key : null);
                }],
                4: [2, (layer) => values.push(layer.block())],
                5: [0, (layer) => { extent = layer.varint(); }],
            });
            if (!extent) throw new Error('Invalid MVT extent');
            for (const feature of layerFeatures) {
                const decoded = decodeVectorFeature(feature, keys, values, decodedValues, extent);
                if (decoded) features.push(decoded);
            }
        }],
    });
    return features;
}

function vectorGeometry(geometry, extent, size) {
    const reader = new VectorTileReader(geometry);
    const paths = [];
    const scale = size / extent;
    const delta = (value) => value % 2 ? -(value + 1) / 2 : value / 2;
    let x = 0, y = 0, path;
    while (!reader.done) {
        const command = reader.varint();
        const type = command & 7;
        const count = command >>> 3;
        if (type === 7 && count === 1 && path) {
            path.closed = true;
            continue;
        }
        // Some exports encode a collapsed line with an empty LineTo.
        if (type === 2 && count === 0 && path) continue;
        if (!count || (type !== 1 && (type !== 2 || !path))) {
            throw new Error('Invalid MVT geometry command');
        }
        for (let i = 0; i < count; i++) {
            x += delta(reader.varint());
            y += delta(reader.varint());
            if (type === 1) {
                path = {points: [], closed: false};
                paths.push(path);
            }
            path.points.push([x * scale, y * scale]);
        }
    }
    return paths;
}
