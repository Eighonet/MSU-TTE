importScripts('vector-tile.js', 'vector-map.js');

self.onmessage = async ({data: {id, url, tileSize, tileZoom, styleZoom, pixelRatio}}) => {
    if (typeof OffscreenCanvas !== 'function' || typeof Path2D !== 'function') {
        self.postMessage({unavailable: true});
        return;
    }
    try {
        const response = await fetch(url);
        if (!response.ok) {
            self.postMessage({id});
            return;
        }
        const surface = new OffscreenCanvas(1, 1);
        const labels = renderVectorBitmap(await response.arrayBuffer(), surface, tileSize, tileZoom, styleZoom, pixelRatio);
        const image = surface.transferToImageBitmap();
        self.postMessage({id, image, labels}, [image]);
    } catch (error) {
        self.postMessage({id, error: String(error)});
    }
};
