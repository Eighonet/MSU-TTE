let vectorWorker;
let workerAvailable = typeof Worker === 'function' && typeof OffscreenCanvas === 'function';
let nextVectorJob = 0;
const workerJobs = new Map();

function stopVectorWorker() {
    workerAvailable = false;
    vectorWorker?.terminate();
    vectorWorker = null;
    for (const {reject} of workerJobs.values()) reject(new Error('Vector tile worker unavailable'));
    workerJobs.clear();
}

function renderInWorker(url, tileSize, tileZoom, styleZoom, pixelRatio) {
    if (!vectorWorker) {
        try {
            vectorWorker = new Worker('/static/js/vector-worker.js');
        } catch (error) {
            stopVectorWorker();
            throw error;
        }
        vectorWorker.onerror = vectorWorker.onmessageerror = stopVectorWorker;
        vectorWorker.onmessage = ({data: {id, image, labels, error, unavailable}}) => {
            if (unavailable) {
                stopVectorWorker();
                return;
            }
            const job = workerJobs.get(id);
            workerJobs.delete(id);
            if (!job) {
                image?.close();
            } else if (error) {
                job.reject(new Error(error));
            } else {
                job.resolve(image ? {image, labels} : null);
            }
        };
    }
    const id = ++nextVectorJob;
    return new Promise((resolve, reject) => {
        workerJobs.set(id, {resolve, reject});
        vectorWorker.postMessage({id, url, tileSize, tileZoom, styleZoom, pixelRatio});
    });
}

async function loadVectorBitmap(url, tileSize, tileZoom, styleZoom, pixelRatio) {
    if (workerAvailable) {
        try {
            return await renderInWorker(url, tileSize, tileZoom, styleZoom, pixelRatio);
        } catch (error) {
            if (workerAvailable) throw error;
        }
    }
    const response = await fetch(url);
    if (!response.ok) return null;
    const image = document.createElement('canvas');
    const labels = renderVectorBitmap(await response.arrayBuffer(), image, tileSize, tileZoom, styleZoom, pixelRatio);
    return {image, labels};
}
