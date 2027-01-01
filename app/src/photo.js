import { interpretPhoto, peOutputs, photoInput } from './inference.js';

// iOS Safari refuses canvases above about 16.7 megapixels.
const MAX_CANVAS_PIXELS = 16_000_000;
const VENDOR = new URL('../vendor/onnxruntime/', import.meta.url);
const ENCODER = new URL('../models/encoder/', import.meta.url);
export const PHOTO_DOWNLOAD_BYTES = 113_000_000;

/** Only reuse cached bytes under a content-specific URL. */
async function fetchBytes(url, onChunk, destination = null, version = '') {
	if (version) url.searchParams.set('v', version);
	const res = await fetch(url, { cache: version ? 'default' : 'no-cache' });
	if (!res.ok) throw new Error(`${url.pathname}: HTTP ${res.status}`);
	if (!res.body) {
		const buf = new Uint8Array(await res.arrayBuffer());
		onChunk(buf.length);
		if (destination) destination.set(buf);
		return destination ? destination.subarray(0, buf.length) : buf;
	}
	const reader = res.body.getReader();
	const parts = [];
	let size = 0;
	for (;;) {
		const { done, value } = await reader.read();
		if (done) break;
		if (destination) destination.set(value, size);
		else parts.push(value);
		size += value.length;
		onChunk(value.length);
	}
	if (destination) return destination.subarray(0, size);
	const out = new Uint8Array(size);
	let at = 0;
	for (const p of parts) { out.set(p, at); at += p.length; }
	return out;
}

/**
 * Download the PE-Core network in parts, its heads and the runtime. `onProgress` gets the bytes received so far,
 * `onReady` is called once everything has arrived.
 */
export async function loadPhotoSession(onProgress = () => {}, onReady = () => {}) {
	let loaded = 0;
	const count = (n) => { loaded += n; onProgress(loaded); };
	const res = await fetch(new URL('head.json', ENCODER), { cache: 'no-cache' });
	if (!res.ok) throw new Error(`head.json: HTTP ${res.status}`);
	const head = await res.json();
	const ort = await import('../vendor/onnxruntime/ort.wasm.min.mjs');
	const model = new Uint8Array(head.bytes);
	const extra = new Uint8Array(head.heads_bytes);
	const [wasm] = await Promise.all([
		fetchBytes(new URL('ort-wasm-simd-threaded.wasm', VENDOR), count, null, '4b884c203b0fa48d'),
		fetchBytes(new URL('heads.bin', ENCODER), count, extra, head.heads_sha256),
		(async () => {
			let at = 0;
			for (const name of head.parts) {
				const part = await fetchBytes(new URL(name, ENCODER), count, model.subarray(at), head.sha256);
				at += part.length;
			}
			if (at !== head.bytes) throw new Error('The photo files do not match');
		})()
	]);
	await verify(model, head.sha256);
	await verify(extra, head.heads_sha256);
	onReady();
	ort.env.wasm.wasmPaths = VENDOR.href;
	ort.env.wasm.wasmBinary = wasm.buffer;
	ort.env.wasm.numThreads = 1; // static hosts do not send the headers threads require
	// Do not keep an arena: the network is large and the worker is closed after each photo.
	const session = await ort.InferenceSession.create(model, { enableCpuMemArena: false, enableMemPattern: false });
	return { ort, model: session, head, heads: new Float32Array(extra.buffer) };
}

async function verify(bytes, sha256) {
	if (!crypto.subtle) return;
	const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
	if ([...digest].map((b) => b.toString(16).padStart(2, '0')).join('') !== sha256) throw new Error('The photo files do not match');
}

/** Run a loaded network on prepared pixels and read its answers. */
export async function runPhoto({ ort, model, head, heads }, pixels, meta, lapVar = null) {
	if (head.preprocess !== meta.preprocess) throw new Error('The photo files do not match');
	const input = new ort.Tensor('float32', pixels, [1, meta.size, meta.size, 3]);
	const output = await model.run({ pixels: input });
	return interpretPhoto(peOutputs(output.feat.data, heads, head), meta, lapVar);
}

function makeCanvas(width, height) {
	if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(width, height);
	const canvas = document.createElement('canvas');
	canvas.width = width;
	canvas.height = height;
	return canvas;
}

/**
 * Compute log1p(var(lap) * 1e4) on the native center-50% crop's grayscale luma,
 * matching lap_center50(rgb) in the notebook.
 */
export function lapCenter50(rgba, width, height) {
	const y0 = Math.floor(height / 4);
	const y1 = height - y0;
	const x0 = Math.floor(width / 4);
	const x1 = width - x0;
	const cw = x1 - x0;
	const ch = y1 - y0;
	if (cw < 3 || ch < 3) return 0;

	const luma = new Float64Array(cw * ch);
	for (let cy = 0; cy < ch; cy++) {
		const srcRow = (y0 + cy) * width + x0;
		const dstRow = cy * cw;
		for (let cx = 0; cx < cw; cx++) {
			const idx = (srcRow + cx) * 4;
			luma[dstRow + cx] = (0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2]) / 255;
		}
	}

	const n = (cw - 2) * (ch - 2);
	const laps = new Float64Array(n);
	let sum = 0;
	let k = 0;
	for (let cy = 1; cy < ch - 1; cy++) {
		const row = cy * cw;
		for (let cx = 1; cx < cw - 1; cx++) {
			const i = row + cx;
			const val = luma[i - cw] + luma[i + cw] + luma[i - 1] + luma[i + 1] - 4 * luma[i];
			laps[k++] = val;
			sum += val;
		}
	}
	const mean = sum / n;
	let sq = 0;
	for (let i = 0; i < n; i++) {
		const d = laps[i] - mean;
		sq += d * d;
	}
	return Math.log1p((sq / n) * 1e4);
}

/** Decode at natural size on white and return both resized pixels and native center-50% Laplacian sharpness. */
export async function readPhotoWithMetrics(file, size) {
	const bitmap = await createImageBitmap(file, { colorSpaceConversion: 'none', imageOrientation: 'from-image' });
	const scale = Math.min(1, Math.sqrt(MAX_CANVAS_PIXELS / (bitmap.width * bitmap.height)));
	const canvas = makeCanvas(Math.max(1, Math.floor(bitmap.width * scale)), Math.max(1, Math.floor(bitmap.height * scale)));
	const ctx = canvas.getContext('2d', { willReadFrequently: true });
	ctx.fillStyle = '#fff';
	ctx.fillRect(0, 0, canvas.width, canvas.height);
	ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
	bitmap.close();
	const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
	return {
		pixels: photoInput(data, canvas.width, canvas.height, size),
		lapVar: lapCenter50(data, canvas.width, canvas.height)
	};
}

export async function readPhoto(file, size) {
	const { pixels } = await readPhotoWithMetrics(file, size);
	return pixels;
}

let session = null;

export async function scorePhoto(pixels, meta, lapVar = null) {
	session ??= loadPhotoSession().catch((err) => {
		session = null; // allow a retry
		throw err;
	});
	return runPhoto(await session, pixels, meta, lapVar);
}

export class PhotoChecker {
	constructor(script = new URL('./photoWorker.js', import.meta.url)) {
		this.script = script;
		this.worker = null;
		this.ready = false;
	}

	start() {
		this.worker ??= new Worker(this.script, { type: 'module' });
		return this.worker;
	}

	check(file, meta, onProgress = () => {}, stallMs = 30_000) {
		const worker = this.start();
		return new Promise((resolve, reject) => {
			let timer = null;
			const stall = (ms = stallMs) => {
				clearTimeout(timer);
				timer = setTimeout(() => this.cancel('stalled'), ms);
			};
			this.reject = (err) => { clearTimeout(timer); reject(err); };
			worker.onmessage = ({ data }) => {
				if (data.type === 'progress') { stall(); onProgress(data.loaded); return; }
				if (data.type === 'running') { stall(4 * stallMs); return; }  // a slow phone needs longer to compute
				clearTimeout(timer);
				this.reject = null;
				if (data.type === 'result') { this.ready = true; resolve(data.result); } else reject(new Error(data.message));
			};
			worker.onerror = worker.onmessageerror = () => this.cancel('worker_failed');
			stall();
			try { worker.postMessage({ file, meta }); }
			catch { this.cancel('worker_failed'); }
		});
	}

	cancel(reason = 'cancelled') {
		if (this.worker) {
			this.worker.onmessage = this.worker.onerror = this.worker.onmessageerror = null;
		}
		this.worker?.terminate();
		this.worker = null;
		this.ready = false;
		const reject = this.reject;
		this.reject = null;
		reject?.(new Error(reason));
	}
}
