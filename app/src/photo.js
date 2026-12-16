import { interpretPhoto, photoInput } from './inference.js';

// iOS Safari refuses canvases above about 16.7 megapixels.
const MAX_CANVAS_PIXELS = 16_000_000;

let session = null;

/** Load the runtime and network on first use, so visitors without a photo download neither. */
async function loadSession() {
  const ort = await import('../vendor/onnxruntime/ort.wasm.min.mjs');
  ort.env.wasm.wasmPaths = new URL('../vendor/onnxruntime/', import.meta.url).href;
  ort.env.wasm.numThreads = 1; // static hosts do not send the headers threads require
  const model = await ort.InferenceSession.create(new URL('../models/photo_model.onnx', import.meta.url).href);
  return { ort, model };
}

/** Decode at natural size on white. Colour profiles are ignored, as in the notebook. */
export async function readPhoto(file, size) {
  const bitmap = await createImageBitmap(file, { colorSpaceConversion: 'none', imageOrientation: 'from-image' });
  const scale = Math.min(1, Math.sqrt(MAX_CANVAS_PIXELS / (bitmap.width * bitmap.height)));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.floor(bitmap.width * scale));
  canvas.height = Math.max(1, Math.floor(bitmap.height * scale));
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return photoInput(data, canvas.width, canvas.height, size);
}

/** Run the network on prepared pixels and return { score, tips }. */
export async function scorePhoto(pixels, meta) {
  session ??= loadSession().catch((err) => {
    session = null; // allow a retry
    throw err;
  });
  const { ort, model } = await session;
  const input = new ort.Tensor('float32', pixels, [1, meta.size, meta.size, 3]);
  const output = await model.run({ pixels: input });
  return interpretPhoto(output.logits.data, meta);
}
