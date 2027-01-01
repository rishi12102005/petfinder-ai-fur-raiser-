// Runs the photo check away from the page, so a slow phone does not freeze the form.
import { loadPhotoSession, readPhotoWithMetrics, runPhoto } from './photo.js';
import { pixelSpread } from './checks.js';

/** Pixel spread below this means a blank or almost flat picture (0 to 255 scale). */
const MIN_SPREAD = 6;
let session = null;

self.onmessage = async ({ data: { file, meta } }) => {
	try {
		session ??= await loadPhotoSession((loaded) => self.postMessage({ type: 'progress', loaded }),
			() => self.postMessage({ type: 'running' }));
		const { pixels, lapVar } = await readPhotoWithMetrics(file, meta.size);
		if (pixelSpread(pixels) < MIN_SPREAD) {
			self.postMessage({ type: 'result', result: { blank: true } });
			return;
		}
		self.postMessage({ type: 'result', result: { ...await runPhoto(session, pixels, meta, lapVar), lapVar } });
	} catch (err) {
		self.postMessage({ type: 'error', message: String(err?.message ?? err) });
	}
};
