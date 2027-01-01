// ALL123-V3 STEP 4B: Real Headless Chrome WASM (1T static & 4T COOP/COEP) + WebGPU Probe & RSS Memory Benchmark.
// Serves local ORT Web WASM + clean public V3 models/encoder + 32 raw JPEGs (16 Pawpularity fresh_test + 16 PetFinder multi-photo).
// Measures cold load, createImageBitmap -> whole-photo-area-224-v1 -> WASM INT8 ONNX -> all123_v3_runtime.mjs,
// Chrome process-tree RSS via tests/chrome_peak.py, WebGPU adapter availability, and Chrome-WASM vs Python-CPU-INT8 parity.

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { spawn, execFileSync } from 'node:child_process';

const ROOT = 'D:/petfinder-ai-fur-good';
const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const PYTHON = 'C:/Python314/python.exe';
const VENDOR = path.join(ROOT, 'app/vendor/onnxruntime');
const MODELS = path.join(ROOT, 'data/review/all123_v3_offline_candidate/models');
const PRIV = path.join(ROOT, 'data/review/all123_v3_private_audits');
const PAW_IMG = path.join(ROOT, 'data/petfinder-pawpularity-score/train');
const AD_IMG = path.join(ROOT, 'data/petfinder-adoption-prediction/train_images');

// Build deterministic 32-JPEG test set + Python CPU INT8 reference scores for the 16 Pawpularity fresh_test photos
const prepPy = `
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy.special import expit
from all123_v2_step1_verify_int8_and_licenses import unit_norm
sp = np.load(r'${PRIV}/v3_splits.npz', allow_pickle=True)
all_ids = [str(x) for x in sp['all_ids']]
te_idx = np.flatnonzero(sp['te_mask'].astype(bool))
Uq = unit_norm(np.load(r'${PRIV}/paw_fresh_test_int8_embeddings.npz')['U_int8_1s'].astype(np.float64))
ord_h = json.loads(Path(r'${MODELS}/paw_ordinal_hurdle_v3.json').read_text(encoding='utf-8'))
w1, b1 = np.asarray(ord_h['linear_1view']['w']), float(ord_h['linear_1view']['b'])
rng = np.random.default_rng(20261231)
pk = sorted(rng.choice(len(te_idx), size=16, replace=False).tolist())
paw_items = [{'id': all_ids[te_idx[k]], 'file': f'/img/paw/{all_ids[te_idx[k]]}.jpg', 'py_int8_score': float(100.0*expit(Uq[k]@w1+b1)), 'py_emb': Uq[k].tolist()} for k in pk]
ad_files = sorted(Path(r'${AD_IMG}').glob('*-1.jpg'))[:200]
ad_picks = [ad_files[i].name for i in np.linspace(0, len(ad_files)-1, 16, dtype=int)]
ad_items = [{'id': fn, 'file': f'/img/ad/{fn}'} for fn in ad_picks]
print(json.dumps({'paw': paw_items, 'ad': ad_items}))
`;
const fixture = JSON.parse(
  execFileSync(PYTHON, ['-c', `import sys; sys.path.insert(0, r'${ROOT}/tools'); ` + prepPy], { encoding: 'utf8', maxBuffer: 20 * 1024 * 1024 })
);

const vendorFiles = fs.readdirSync(VENDOR);
const hasWebgpuBundle = vendorFiles.some((f) => f.toLowerCase().includes('webgpu'));

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json',
  '.bin': 'application/octet-stream',
  '.jpg': 'image/jpeg',
};

const pageHtml = (threads, encPrefix = '/models/encoder/') => `<!doctype html>
<html><head><meta charset="utf-8"><title>ALL123-V3 Chrome Benchmark (${threads}T)</title></head>
<body><pre id="log">starting...</pre>
<script type="module">
const log = (s) => { document.getElementById('log').textContent += '\\n' + s; };
const percentile = (arr, p) => {
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))];
};
const mean = (arr) => arr.reduce((a, b) => a + b, 0) / Math.max(arr.length, 1);

async function run() {
  const report = {
    mode: '${threads}T',
    threadsRequested: ${threads},
    crossOriginIsolated: Boolean(self.crossOriginIsolated),
    hardwareConcurrency: navigator.hardwareConcurrency || null,
    userAgent: navigator.userAgent,
    webgpu: { apiPresent: Boolean(navigator.gpu), adapterAvailable: false, info: null, error: null },
  };
  if (navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      report.webgpu.adapterAvailable = Boolean(adapter);
      if (adapter && adapter.requestAdapterInfo) {
        const ai = await adapter.requestAdapterInfo();
        report.webgpu.info = { vendor: ai.vendor, architecture: ai.architecture, description: ai.description };
      } else if (adapter && adapter.info) {
        report.webgpu.info = { vendor: adapter.info.vendor, architecture: adapter.info.architecture, description: adapter.info.description };
      }
    } catch (e) {
      report.webgpu.error = String(e);
    }
  }

  const tLoad0 = performance.now();
  const ort = await import('/vendor/ort.wasm.min.mjs');
  const wasmBuf = new Uint8Array(await (await fetch('/vendor/ort-wasm-simd-threaded.wasm')).arrayBuffer());
  ort.env.wasm.wasmPaths = location.origin + '/vendor/';
  ort.env.wasm.wasmBinary = wasmBuf.buffer;
  ort.env.wasm.numThreads = ${threads};

  const head = await (await fetch('${encPrefix}head.json')).json();
  let modelBytes = new Uint8Array(head.bytes);
  let off = 0;
  for (const part of head.parts) {
    const b = new Uint8Array(await (await fetch('${encPrefix}' + part)).arrayBuffer());
    modelBytes.set(b, off);
    off += b.length;
  }
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', modelBytes));
  const sha = [...digest].map((x) => x.toString(16).padStart(2, '0')).join('');
  if (sha !== head.sha256) throw new Error('Encoder SHA-256 mismatch in Chrome: ' + sha);

  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ['wasm'],
    enableCpuMemArena: false,
    enableMemPattern: false,
  });
  modelBytes = null; // explicitly release fetch copy immediately after session creation
  report.coldLoadMs = Number((performance.now() - tLoad0).toFixed(1));
  report.sha256Verified = true;
  report.modelBytes = head.bytes;
  report.encoderBits = head.bits || 8;

  const { photoInput } = await import('/app/inference.js');
  const { popularity } = await import('/models/all123_v3_runtime.mjs');
  const ordHead = await (await fetch('/models/paw_ordinal_hurdle_v3.json')).json();
  const manifest = await (await fetch('/fixtures')).json();

  const canvas = new OffscreenCanvas(1, 1);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const decodeMs = [], resizeMs = [], inferMs = [], totalMs = [];
  const pawResults = [];

  const allItems = [...manifest.paw.map((x) => ({ ...x, kind: 'paw' })), ...manifest.ad.map((x) => ({ ...x, kind: 'ad' }))];
  for (let i = 0; i < allItems.length; i++) {
    const it = allItems[i];
    const t0 = performance.now();
    const blob = await (await fetch(it.file)).blob();
    const bmp = await createImageBitmap(blob);
    canvas.width = bmp.width;
    canvas.height = bmp.height;
    ctx.drawImage(bmp, 0, 0);
    const imgData = ctx.getImageData(0, 0, bmp.width, bmp.height);
    const t1 = performance.now();
    const pixels = photoInput(imgData.data, bmp.width, bmp.height, 224);
    bmp.close();
    const t2 = performance.now();
    const out = await session.run({ pixels: new ort.Tensor('float32', pixels, [1, 224, 224, 3]) });
    const feat = Array.from(out.feat.data);
    const t3 = performance.now();
    decodeMs.push(t1 - t0);
    resizeMs.push(t2 - t1);
    inferMs.push(t3 - t2);
    totalMs.push(t3 - t0);
    if (it.kind === 'paw') {
      const p = popularity(ordHead, feat, null);
      pawResults.push({ id: it.id, score: p.score, feat });
    }
  }
  const stat = (a) => ({
    mean: Number(mean(a).toFixed(2)),
    p50: Number(percentile(a, 50).toFixed(2)),
    p95: Number(percentile(a, 95).toFixed(2)),
  });
  report.nImages = allItems.length;
  report.decodeMs = stat(decodeMs);
  report.areaResizeMs = stat(resizeMs);
  report.onnxInferMs = stat(inferMs);
  report.totalPerImgMs = stat(totalMs);
  report.pawResults = pawResults;
  await fetch('/report', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(report) });
  log('DONE');
}
run().catch(async (e) => {
  await fetch('/report', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ error: String(e?.stack || e) }) });
  log('ERROR: ' + e);
});
</script></body></html>`;

async function runMode(threads, isolateHeaders, encPrefix = '/models/encoder/') {
  return new Promise((resolve, reject) => {
    let report = null;
    const server = http.createServer((req, res) => {
      if (isolateHeaders) {
        res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
        res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
        res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
      }
      const urlPath = decodeURIComponent((req.url || '/').split('?')[0]);
      if (urlPath === '/' || urlPath === '/index.html') {
        res.writeHead(200, { 'content-type': MIME['.html'] });
        res.end(pageHtml(threads, encPrefix));
        return;
      }
      if (urlPath === '/fixtures') {
        res.writeHead(200, { 'content-type': MIME['.json'] });
        res.end(JSON.stringify({
          paw: fixture.paw.map(({ id, file }) => ({ id, file })),
          ad: fixture.ad,
        }));
        return;
      }
      if (urlPath === '/report' && req.method === 'POST') {
        let body = '';
        req.on('data', (c) => (body += c));
        req.on('end', () => {
          res.writeHead(200);
          res.end('ok');
          report = JSON.parse(body);
          done();
        });
        return;
      }
      let fp = null;
      if (urlPath.startsWith('/vendor/')) fp = path.join(VENDOR, urlPath.slice('/vendor/'.length));
      else if (urlPath.startsWith('/models/')) fp = path.join(MODELS, urlPath.slice('/models/'.length));
      else if (urlPath.startsWith('/enc4/')) fp = path.join(PRIV, 'encoder_int4', urlPath.slice('/enc4/'.length));
      else if (urlPath === '/app/inference.js') fp = path.join(ROOT, 'app/src/inference.js');
      else if (urlPath.startsWith('/img/paw/')) fp = path.join(PAW_IMG, urlPath.slice('/img/paw/'.length));
      else if (urlPath.startsWith('/img/ad/')) fp = path.join(AD_IMG, urlPath.slice('/img/ad/'.length));
      if (!fp || !fs.existsSync(fp)) {
        res.writeHead(404);
        res.end('not found');
        return;
      }
      res.writeHead(200, { 'content-type': MIME[path.extname(fp).toLowerCase()] || 'application/octet-stream' });
      fs.createReadStream(fp).pipe(res);
    });

    let chromeProc = null;
    let peakProc = null;
    let peakOut = '';
    let finished = false;
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), `v3-chrome-${threads}t-`));
    const timer = setTimeout(() => {
      if (!finished) {
        finished = true;
        cleanup();
        reject(new Error(`Chrome mode ${threads}T timed out after 180s`));
      }
    }, 180000);

    function cleanup() {
      clearTimeout(timer);
      try { if (peakProc) peakProc.stdin.end('\n'); } catch {}
      try { if (chromeProc) chromeProc.kill(); } catch {}
      try { server.close(); } catch {}
      try { fs.rmSync(tmpDir, { recursive: true, force: true }); } catch {}
    }

    function done() {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      if (peakProc) {
        peakProc.once('close', () => {
          cleanup();
          finalize();
        });
        peakProc.stdin.end('\n');
      } else {
        cleanup();
        finalize();
      }
    }

    function finalize() {
      if (!report || report.error) {
        reject(new Error(report?.error || 'Missing Chrome report'));
        return;
      }
      const m = peakOut.match(/sample count\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)/);
      report.rssMb = m
        ? { baseline: Number(m[1]), peak: Number(m[2]), delta: Number(m[3]), samples: Number(m[4]) }
        : { raw: peakOut.trim() };

      // Compare Chrome WASM scores/embeddings against Python CPU INT8 embeddings
      const scoreDiffs = [];
      const cosSims = [];
      for (const pr of report.pawResults) {
        const ref = fixture.paw.find((x) => x.id === pr.id);
        scoreDiffs.push(Math.abs(pr.score - ref.py_int8_score));
        const nrm = Math.sqrt(pr.feat.reduce((a, b) => a + b * b, 0));
        const dot = pr.feat.reduce((a, b, idx) => a + (b / nrm) * ref.py_emb[idx], 0);
        cosSims.push(dot);
      }
      report.chromeVsPythonCpuInt8 = {
        n: scoreDiffs.length,
        scoreMae: Number((scoreDiffs.reduce((a, b) => a + b, 0) / scoreDiffs.length).toFixed(6)),
        scoreMax: Number(Math.max(...scoreDiffs).toFixed(6)),
        embCosMean: Number((cosSims.reduce((a, b) => a + b, 0) / cosSims.length).toFixed(6)),
        embCosMin: Number(Math.min(...cosSims).toFixed(6)),
      };
      delete report.pawResults;
      resolve(report);
    }

    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      chromeProc = spawn(CHROME, [
        '--headless=new',
        '--disable-gpu-sandbox',
        '--no-first-run',
        '--no-default-browser-check',
        `--user-data-dir=${tmpDir}`,
        '--enable-unsafe-webgpu',
        '--use-angle=swiftshader',
        '--enable-unsafe-swiftshader',
        `http://127.0.0.1:${port}/`,
      ], { stdio: 'ignore' });
      peakProc = spawn(PYTHON, [path.join(ROOT, 'tests/chrome_peak.py'), String(chromeProc.pid)], {
        stdio: ['pipe', 'pipe', 'pipe'],
      });
      peakProc.stdout.on('data', (d) => (peakOut += d.toString()));
      chromeProc.on('error', (err) => {
        if (!finished) { finished = true; cleanup(); reject(err); }
      });
    });
  });
}

async function main() {
  console.log('=== ALL123-V3.1 STEP 4B: HEADLESS CHROME WASM (INT8 & INT4, 1T & 4T COOP/COEP) + WEBGPU BENCHMARK ===');
  const mode1t = await runMode(1, false, '/models/encoder/');
  console.log(`  [INT8 1T static] isolated=${mode1t.crossOriginIsolated} cold=${mode1t.coldLoadMs}ms onnx_p50=${mode1t.onnxInferMs.p50}ms total_p50=${mode1t.totalPerImgMs.p50}ms RSS=${mode1t.rssMb.baseline}/${mode1t.rssMb.peak}MB (+${mode1t.rssMb.delta}MB) parity_mae=${mode1t.chromeVsPythonCpuInt8.scoreMae}`);
  const mode4t = await runMode(4, true, '/models/encoder/');
  console.log(`  [INT8 4T COOP/COEP] isolated=${mode4t.crossOriginIsolated} cold=${mode4t.coldLoadMs}ms onnx_p50=${mode4t.onnxInferMs.p50}ms total_p50=${mode4t.totalPerImgMs.p50}ms RSS=${mode4t.rssMb.baseline}/${mode4t.rssMb.peak}MB (+${mode4t.rssMb.delta}MB) parity_mae=${mode4t.chromeVsPythonCpuInt8.scoreMae}`);
  let mode4tInt4 = null;
  if (fs.existsSync(path.join(PRIV, 'encoder_int4/head.json'))) {
    mode4tInt4 = await runMode(4, true, '/enc4/');
    console.log(`  [INT4 4T COOP/COEP] isolated=${mode4tInt4.crossOriginIsolated} cold=${mode4tInt4.coldLoadMs}ms onnx_p50=${mode4tInt4.onnxInferMs.p50}ms total_p50=${mode4tInt4.totalPerImgMs.p50}ms RSS=${mode4tInt4.rssMb.baseline}/${mode4tInt4.rssMb.peak}MB (+${mode4tInt4.rssMb.delta}MB) vs_int8_mae=${mode4tInt4.chromeVsPythonCpuInt8.scoreMae}`);
  }

  const out = {
    generated_at: new Date().toISOString(),
    vendor_ort_files: vendorFiles,
    ort_webgpu_bundle_present: hasWebgpuBundle,
    webgpu_note: hasWebgpuBundle
      ? 'ort.webgpu.min.mjs present'
      : 'ort.webgpu.min.mjs is NOT vendored in app/vendor/onnxruntime/ (only ort.wasm.min.mjs + ort-wasm-simd-threaded.{mjs,wasm}). Hardware WebGPU execution requires adding ort.webgpu.min.mjs + EP testing on real mobile/desktop GPUs.',
    mode_1t_static_no_coop_coep: mode1t,
    mode_4t_coop_coep: mode4t,
    mode_4t_coop_coep_int4_experimental: mode4tInt4,
  };
  const outP = path.join(PRIV, 'chrome_device_benchmark.json');
  fs.writeFileSync(outP, JSON.stringify(out, null, 2));
  console.log(`DONE -> ${outP}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
