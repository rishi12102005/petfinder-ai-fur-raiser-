// ALL123-V3.2 REAL HARDWARE WEBGPU (RTX 5050, NO SWIFTSHADER!) + MOBILE-TIER CHROME BENCHMARK.
// Benchmarks:
//   1. MobileNetV3-Large (~5.5M): WASM 1T, WASM 4T COOP/COEP, Hardware WebGPU (FP32)
//   2. ConvNeXt-Tiny (~28.6M):    WASM 1T, WASM 4T COOP/COEP, Hardware WebGPU (FP32)
//   3. ViT-B/16 INT8 (101 MB):    Hardware WebGPU (via staged ort.webgpu.min.mjs + JSEP WASM)
// Measures cold load, p50/p95 inference latency, Chrome tree RSS (tests/chrome_peak.py),
// real hardware GPU adapter info, and Chrome-vs-Python parity MAE on 16 fresh_test JPEGs.

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { spawn, execFileSync } from 'node:child_process';

const ROOT = 'D:/petfinder-ai-fur-good';
const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const PYTHON = 'C:/Python314/python.exe';
const VENDOR_WASM = path.join(ROOT, 'app/vendor/onnxruntime');
const VENDOR_WGPU = path.join(ROOT, 'data/review/all123_v3_offline_candidate/vendor_webgpu');
const MODELS = path.join(ROOT, 'data/review/all123_v3_offline_candidate/models');
const PRIV = path.join(ROOT, 'data/review/all123_v3_private_audits');
const PAW_IMG = path.join(ROOT, 'data/petfinder-pawpularity-score/train');

const prepPy = `
import json, numpy as np
from pathlib import Path
from scipy.special import expit
from all123_v2_step1_verify_int8_and_licenses import unit_norm
sp = np.load(r'${PRIV}/v3_splits.npz', allow_pickle=True)
all_ids = [str(x) for x in sp['all_ids']]
te_idx = np.flatnonzero(sp['te_mask'].astype(bool))
rng = np.random.default_rng(20261231)
pk = sorted(rng.choice(len(te_idx), size=16, replace=False).tolist())
refs = {'vit_int8': {}, 'convnext_tiny': {}, 'mobilenet_v3_large': {}}
Uq = unit_norm(np.load(r'${PRIV}/paw_fresh_test_int8_embeddings.npz')['U_int8_1s'].astype(np.float64))
ord_v = json.loads(Path(r'${MODELS}/paw_ordinal_hurdle_v3.json').read_text(encoding='utf-8'))
wv, bv = np.asarray(ord_v['linear_1view']['w']), float(ord_v['linear_1view']['b'])
for k in pk:
    refs['vit_int8'][all_ids[te_idx[k]]] = {'score': float(100.0*expit(Uq[k]@wv+bv)), 'emb': Uq[k].tolist()}
for arch in ('convnext_tiny', 'mobilenet_v3_large'):
    mh = json.loads(Path(r'${PRIV}/paw_head_mobile_' + arch + '.json').read_text(encoding='utf-8'))
    wm, bm = np.asarray(mh['linear_1view']['w']), float(mh['linear_1view']['b'])
    Um = unit_norm(np.load(r'${PRIV}/mobile_' + arch + '_embeddings.npz')['U_1s'][te_idx].astype(np.float64))
    for k in pk:
        refs[arch][all_ids[te_idx[k]]] = {'score': float(100.0*expit(Um[k]@wm+bm)), 'emb': Um[k].tolist()}
items = [{'id': all_ids[te_idx[k]], 'file': f'/img/paw/{all_ids[te_idx[k]]}.jpg'} for k in pk]
print(json.dumps({'items': items, 'refs': refs}))
`;
const fixture = JSON.parse(
  execFileSync(PYTHON, ['-c', `import sys; sys.path.insert(0, r'${ROOT}/tools'); ` + prepPy], { encoding: 'utf8', maxBuffer: 30 * 1024 * 1024 })
);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json',
  '.bin': 'application/octet-stream',
  '.jpg': 'image/jpeg',
};

const pageHtml = ({ ep, threads, encUrl, headUrl, label }) => `<!doctype html>
<html><head><meta charset="utf-8"><title>${label}</title></head>
<body><pre id="log">starting ${label}...</pre>
<script type="module">
const percentile = (a, p) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))]; };
const mean = (a) => a.reduce((x, y) => x + y, 0) / Math.max(a.length, 1);

async function run() {
  const report = {
    label: '${label}',
    requestedEp: '${ep}',
    threadsRequested: ${threads},
    crossOriginIsolated: Boolean(self.crossOriginIsolated),
    webgpu: { apiPresent: Boolean(navigator.gpu), adapterAvailable: false, isFallbackAdapter: null, info: null, error: null },
  };
  if (navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      report.webgpu.adapterAvailable = Boolean(adapter);
      if (adapter) {
        report.webgpu.isFallbackAdapter = Boolean(adapter.isFallbackAdapter);
        const ai = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null);
        if (ai) report.webgpu.info = { vendor: ai.vendor, architecture: ai.architecture, device: ai.device || '', description: ai.description || '' };
      }
    } catch (e) { report.webgpu.error = String(e); }
  }

  const tLoad0 = performance.now();
  let ort;
  if ('${ep}' === 'webgpu') {
    ort = await import('/vendor_wgpu/ort.webgpu.min.mjs');
    ort.env.wasm.wasmPaths = location.origin + '/vendor_wgpu/';
    ort.env.wasm.numThreads = 1;
  } else {
    ort = await import('/vendor_wasm/ort.wasm.min.mjs');
    const wasmBuf = new Uint8Array(await (await fetch('/vendor_wasm/ort-wasm-simd-threaded.wasm')).arrayBuffer());
    ort.env.wasm.wasmPaths = location.origin + '/vendor_wasm/';
    ort.env.wasm.wasmBinary = wasmBuf.buffer;
    ort.env.wasm.numThreads = ${threads};
  }

  const head = await (await fetch('${encUrl}head.json')).json();
  let modelBytes = new Uint8Array(head.bytes);
  let off = 0;
  for (const part of head.parts) {
    const b = new Uint8Array(await (await fetch('${encUrl}' + part)).arrayBuffer());
    modelBytes.set(b, off);
    off += b.length;
  }
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', modelBytes));
  const sha = [...digest].map((x) => x.toString(16).padStart(2, '0')).join('');
  if (sha !== head.sha256) throw new Error('SHA-256 mismatch: ' + sha);

  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ['${ep}'],
    enableCpuMemArena: false,
    enableMemPattern: false,
  });
  modelBytes = null;
  report.coldLoadMs = Number((performance.now() - tLoad0).toFixed(1));
  report.modelBytes = head.bytes;
  report.sha256Verified = true;

  const { photoInput } = await import('/app/inference.js');
  const { popularity } = await import('/models/all123_v3_runtime.mjs');
  const ordHead = await (await fetch('${headUrl}')).json();
  const items = await (await fetch('/fixtures')).json();

  const canvas = new OffscreenCanvas(1, 1);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const decodeMs = [], resizeMs = [], inferMs = [], totalMs = [];
  const results = [];

  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const t0 = performance.now();
    const bmp = await createImageBitmap(await (await fetch(it.file)).blob());
    canvas.width = bmp.width; canvas.height = bmp.height;
    ctx.drawImage(bmp, 0, 0);
    const imgData = ctx.getImageData(0, 0, bmp.width, bmp.height);
    const t1 = performance.now();
    const pixels = photoInput(imgData.data, bmp.width, bmp.height, 224);
    bmp.close();
    const t2 = performance.now();
    const out = await session.run({ pixels: new ort.Tensor('float32', pixels, [1, 224, 224, 3]) });
    const feat = Array.from(out.feat.data);
    const t3 = performance.now();
    // Skip warmup item 0 from steady-state latency stats (keep in parity!)
    if (i > 0) {
      decodeMs.push(t1 - t0); resizeMs.push(t2 - t1); inferMs.push(t3 - t2); totalMs.push(t3 - t0);
    } else {
      report.firstInferMs = Number((t3 - t2).toFixed(2));
    }
    const p = popularity(ordHead, feat, null);
    results.push({ id: it.id, score: p.score, feat });
  }
  const stat = (a) => ({ mean: Number(mean(a).toFixed(2)), p50: Number(percentile(a, 50).toFixed(2)), p95: Number(percentile(a, 95).toFixed(2)) });
  report.nImages = items.length;
  report.decodeMs = stat(decodeMs);
  report.areaResizeMs = stat(resizeMs);
  report.onnxInferMs = stat(inferMs);
  report.totalPerImgMs = stat(totalMs);
  report.results = results;
  await fetch('/report', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(report) });
}
run().catch(async (e) => {
  await fetch('/report', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ error: String(e?.stack || e) }) });
});
</script></body></html>`;

async function runCase(cfg) {
  return new Promise((resolve) => {
    let report = null;
    const server = http.createServer((req, res) => {
      if (cfg.isolate) {
        res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
        res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
        res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
      }
      const u = decodeURIComponent((req.url || '/').split('?')[0]);
      if (u === '/' || u === '/index.html') { res.writeHead(200, { 'content-type': MIME['.html'] }); res.end(pageHtml(cfg)); return; }
      if (u === '/fixtures') { res.writeHead(200, { 'content-type': MIME['.json'] }); res.end(JSON.stringify(fixture.items)); return; }
      if (u === '/report' && req.method === 'POST') {
        let body = ''; req.on('data', (c) => (body += c));
        req.on('end', () => { res.writeHead(200); res.end('ok'); report = JSON.parse(body); done(); });
        return;
      }
      let fp = null;
      if (u.startsWith('/vendor_wasm/')) fp = path.join(VENDOR_WASM, u.slice('/vendor_wasm/'.length));
      else if (u.startsWith('/vendor_wgpu/')) fp = path.join(VENDOR_WGPU, u.slice('/vendor_wgpu/'.length));
      else if (u.startsWith('/models/')) fp = path.join(MODELS, u.slice('/models/'.length));
      else if (u.startsWith('/priv/')) fp = path.join(PRIV, u.slice('/priv/'.length));
      else if (u === '/app/inference.js') fp = path.join(ROOT, 'app/src/inference.js');
      else if (u.startsWith('/img/paw/')) fp = path.join(PAW_IMG, u.slice('/img/paw/'.length));
      if (!fp || !fs.existsSync(fp)) { res.writeHead(404); res.end('not found'); return; }
      res.writeHead(200, { 'content-type': MIME[path.extname(fp).toLowerCase()] || 'application/octet-stream' });
      fs.createReadStream(fp).pipe(res);
    });

    let chromeProc = null, peakProc = null, peakOut = '', finished = false;
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'v32-chrome-'));
    const timer = setTimeout(() => {
      if (!finished) { finished = true; cleanup(); resolve({ label: cfg.label, error: 'Timed out after 150s' }); }
    }, 150000);
    function cleanup() {
      clearTimeout(timer);
      try { if (peakProc) peakProc.stdin.end('\n'); } catch {}
      try { if (chromeProc) chromeProc.kill(); } catch {}
      try { server.close(); } catch {}
      try { fs.rmSync(tmpDir, { recursive: true, force: true }); } catch {}
    }
    function done() {
      if (finished) return;
      finished = true; clearTimeout(timer);
      if (peakProc) { peakProc.once('close', () => { cleanup(); finalize(); }); peakProc.stdin.end('\n'); }
      else { cleanup(); finalize(); }
    }
    function finalize() {
      if (!report || report.error) { resolve({ label: cfg.label, error: report?.error || 'Missing report' }); return; }
      const m = peakOut.match(/sample count\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)/);
      report.rssMb = m ? { baseline: Number(m[1]), peak: Number(m[2]), delta: Number(m[3]), samples: Number(m[4]) } : { raw: peakOut.trim() };
      const refMap = fixture.refs[cfg.refKey];
      const diffs = [], coss = [];
      for (const r of report.results) {
        const ref = refMap[r.id];
        diffs.push(Math.abs(r.score - ref.score));
        const nrm = Math.sqrt(r.feat.reduce((a, b) => a + b * b, 0));
        coss.push(r.feat.reduce((a, b, idx) => a + (b / nrm) * ref.emb[idx], 0));
      }
      report.chromeVsPythonRef = {
        n: diffs.length,
        scoreMae: Number((diffs.reduce((a, b) => a + b, 0) / diffs.length).toFixed(6)),
        scoreMax: Number(Math.max(...diffs).toFixed(6)),
        embCosMean: Number((coss.reduce((a, b) => a + b, 0) / coss.length).toFixed(6)),
      };
      delete report.results;
      resolve(report);
    }

    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      // DO NOT force SwiftShader! Allow real hardware NVIDIA RTX 5050 D3D12/ANGLE WebGPU!
      const args = [
        '--headless=new',
        '--no-first-run',
        '--no-default-browser-check',
        `--user-data-dir=${tmpDir}`,
        '--enable-unsafe-webgpu',
        '--ignore-gpu-blocklist',
        `http://127.0.0.1:${port}/`,
      ];
      chromeProc = spawn(CHROME, args, { stdio: 'ignore' });
      peakProc = spawn(PYTHON, [path.join(ROOT, 'tests/chrome_peak.py'), String(chromeProc.pid)], { stdio: ['pipe', 'pipe', 'pipe'] });
      peakProc.stdout.on('data', (d) => (peakOut += d.toString()));
    });
  });
}

async function main() {
  console.log('=== ALL123-V3.2 HARDWARE WEBGPU (RTX 5050) + MOBILE-TIER CHROME BENCHMARK ===');
  const mobAudit = JSON.parse(fs.readFileSync(path.join(PRIV, 'mobile_backbones_v32_audit.json'), 'utf8'));
  const mnTag = mobAudit.backbones.mobilenet_v3_large.selected_onnx;
  const cnTag = mobAudit.backbones.convnext_tiny.selected_onnx;

  const cases = [
    { label: `mobilenet_v3_large_${mnTag}_wasm_1t`, ep: 'wasm', threads: 1, isolate: false, encUrl: `/priv/enc_mobilenet_v3_large_${mnTag}/`, headUrl: '/priv/paw_head_mobile_mobilenet_v3_large.json', refKey: 'mobilenet_v3_large' },
    { label: `mobilenet_v3_large_${mnTag}_wasm_4t`, ep: 'wasm', threads: 4, isolate: true,  encUrl: `/priv/enc_mobilenet_v3_large_${mnTag}/`, headUrl: '/priv/paw_head_mobile_mobilenet_v3_large.json', refKey: 'mobilenet_v3_large' },
    { label: 'mobilenet_v3_large_fp32_webgpu',      ep: 'webgpu', threads: 1, isolate: false, encUrl: '/priv/enc_mobilenet_v3_large_fp32/',   headUrl: '/priv/paw_head_mobile_mobilenet_v3_large.json', refKey: 'mobilenet_v3_large' },
    { label: `convnext_tiny_${cnTag}_wasm_1t`,      ep: 'wasm', threads: 1, isolate: false, encUrl: `/priv/enc_convnext_tiny_${cnTag}/`,      headUrl: '/priv/paw_head_mobile_convnext_tiny.json',      refKey: 'convnext_tiny' },
    { label: `convnext_tiny_${cnTag}_wasm_4t`,      ep: 'wasm', threads: 4, isolate: true,  encUrl: `/priv/enc_convnext_tiny_${cnTag}/`,      headUrl: '/priv/paw_head_mobile_convnext_tiny.json',      refKey: 'convnext_tiny' },
    { label: 'convnext_tiny_fp32_webgpu',           ep: 'webgpu', threads: 1, isolate: false, encUrl: '/priv/enc_convnext_tiny_fp32/',        headUrl: '/priv/paw_head_mobile_convnext_tiny.json',      refKey: 'convnext_tiny' },
    { label: 'vit_b16_int8_webgpu',                 ep: 'webgpu', threads: 1, isolate: false, encUrl: '/models/encoder/',                     headUrl: '/models/paw_ordinal_hurdle_v3.json',            refKey: 'vit_int8' },
  ];

  const out = { generated_at: new Date().toISOString(), vendor_webgpu_files: fs.readdirSync(VENDOR_WGPU), runs: {} };
  for (const c of cases) {
    const r = await runCase(c);
    out.runs[c.label] = r;
    if (r.error) {
      console.log(`  [${c.label}] ERROR: ${r.error}`);
    } else {
      const gpuStr = r.webgpu?.info ? `${r.webgpu.info.vendor}/${r.webgpu.info.architecture}/${r.webgpu.info.description}` : 'none';
      console.log(`  [${c.label}] size=${(r.modelBytes/1e6).toFixed(1)}MB cold=${r.coldLoadMs}ms infer_p50=${r.onnxInferMs.p50}ms (1st=${r.firstInferMs}ms) RSS=${r.rssMb.baseline}/${r.rssMb.peak}MB (+${r.rssMb.delta}MB) mae=${r.chromeVsPythonRef.scoreMae} gpu=${gpuStr}`);
    }
  }
  const outP = path.join(PRIV, 'chrome_mobile_and_webgpu_benchmark.json');
  fs.writeFileSync(outP, JSON.stringify(out, null, 2));
  console.log(`DONE -> ${outP}`);
}

main().catch((e) => { console.error(e); process.exit(1); });
