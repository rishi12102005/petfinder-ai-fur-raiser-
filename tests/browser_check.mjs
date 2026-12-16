// Check the app in headless Chrome against Python.
//
//   node tests/browser_check.mjs                         serves app/ on this PC
//   node tests/browser_check.mjs --base-url https://...  checks a deployed site
//
// Set PYTHON or CHROME_PATH if they are not found automatically.
// Set SHOTS to an existing folder to save a picture of each view.
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const MAX_SCORE_GAP = 0.1; // points out of 100
const TESTS = path.dirname(fileURLToPath(import.meta.url));
const APP = path.join(TESTS, '..', 'app');
const TYPES = {
  '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.wasm': 'application/wasm', '.onnx': 'application/octet-stream',
};

const chromePath = process.env.CHROME_PATH ?? [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
].find((p) => fs.existsSync(p));
if (!chromePath) throw new Error('Chrome not found. Set CHROME_PATH.');

const work = fs.mkdtempSync(path.join(os.tmpdir(), 'petfinder-check-'));
const ref = spawnSync(process.env.PYTHON ?? 'python', [path.join(TESTS, 'browser_reference.py'), work], { encoding: 'utf8' });
if (ref.status !== 0) throw new Error(`browser_reference.py failed:\n${ref.stderr}`);
const expected = JSON.parse(fs.readFileSync(path.join(work, 'expected.json'), 'utf8'));

const argAt = process.argv.indexOf('--base-url');
let base = argAt > 0 ? process.argv[argAt + 1].replace(/\/?$/, '/') : null;
let server = null;
if (!base) {
  server = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://x').pathname;
    const file = path.join(APP, url === '/' ? 'index.html' : url);
    if (!fs.existsSync(file)) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { 'content-type': TYPES[path.extname(file)] ?? 'application/octet-stream' });
    res.end(fs.readFileSync(file));
  }).listen(0, '127.0.0.1');
  await new Promise((r) => server.on('listening', r));
  base = `http://127.0.0.1:${server.address().port}/`;
}

const chrome = spawn(chromePath, ['--headless=new', '--remote-debugging-port=0',
  `--user-data-dir=${path.join(work, 'profile')}`, '--no-first-run', 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const watchdog = setTimeout(() => { console.error('Timed out after 5 minutes'); chrome.kill(); process.exit(1); }, 300_000);
const failures = [];
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) failures.push(what); };
let ws;

try {
  const endpoint = await new Promise((resolve) => {
    let log = '';
    chrome.stderr.on('data', (d) => { log += d; const m = log.match(/ws:\/\/\S+/); if (m) resolve(m[0]); });
  });
  const tabs = await (await fetch(`http://127.0.0.1:${new URL(endpoint).port}/json`)).json();
  ws = new WebSocket(tabs.find((t) => t.type === 'page').webSocketDebuggerUrl);
  await new Promise((r) => { ws.onopen = r; });

  let id = 0;
  const pending = {};
  const requests = [];
  const errors = [];
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.id) pending[m.id](m);
    else if (m.method === 'Network.requestWillBeSent') requests.push(m.params.request.url);
    else if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description);
  };
  const cmd = (method, params = {}) => new Promise((resolve) => {
    pending[++id] = resolve;
    ws.send(JSON.stringify({ id, method, params }));
  });
  const evaluate = async (body) => {
    const m = await cmd('Runtime.evaluate', { expression: `(async()=>{${body}})()`, awaitPromise: true, returnByValue: true });
    if (m.result.exceptionDetails) throw new Error(JSON.stringify(m.result.exceptionDetails));
    return m.result.result.value;
  };
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const state = () => evaluate(`const t = (i) => document.getElementById(i).textContent.trim();
    return { score: t('metric-paw'), error: t('form-error'),
      previewHidden: document.getElementById('photo-preview-wrap').classList.contains('hidden') };`);
  const upload = async (name) => {
    const doc = await cmd('DOM.getDocument');
    const input = await cmd('DOM.querySelector', { nodeId: doc.result.root.nodeId, selector: '#photo-input' });
    await cmd('DOM.setFileInputFiles', { nodeId: input.result.nodeId, files: [path.join(work, name)] });
    await wait(900);
    for (let i = 0; i < 80 && (await state()).score === 'Scoring…'; i++) await wait(250);
    return state();
  };

  for (const domain of ['Page', 'Network', 'Runtime', 'DOM']) await cmd(`${domain}.enable`);
  await cmd('Page.navigate', { url: base });
  for (let i = 0; i < 60 && !(await evaluate(`return document.readyState === 'complete' && !!document.getElementById('photo-input')`)); i++) await wait(250);
  await wait(1200);
  const badge = () => evaluate(`return document.getElementById('model-status-badge').textContent`);
  for (let i = 0; i < 60 && /Loading/.test(await badge()); i++) await wait(250);
  check(!/Loading|Unavailable/.test(await badge()), `models load (${await badge()})`);
  await evaluate(`document.getElementById('preset-senior-dog').click()`);
  await evaluate(`document.getElementById('analyze-btn').click()`);
  await wait(500);
  const risk = await evaluate(`return document.getElementById('metric-risk').textContent`);
  check(/\d%/.test(risk), `adoption risk is shown (${risk})`);
  check(!requests.some((u) => /\.onnx|\.wasm|vendor\/onnxruntime/.test(u)), 'photo model is not downloaded before an upload');

  let gap = 0;
  for (const [name, want] of Object.entries(expected)) {
    const data = fs.readFileSync(path.join(work, name)).toString('base64');
    const got = await evaluate(`
      const { readPhoto, scorePhoto } = await import(new URL('src/photo.js', document.baseURI).href);
      const meta = await (await fetch('models/photo_model.json')).json();
      const blob = new Blob([Uint8Array.from(atob('${data}'), (c) => c.charCodeAt(0))]);
      return scorePhoto(await readPhoto(blob, meta.size), meta);`);
    const diff = Math.abs(got.score - want.score);
    gap = Math.max(gap, diff);
    check(diff <= MAX_SCORE_GAP && JSON.stringify(got.tips) === JSON.stringify(want.tips),
      `${name}: score gap ${diff.toFixed(4)}, tips ${JSON.stringify(got.tips) === JSON.stringify(want.tips) ? 'match' : 'differ'}`);
  }
  console.log(`largest score gap: ${gap.toFixed(4)}`);

  const good = await upload('plain0.jpg');
  check(!good.previewHidden && good.score !== 'No Photo', `upload shows a preview and a score (${good.score})`);
  const bad = await upload('corrupt.jpg');
  check(bad.previewHidden && bad.error !== '', 'corrupt file clears the preview and shows an error');
  await upload('plain0.jpg');
  await evaluate(`document.getElementById('preset-kitten-litter').click()`);
  check((await state()).score === 'No Photo', 'preset clears the photo');
  await cmd('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  await wait(300);
  check(!(await evaluate('return document.documentElement.scrollWidth > innerWidth')), 'no horizontal overflow on a phone');

  // Views, sponsor pool, keyboard access and contrast.
  const click = (selector) => evaluate(`document.querySelector('${selector}').click()`);
  const contrast = () => evaluate(`
    const rgb = (s) => s.match(/[\\d.]+/g).map(Number);
    const lum = ([r, g, b]) => [r, g, b].map((v) => v / 255)
      .map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
      .reduce((s, v, i) => s + v * [0.2126, 0.7152, 0.0722][i], 0);
    const behind = (el) => {
      for (let n = el; n; n = n.parentElement) {
        const c = rgb(getComputedStyle(n).backgroundColor);
        if (c[3] !== 0) return c;
      }
      return [255, 255, 255];
    };
    const low = [];
    for (const el of document.querySelectorAll('body *')) {
      const ownText = [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim());
      if (!(ownText || el.matches('input, select, textarea')) || !el.getClientRects().length || el.closest(':disabled, option')) continue;
      const [a, b] = [lum(rgb(getComputedStyle(el).color)), lum(behind(el))];
      const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
      if (ratio < 4.5) low.push(el.tagName + ' ' + el.textContent.trim().slice(0, 30) + ' ' + ratio.toFixed(2));
    }
    return low;`);
  const tabStops = async () => {
    const seen = [];
    await evaluate('document.activeElement.blur(); window.scrollTo(0, 0)');
    for (let i = 0; i < 80; i++) {
      await cmd('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Tab', code: 'Tab', windowsVirtualKeyCode: 9 });
      await cmd('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Tab', code: 'Tab', windowsVirtualKeyCode: 9 });
      seen.push(await evaluate(`const e = document.activeElement;
        return { key: e.id || e.closest('form')?.className || e.dataset.view || e.tagName,
          outline: getComputedStyle(e).outlineStyle !== 'none' };`));
    }
    return seen;
  };
  await cmd('Emulation.setDeviceMetricsOverride', { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
  await click('#preset-senior-dog');
  for (const [view, wanted] of [['rescuer', ['photo-input', 'analyze-btn', 'cost-foodPerPetMonth']],
    ['donor', ['donor-name', 'sponsor-match', 'pledge-form']], ['sponsor', ['pool-size']]]) {
    await click(`[data-view=${view}]`);
    if (process.env.SHOTS) {
      const shot = await cmd('Page.captureScreenshot', { captureBeyondViewport: true });
      fs.writeFileSync(path.join(process.env.SHOTS, `${view}.png`), Buffer.from(shot.result.data, 'base64'));
    }
    const low = await contrast();
    check(low.length === 0, `${view} view text contrast is at least 4.5:1 ${low.slice(0, 3).join(' | ')}`);
    const stops = await tabStops();
    const missing = wanted.filter((k) => !stops.some((s) => s.key === k));
    check(missing.length === 0, `${view} view controls are reachable with Tab ${missing.join(' ')}`);
    check(stops.filter((s) => s.key !== 'BODY').every((s) => s.outline), `${view} view shows a focus outline`);
  }
  const pool = () => evaluate(`return [...document.querySelectorAll('#pool-rows tr')].map((r) => [...r.cells].map((c) => c.textContent))`);
  const rows = await pool();
  const risks = rows.map((r) => parseFloat(r[2]));
  check(rows.length >= 5 && risks.every((v, i) => i === 0 || v <= risks[i - 1]), `sponsor pool lists ${rows.length} pets by risk`);
  await click('[data-view=donor]');
  await evaluate(`document.querySelector('.pledge-form').requestSubmit()`);
  const after = await evaluate(`return { ledger: document.querySelectorAll('.ledger-entry').length,
    locked: document.getElementById('cost-foodPerPetMonth').disabled,
    summary: document.getElementById('pool-summary').textContent }`);
  check(after.ledger === 1 && after.locked, 'a pledge is recorded and locks the cost boxes');
  await click('#reset-campaign-btn');
  const afterReset = await evaluate(`return { ledger: document.querySelectorAll('.ledger-entry').length,
    locked: document.getElementById('cost-foodPerPetMonth').disabled }`);
  check(afterReset.ledger === 0 && !afterReset.locked, 'reset campaign clears pledges and unlocks costs');
  await click('[data-view=sponsor]');
  await cmd('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  await wait(300);
  check(!(await evaluate('return document.documentElement.scrollWidth > innerWidth')), 'sponsor view does not overflow on a phone');

  // Kaspersky antivirus injects its own requests into pages on some PCs.
  const outside = requests.filter((u) => !/^(blob|data|about):/.test(u)
    && new URL(u).origin !== new URL(base).origin && !u.includes('kaspersky'));
  check(outside.length === 0, `no requests to other sites ${outside.slice(0, 3).join(' ')}`);
  check(errors.length === 0, `no page exceptions ${errors.slice(0, 3).join(' ')}`);
} finally {
  clearTimeout(watchdog);
  ws?.close();
  chrome.kill();
  server?.close();
  await new Promise((r) => setTimeout(r, 500));
  try { fs.rmSync(work, { recursive: true, force: true }); } catch { /* Chrome may still hold a file */ }
}
console.log(failures.length ? `${failures.length} CHECKS FAILED` : 'ALL BROWSER CHECKS PASSED');
process.exitCode = failures.length ? 1 : 0;
