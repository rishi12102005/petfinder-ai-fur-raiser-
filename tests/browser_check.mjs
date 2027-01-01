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
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const MAX_SCORE_GAP = 0.1; // points out of 100
const TESTS = path.dirname(fileURLToPath(import.meta.url));
const v3 = process.argv.includes('--v3');
const student = v3 || process.argv.includes('--student');
const APP = path.join(TESTS, '..', v3 ? 'data/review/v3_preview' : student ? 'data/review/student_preview' : 'app');
if (student && process.argv.includes('--base-url')) throw new Error('Local preview only');
if (student) process.env.PETFINDER_STUDENT_PREVIEW = v3 ? '3' : '1';
else delete process.env.PETFINDER_STUDENT_PREVIEW;
const TYPES = {
  '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.wasm': 'application/wasm', '.onnx': 'application/octet-stream',
  '.webp': 'image/webp', '.png': 'image/png', '.woff2': 'font/woff2', '.txt': 'text/plain',
};

const chromePath = process.env.CHROME_PATH ?? [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
].find((p) => fs.existsSync(p));
if (!chromePath) throw new Error('Chrome not found. Set CHROME_PATH.');

const real = process.argv.includes('--real');
const media = process.argv.includes('--media');
if (media && (real || process.argv.includes('--base-url'))) throw new Error('Run --media separately on the local demo.');
if (real && process.argv.includes('--base-url')) throw new Error('Local-only comparison requires the built-in local server.');
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'petfinder-check-'));
const ref = spawnSync(process.env.PYTHON ?? 'python', [path.join(TESTS, 'browser_reference.py'), work, ...(real ? ['--real'] : [])], { encoding: 'utf8' });
if (ref.status !== 0) throw new Error(`browser_reference.py failed:\n${ref.stderr}`);
const expected = JSON.parse(fs.readFileSync(path.join(work, 'expected.json'), 'utf8'));

/** Write an RGB PNG. `pixel(x, y)` returns [r, g, b]. `claim` overrides the size written in the header. */
function writePng(file, width, height, pixel, claim = null) {
  const chunk = (type, data) => {
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
    const body = Buffer.concat([Buffer.from(type), data]);
    const crc = Buffer.alloc(4); crc.writeUInt32BE(zlib.crc32(body));
    return Buffer.concat([len, body, crc]);
  };
  const head = Buffer.alloc(13);
  head.writeUInt32BE(claim?.width ?? width, 0); head.writeUInt32BE(claim?.height ?? height, 4);
  head[8] = 8; head[9] = 2;
  const rows = [];
  for (let y = 0; y < height; y++) {
    rows.push(Buffer.from([0]));
    rows.push(Buffer.from(Array.from({ length: width }, (_, x) => pixel(x, y)).flat()));
  }
  fs.writeFileSync(path.join(work, file), Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk('IHDR', head),
    chunk('IDAT', zlib.deflateSync(Buffer.concat(rows))), chunk('IEND', Buffer.alloc(0))]));
}
writePng('blank.png', 300, 300, () => [250, 250, 250]);
writePng('huge.png', 8, 8, () => [10, 200, 30], { width: 12000, height: 9000 });

const argAt = process.argv.indexOf('--base-url');
let base = argAt > 0 ? process.argv[argAt + 1].replace(/\/?$/, '/') : null;
let server = null;
let missingPart = false; // set while testing a failed photo download
let slowModels = false; // set while testing a cancelled download: send the large files at about 1 MB a second
if (!base) {
  server = http.createServer(async (req, res) => {
    const url = new URL(req.url, 'http://x').pathname;
    const file = path.join(APP, url === '/' ? 'index.html' : url);
    if (!fs.existsSync(file) || (missingPart && url.endsWith('pe-2.bin'))) { res.writeHead(404); return res.end(); }
    const body = fs.readFileSync(file);
    res.writeHead(200, { 'content-type': TYPES[path.extname(file)] ?? 'application/octet-stream', 'cache-control': 'no-store' });
    if (!slowModels || !/\.(wasm|onnx|bin)$/.test(file)) return res.end(body);
    for (let at = 0; at < body.length && !res.destroyed; at += 100_000) {
      res.write(body.subarray(at, at + 100_000));
      await new Promise((r) => setTimeout(r, 100));
    }
    res.end();
  }).listen(0, '127.0.0.1');
  await new Promise((r) => server.on('listening', r));
  base = `http://127.0.0.1:${server.address().port}/`;
}

// Ubuntu 24.04 CI runners block the namespaces Chrome's sandbox needs, so CI alone runs without it.
const chrome = spawn(chromePath, ['--headless=new', '--remote-debugging-port=0', '--enable-unsafe-swiftshader', '--do-not-de-elevate', ...(process.env.CI ? ['--no-sandbox'] : []),
  `--user-data-dir=${path.join(work, 'profile')}`, '--no-first-run', 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const limitS = Number(process.env.CHECK_TIMEOUT_S ?? 480);
const watchdog = setTimeout(() => { console.error(`Timed out after ${limitS} s`); chrome.kill(); process.exit(1); }, limitS * 1000);
const failures = [];
const check = (ok, what) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) failures.push(what); };
let ws;

const measurePeak = process.argv.includes('--peak');
browserRun: try {
  const endpoint = await new Promise((resolve, reject) => {
    let log = '';
    chrome.once('error', reject);
    chrome.once('exit', (code) => reject(new Error(`Headless Chrome exited (${code}) before connecting. ${log.slice(0, 200)}`)));
    chrome.stderr.on('data', (d) => { log += d; const m = log.match(/ws:\/\/\S+/); if (m) resolve(m[0]); });
  });
  const tabs = await (await fetch(`http://127.0.0.1:${new URL(endpoint).port}/json`)).json();
  ws = new WebSocket(tabs.find((t) => t.type === 'page').webSocketDebuggerUrl);
  await new Promise((r) => { ws.onopen = r; });

  let id = 0;
  const pending = {};
  const requests = [];
  const errors = [];
  const cspViolations = [];
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.id) { pending[m.id](m); delete pending[m.id]; }
    else if (m.method === 'Network.requestWillBeSent') requests.push(m.params.request.url);
    else if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description);
    else if (m.method === 'Log.entryAdded' && /Content Security Policy|Refused to/.test(m.params.entry.text)) cspViolations.push(m.params.entry.text);
  };
  const cmd = (method, params = {}) => new Promise((resolve) => {
    pending[++id] = resolve;
    ws.send(JSON.stringify({ id, method, params }));
  });
  // The first-visit question is answered "Yes" up front; it has its own checks near the end.
  await cmd('Page.enable');
  const answeredSource = "try { if (localStorage.getItem('fur-raiser-paused') === null) localStorage.setItem('fur-raiser-paused', 'no'); } catch {}" +
    " const open = HTMLDialogElement.prototype.showModal; HTMLDialogElement.prototype.showModal = function () { if (this.id !== 'motion-ask') open.call(this); };";
  const answered = await cmd('Page.addScriptToEvaluateOnNewDocument', { source: answeredSource });
  const evaluate = async (body) => {
    const m = await cmd('Runtime.evaluate', { expression: `(async()=>{${body}})()`, awaitPromise: true, returnByValue: true });
    if (m.result.exceptionDetails) throw new Error(JSON.stringify(m.result.exceptionDetails));
    return m.result.result.value;
  };
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  if (process.argv.includes('--portraits')) {
    await cmd('Page.navigate', {url:base});
    await wait(3000);
    await evaluate(`document.querySelector('[data-view=rescuer]').click()`);
    for (const breed of ['Siamese','Persian','Chinese Crested Dog','Greyhound','Cymric','Manx','Japanese Bobtail','Chausie']) {
      const type = ['Chinese Crested Dog','Greyhound'].includes(breed) ? '1' : '2';
      const clip = await evaluate(`
        const f=document.querySelector('#rescuer-stage');
        const before=Number(f.querySelector('canvas')?.dataset.drawn || 0);
        Object.assign(f.dataset,{type:'${type}',breed:${JSON.stringify(breed)},age:'36',count:'1',max:'',health:'1',c1:'2',c2:'7',fur:'2'});
        f.scrollIntoView({block:'center'});
        await new Promise(r=>setTimeout(r,500));
        for(let i=0;i<100 && !f.classList.contains('has3d');i++) await new Promise(r=>setTimeout(r,200));
        if(!f.classList.contains('has3d')) throw Error('Missing 3D scene');
        const canvas=f.querySelector('canvas');
        canvas.scrollIntoView({block:'center'});
        for(let i=0;i<60 && Number(canvas.dataset.drawn || 0)<=before;i++) await new Promise(r=>setTimeout(r,100));
        if(Number(canvas.dataset.drawn || 0)<=before) throw Error('No fresh frame');
        const {x,y,width,height}=canvas.getBoundingClientRect();
        return {x:x+scrollX,y:y+scrollY,width,height,scale:1};`);
      await wait(700);
      const shot=await cmd('Page.captureScreenshot',{clip,captureBeyondViewport:true});
      fs.writeFileSync(path.join(TESTS,'../data/review',breed+'.png'),Buffer.from(shot.result.data,'base64'));
      console.log('Captured',breed);
    }
    break browserRun;
  }
  const state = () => evaluate(`const t = (i) => document.getElementById(i).textContent.trim();
    return { score: t('metric-paw'), value: document.getElementById('metric-paw').dataset.score, error: t('form-error'),
      previewHidden: document.getElementById('photo-preview-wrap').classList.contains('hidden') };`);
  const upload = async (name) => {
    const doc = await cmd('DOM.getDocument');
    const input = await cmd('DOM.querySelector', { nodeId: doc.result.root.nodeId, selector: '#photo-input' });
    await cmd('DOM.setFileInputFiles', { nodeId: input.result.nodeId, files: [path.isAbsolute(name) ? name : path.join(work, name)] });
    await wait(400);
    // The first check of a visit asks before downloading the photo model.
    await evaluate(`const box = document.getElementById('photo-consent');
      if (!box.classList.contains('hidden')) document.getElementById('photo-consent-yes').click();`);
    await wait(500);
    for (let i = 0; i < 600 && (await state()).score === 'Scoring…'; i++) await wait(250);
    return state();
  };

  for (const domain of ['Page', 'Network', 'Runtime', 'DOM', 'Log']) await cmd(`${domain}.enable`);
  // The page follows the device theme, so fix it: the checks must not depend on this PC's setting.
  // Motion is pinned on, so the checks do not depend on how this computer is set.
  const deviceTheme = (value) => cmd('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value }, { name: 'prefers-reduced-motion', value: 'no-preference' }] });
  await deviceTheme('light');
  await deviceTheme('light');
  await cmd('Page.navigate', { url: base });
  for (let i = 0; i < 60 && !(await evaluate(`return document.readyState === 'complete' && !!document.getElementById('photo-input')`)); i++) await wait(250);
  await wait(1200);
  const badge = () => evaluate(`return document.getElementById('model-status-badge').textContent`);
  for (let i = 0; i < 60 && /Getting ready/.test(await badge()); i++) await wait(250);
  check(!/Getting ready|Unavailable/.test(await badge()), `models load (${await badge()})`);
  await evaluate(`document.getElementById('preset-senior-dog').click()`);
  await evaluate(`document.getElementById('analyze-btn').click()`);
  await wait(500);
  const risk = await evaluate(`return document.getElementById('metric-risk').textContent`);
  check(/\d%/.test(risk), `adoption risk is shown (${risk})`);
  check(!requests.some((u) => /\.onnx|\.wasm|vendor\/onnxruntime|models\/encoder/.test(u)), 'photo model is not downloaded before an upload');

  let gap = 0;
  let shiftGap = 0;
  let realGap = 0;
  let blurCount = 0;
  for (const [name, want] of Object.entries(expected)) {
    const data = fs.readFileSync(want.path).toString('base64');
    const got = await evaluate(`
      const { readPhotoWithMetrics, scorePhoto } = await import(new URL('src/photo.js', document.baseURI).href);
      const meta = await (await fetch('models/photo_model.json')).json();
      // Compare every output, so the range check must not hide the score here.
      if (meta.out_of_range) meta.out_of_range = { ...meta.out_of_range, threshold: Infinity };
      const blob = new Blob([Uint8Array.from(atob('${data}'), (c) => c.charCodeAt(0))]);
      const { pixels, lapVar } = await readPhotoWithMetrics(blob, meta.size);
      const result = await scorePhoto(pixels, meta, lapVar);
      return { ...result, lapVar, blur: result.tips.includes(meta.blur_calibrator?.advice) };`);
    const diff = Math.abs(got.score - want.score);
    if (name.startsWith('local-')) realGap = Math.max(realGap, diff);
    else gap = Math.max(gap, diff);
    if (want.riskShift !== undefined) shiftGap = Math.max(shiftGap, Math.abs(got.riskShift - want.riskShift));
    if (got.blur) blurCount++;
    check(diff <= MAX_SCORE_GAP && Math.abs(got.lapVar - want.lap) < 0.03 && JSON.stringify(got.tips) === JSON.stringify(want.tips) &&
      (want.riskShift === undefined || Math.abs(got.riskShift - want.riskShift) < 0.02) &&
      (want.distance === undefined || Math.abs(got.distance - want.distance) <= 0.01 * Math.max(1, Math.abs(want.distance))),
      `${name}: score gap ${diff.toFixed(4)}, tips ${JSON.stringify(got.tips) === JSON.stringify(want.tips) ? 'match' : 'differ'}`);
  }
  console.log(`largest synthetic score gap: ${gap.toFixed(4)}, blur tips: ${blurCount}`);
  console.log(`largest photo risk shift gap: ${shiftGap.toFixed(5)}`);
  if (real) console.log(`largest local data score gap: ${realGap.toFixed(4)}`);

  const DOG = expected['demo-dog.png'].path;
  const good = await upload(DOG);
  check(!good.previewHidden && good.score !== 'Not added', `upload shows a preview and a score (${good.score})`);
  check(Math.abs(parseFloat(good.value) - expected['demo-dog.png'].score) <= 0.6,
    `the background worker gives the same score as Python (${good.value} against ${expected['demo-dog.png'].score.toFixed(2)})`);
  const meta = await evaluate(`return (await (await fetch('models/photo_model.json')).json()).out_of_range ?? null`);
  // The app's drawings are not photos and the range check rightly flags them. The risk change needs a real
  // pet photo, which only --real has.
  const near = meta && Object.entries(expected).find(([, w]) => w.distance <= meta.threshold);
  if (meta) {
    const far = Object.entries(expected).find(([, w]) => w.distance > meta.threshold);
    if (far) {
      const pattern = await upload(far[1].path);
      check(pattern.score === 'Unsure' && /looks unlike the pet photos/.test(
        await evaluate(`return document.getElementById('photo-tips-list').textContent`)) &&
        await evaluate(`return document.getElementById('photo-risk').textContent === ''`),
        `an unusual picture is scored with a warning and no risk change (${far[0]}, ${pattern.score})`);
    } else check(false, 'no test picture lies outside the photo range');
    if (real) check(!!near, 'a real pet photo lies inside the photo range');
    if (!near) console.log('skip photo changes the shown risk: no real pet photo here (run with --real)');
    await upload(near ? near[1].path : DOG);
  }
  if ((!meta || near) && await evaluate(`return !!(await (await fetch('models/photo_model.json')).json()).risk_head`)) {
    const before = await evaluate(`document.getElementById('analyze-btn').click(); return { goal: document.getElementById('metric-goal').textContent, note: document.getElementById('photo-risk').textContent }`);
    await evaluate(`document.getElementById('preset-senior-dog').click(); document.getElementById('analyze-btn').click()`);
    const plain = await evaluate(`return { goal: document.getElementById('metric-goal').textContent, note: document.getElementById('photo-risk').textContent }`);
    check(/With this photo, the estimate is about \d+%/.test(before.note) && plain.note === '' && before.goal === plain.goal, `photo changes the shown risk, not the goal (${before.note})`);
  }
  // The optional 100-day outlook: fetched only when asked, and it never moves the goal.
  const slow = await evaluate(`
    document.getElementById('preset-senior-dog').click(); document.getElementById('analyze-btn').click();
    const goal = document.getElementById('metric-goal').textContent;
    const early = performance.getEntriesByType('resource').some((e) => e.name.includes('models/slow/'));
    document.getElementById('slow-btn').click();
    for (let i = 0; i < 100 && !/after 100 days: about/.test(document.getElementById('slow-risk').textContent); i++) await new Promise((r) => setTimeout(r, 100));
    return { early, goal, after: document.getElementById('metric-goal').textContent, text: document.getElementById('slow-risk').textContent,
      over30: document.getElementById('metric-risk').textContent }`);
  check(!slow.early && /after 100 days: about \d+%/.test(slow.text) && slow.goal === slow.after &&
    Number(slow.text.match(/about (\d+)%/)[1]) <= Number(slow.over30.match(/about (\d+)%/)[1]),
    `the 100-day outlook loads on request and leaves the goal alone (${slow.text.split('.')[0]})`);
  const note = () => evaluate(`return document.getElementById('photo-risk').textContent`);
  const press = (id) => evaluate(`document.getElementById('${id}').click()`);
  if (server) {
    missingPart = true;
    await evaluate(`document.getElementById('preset-senior-dog').click()`);
    const failed = await upload(DOG);
    missingPart = false;
    check(failed.score === 'Not added' || failed.score === '—', `a missing model part gives no score (${failed.score})`);
    check(/could not run/.test(await evaluate(`return document.getElementById('form-error').textContent`)) &&
      /[0-9]/.test((await upload(DOG)).value), 'the failure is explained and a second try works');
  }

  // The 100-day outlook follows the photo: never above the 30-day figure shown with it.
  const outlook = () => evaluate(`const t = (id) => document.getElementById(id).textContent;
    const pct = (s) => Number(s.match(/about (\\d+)%/)?.[1]);
    const withPhoto = t('photo-risk').match(/estimate is about (\\d+)%/);
    return { slow: pct(t('slow-risk')), over30: withPhoto ? Number(withPhoto[1]) : pct(t('metric-risk')) };`);
  const steps = [];
  await evaluate(`document.getElementById('preset-senior-dog').click(); document.getElementById('analyze-btn').click()`);
  await wait(500);
  steps.push(await outlook());
  await upload(DOG);
  await wait(500);
  steps.push(await outlook());
  if (process.env.OUTLOOK_SHOT) {
    await evaluate(`document.querySelector('[data-view=rescuer]').click(); document.getElementById('slow-risk').scrollIntoView({ block: 'center' })`);
    await wait(1500);
    const shot = await cmd('Page.captureScreenshot', {});
    fs.writeFileSync(process.env.OUTLOOK_SHOT, Buffer.from(shot.result.data, 'base64'));
  }
  await press('photo-clear');
  await wait(500);
  steps.push(await outlook());
  check(steps.every((v) => v.slow <= v.over30) && steps[2].slow === steps[0].slow,
    `the 100-day outlook follows the photo (${steps.map((v) => `${v.slow}/${v.over30}`).join(', ')})`);
  const bad = await upload('corrupt.jpg');
  check(bad.previewHidden && bad.error !== '', 'corrupt file clears the preview and shows an error');
  await upload('plain0.jpg');
  await evaluate(`document.getElementById('preset-kitten-litter').click()`);
  check((await state()).score === 'Not added', 'preset clears the photo');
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
  const driversText = await evaluate(`return [...document.querySelectorAll('#risk-factors-list li')].map((li) => li.textContent).join(' | ')`);
  check(/(higher|lower) estimate/.test(driversText), 'rescuer view shows what moved the estimate');
  check(await evaluate(`return location.hash === ''`), 'scoring does not put the profile in history');

  for (const [view, wanted] of [
    ['rescuer', ['photo-input', 'analyze-btn', 'cost-foodDogMonth']],
    ['donor', ['copy-link-btn', 'donor-name', 'sponsor-match', 'pledge-form']],
    ['sponsor', ['pool-size']],
    ['cost', ['calc-visitors', 'calc-photo-pct', 'calc-conv-pct', 'calc-avg-pledge']]
  ]) {
    await click(`[data-view=${view}]`);
    await evaluate(`document.querySelectorAll('#view-donor details.how').forEach((d) => { d.open = true; })`); // opened by the reader
    if (process.env.SHOTS) {
      const shot = await cmd('Page.captureScreenshot', { captureBeyondViewport: true });
      fs.writeFileSync(path.join(process.env.SHOTS, `${view}.png`), Buffer.from(shot.result.data, 'base64'));
    }
    await wait(900); // let the tab colours finish changing
    const low = await contrast();
    check(low.length === 0, `${view} view text contrast is at least 4.5:1 ${low.slice(0, 3).join(' | ')}`);
    if (process.env.SHOTS) {
      const again = await cmd('Page.captureScreenshot', { captureBeyondViewport: true });
      fs.writeFileSync(path.join(process.env.SHOTS, `${view}.png`), Buffer.from(again.result.data, 'base64'));
    }
    const stops = await tabStops();
    const missing = wanted.filter((k) => !stops.some((s) => s.key === k));
    check(missing.length === 0, `${view} view controls are reachable with Tab ${missing.join(' ')}`);
    check(stops.filter((s) => s.key !== 'BODY').every((s) => s.outline), `${view} view shows a focus outline`);
  }
  const pool = () => evaluate(`return [...document.querySelectorAll('#pool-rows tr')].map((r) => [...r.cells].map((c) => c.textContent))`);
  const rows = await pool();
  const risks = rows.map((r) => parseFloat(r[2]));
  check(rows.length >= 6 && risks.every((v, i) => i === 0 || v <= risks[i - 1]), `sponsor pool lists ${rows.length} pets by risk`);
  check(rows.some((r) => r[1].includes('(Your Pet)')), 'sponsor pool includes the rescuer\'s analyzed pet (Your Pet)');
  check(rows.every((r) => r.length === 6 && r[5].length > 0), 'sponsor pool displays care-focus tags for every pet');
  await evaluate(`const s = document.getElementById('pool-species'); s.value = 'cat'; s.dispatchEvent(new Event('change', {bubbles:true}));`);
  const catRows = await pool();
  check(catRows.length > 0 && catRows.length < rows.length && catRows.every((r) => /^Cat\b/.test(r[5])), `species filter shows cats only (${catRows.length})`);
  await evaluate(`const s = document.getElementById('pool-species'); s.value = 'all'; s.dispatchEvent(new Event('change', {bubbles:true}));`);
  await click('[data-view=donor]');
  check(await evaluate(`return document.getElementById('donor-pet-photo').getAttribute('src')?.endsWith('max.webp') && !document.getElementById('donor-photo-note').classList.contains('hidden')`),
    'donor view shows the labeled Max illustration when no photo is uploaded');
  const donorHero = await evaluate(`return {
    hidden: document.getElementById('donor-campaign-card').classList.contains('hidden'),
    name: document.getElementById('donor-pet-name').textContent,
    drivers: document.querySelectorAll('#donor-drivers-list li').length,
    linkDisabled: document.getElementById('copy-link-btn').disabled
  }`);
  check(!donorHero.hidden && donorHero.name === 'Max' && donorHero.drivers > 0 && !donorHero.linkDisabled,
    'donor view displays pet name, drivers, and enabled campaign link');
  check(await evaluate(`return !document.getElementById('care-passport').classList.contains('hidden') &&
    document.getElementById('passport-summary').textContent.includes('Max') &&
    document.querySelectorAll('#milestones-list .milestone-item').length > 0 &&
    document.querySelector('#care-passport').textContent.includes('Unverified profile')`),
    'care passport shows specific needs and unverified demo status');
  check(await evaluate(`return document.querySelector('.gift-preview').textContent.includes('RM 29.70') &&
    !document.querySelector('.ledger-entry')`), 'gift preview includes fees and matching without committing a pledge');
  check(await evaluate(`return document.querySelectorAll('#milestones-list details').length === 5 &&
    document.querySelectorAll('#milestones-list details[open]').length === 1 &&
    document.querySelectorAll('#milestones-list summary').length === 5`),
    'donor milestones are individually expandable on a phone');
  await evaluate(`document.querySelector('.pledge-form').requestSubmit()`);
  const after = await evaluate(`return { ledger: document.querySelectorAll('.ledger-entry').length,
    locked: document.getElementById('cost-foodDogMonth').disabled,
    summary: document.getElementById('pool-summary').textContent }`);
  check(after.ledger === 1 && after.locked && await evaluate(`return [...document.querySelector('#pet-form').elements].every(e=>e.disabled)`),
    'a pledge locks profile, photo and costs');
  check(await evaluate(`return document.querySelector('#pledge-receipt').textContent.includes('RM 29.70')`),
    'RM 20 with a match nets RM 29.70');
  await evaluate(`document.querySelector('.pledge-form').requestSubmit()`);
  check(await evaluate(`return /Cooldown/.test(document.querySelector('#pledge-error').textContent)`), 'fast repeat pledge blocked');
  const setValue = (selector, value, event = 'input') => evaluate(`
    const input = document.querySelector(${JSON.stringify(selector)});
    input.value = ${JSON.stringify(value)};
    input.dispatchEvent(new Event('${event}', {bubbles:true}));`);
  await setValue('#pool-size', '5');
  check((await pool()).length === 0 && await evaluate(`return !!document.querySelector('#pool-error').textContent`),
    'cannot shrink a pool below committed matches');
  await setValue('#pool-size', '1500');
  const labelled = (await pool()).map((r) => r[1]).filter((name) => !/Your Pet/.test(name));
  check(labelled.filter((name) => /needs review/.test(name)).join() === 'Kopi · needs review',
    'the sample pet with a serious injury, and no other sample, is marked for review');
  await click('#reset-campaign-btn');
  const afterReset = await evaluate(`return { ledger: document.querySelectorAll('.ledger-entry').length,
    locked: document.getElementById('cost-foodDogMonth').disabled }`);
  check(afterReset.ledger === 0 && !afterReset.locked, 'reset campaign clears pledges and unlocks costs');
  await setValue('#pool-policy', 'efficiency', 'change');
  check(await evaluate(`return document.querySelectorAll('.policy-result').length === 4 &&
    document.querySelector('.policy-result[aria-current]').textContent.includes('Per ringgit')`), 'compare all four policies on the same pool');
  await setValue('#pool-policy', 'protected', 'change');
  check(await evaluate(`return !document.querySelector('#litter-rule').classList.contains('hidden') && /litter/.test(document.querySelector('#litter-rule').textContent)`), 'protected policy explains the decision');
  await setValue('#pool-policy', 'efficiency', 'change');
  const secondary = await pool();
  check(secondary.length === rows.length && secondary.some((r,i)=>r[1] !== rows[i][1]), 'alternate allocation changes priorities');
  await setValue('#cost-foodDogMonth', '');
  await setValue('#cost-minorInjury', '77');
  check(await evaluate(`return document.querySelector('#metric-goal').textContent==='—' && document.querySelector('#copy-link-btn').disabled`),
    'one invalid cost keeps campaign disabled across other edits');
  await setValue('#cost-foodDogMonth', '66.55');
  await setValue('[name=Name]', 'Milo 猫');
  check((await pool()).length === 6, 'editing the profile immediately removes stale pool row');
  // An edited pet reaches the other tabs on its own, without a reload or the button.
  await evaluate(`window.__sameDocument = true`);
  await setValue('[name=Name]', 'Max');
  await setValue('[name=Health]', '1', 'change');
  await click('#analyze-btn');
  check(await evaluate(`return ['#rescuer-stage','#donor-pet-photo'].every(selector => {
    const data = document.querySelector(selector).closest('figure').dataset;
    return data.health === '1' && !data.max;
  })`), 'a healthy edited Max no longer uses the bandaged preset');
  await setValue('[name=Health]', '3', 'change');
  await setValue('[name=Breed1]', await evaluate(`return [...document.querySelector('[name=Breed1]').options].find((o) => o.text === 'Dachshund').value`), 'change');
  await click('[data-view=sponsor]');
  await evaluate(`[...document.querySelectorAll('#pool-rows tr')].find((r) => r.dataset.pet.includes('Your Pet')).click()`);
  check(await evaluate(`const s = document.querySelector('#sponsor-stage').dataset; return window.__sameDocument && s.breed === 'Dachshund' && s.max === ''`),
    'an edited breed reaches the sponsor tab, and a Dachshund named Max is not drawn as Max');
  await click('[data-view=donor]');
  check(await evaluate(`return document.querySelector('#donor-pet-photo').closest('figure').dataset.breed === 'Dachshund'`),
    'an edited breed reaches the help tab');
  await click('[data-view=rescuer]');
  const typedAge = await evaluate(`return document.querySelector('[name=Age]').value`);
  await setValue('[name=Age]', '');
  await click('[data-view=donor]');
  check(await evaluate(`return document.querySelector('#view-donor').classList.contains('hidden') && !!document.querySelector('#form-error').textContent`),
    'an edit that fails the checks does not reopen the earlier pet');
  await setValue('[name=Age]', typedAge);
  await setValue('[name=Name]', 'Milo 猫');
  await click('#analyze-btn');
  const goal = await evaluate(`return document.querySelector('#metric-goal').textContent`);
  // Exercise the clipboard-denied fallback without touching the OS clipboard.
  await evaluate(`Object.defineProperty(navigator,'clipboard',{value:undefined,configurable:true});`);
  await click('#copy-link-btn');
  for (let i = 0; i < 50 && !await evaluate(`return location.hash.startsWith('#pet=')`); i++) await wait(100);
  const shared = await evaluate(`return location.href`);
  check(shared.includes('#pet='), 'explicit share makes a donor link');
  const reloadAt = async (url) => {
    // Leave the page first. A hash-only change keeps the old document, which already shows
    // the ready badge, so the checks could run before the new load finished.
    await cmd('Page.navigate', {url: 'about:blank'});
    await cmd('Page.navigate', {url});
    await wait(600);
    for (let i = 0; i < 60 && await evaluate(`return !document.querySelector('#model-status-badge')?.classList.contains('badge-ok')`); i++) await wait(250);
  };
  await reloadAt(shared);
  check(await evaluate(`return document.querySelector('#donor-pet-name').textContent==='Milo 猫' &&
    !document.querySelector('#view-donor').classList.contains('hidden') &&
    document.querySelector('#metric-goal').textContent === ${JSON.stringify(goal)} &&
    document.querySelector('#cost-foodDogMonth').value==='66.55'`), 'donor link restores Unicode profile and exact edited goal');
  await cmd('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  check(!(await evaluate('return document.documentElement.scrollWidth > innerWidth')), 'donor view does not overflow on a phone');
  await reloadAt(base + '#pet=bad-link');
  check(await evaluate(`return document.querySelector('#form-error').getClientRects().length > 0`), 'invalid link recovery is visible');
  check(await evaluate(`return /Invalid/.test(document.querySelector('#form-error').textContent) && !document.querySelector('.pledge-form')`),
    'malformed link cannot silently fund a sample');
  await click('#preset-senior-dog');
  await click('[data-view=sponsor]');
  await cmd('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  await wait(300);
  check(!(await evaluate('return document.documentElement.scrollWidth > innerWidth')), 'sponsor view does not overflow on a phone');
  await cmd('Emulation.setDeviceMetricsOverride', { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
  await wait(300);
  check(await evaluate(`const c = document.getElementById('pool-comparison'); const cards = [...c.querySelectorAll(':scope > .policy-result')];
    return cards.reduce((w, e) => w + e.offsetWidth, 0) > c.clientWidth * 0.9`), 'the sponsor cards fill their row');
  await cmd('Emulation.setDeviceMetricsOverride', { width: 360, height: 780, deviceScaleFactor: 1, mobile: true });
  await click('[data-view=donor]');
  await wait(300);
  check(await evaluate(`return [...document.querySelectorAll('.milestone-summary strong')].every(e => e.scrollWidth <= e.clientWidth + 1)`), 'need names do not run into their amounts on a narrow phone');
  await cmd('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  await click('[data-view=cost]');
  await wait(200);
  check(!(await evaluate('return document.documentElement.scrollWidth > innerWidth')), 'cost view does not overflow on a phone');
  const bandwidth = await evaluate(`return document.getElementById('calc-bandwidth').textContent`);
  const expectedBandwidth = (1.2 + .30 * 113).toFixed(1);
  check(bandwidth === expectedBandwidth + ' GB a month', `the data estimate counts the photo download (${bandwidth})`);
  const calcAfter = await evaluate(`
    const v = document.getElementById('calc-visitors');
    v.value = '50000';
    v.dispatchEvent(new Event('input'));
    return {
      bw: document.getElementById('calc-bandwidth').textContent,
      tier: document.getElementById('calc-tier-status').textContent,
      net: document.getElementById('calc-net-raised').textContent,
      optA: document.getElementById('opt-a-breakeven').textContent,
      optB: document.getElementById('opt-b-breakeven').textContent
    };
  `);
  check(calcAfter.bw === '1755.0 GB a month' &&
    /Heavy for a free plan/.test(calcAfter.tier) && // 113 MB a photo check at this traffic
    calcAfter.net === 'RM 19,700.00' &&
    /free plan/.test(calcAfter.optA) &&
    /a month$/.test(calcAfter.optB),
    `cost calculator & 2-option break-even update live (${calcAfter.bw}, ${calcAfter.net}, OptB ${calcAfter.optB})`);
  await setValue('#calc-conv-pct','0');
  check(await evaluate(`return document.querySelector('#calc-net-raised').textContent==='RM 0.00'`), 'zero conversion raises no funds');

  // Hardening checks: each one matches an item in docs/HARDENING_PLAN.md.
  await cmd('Emulation.setDeviceMetricsOverride', { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
  await reloadAt(base);
  const text = (id) => evaluate(`return document.getElementById('${id}').textContent.trim()`);
  const shown = (id) => evaluate(`return !document.getElementById('${id}').classList.contains('hidden')`);
  check(await evaluate(`return !!document.querySelector('meta[http-equiv="Content-Security-Policy"]')`), 'page sets a content security policy');

  // Age in years gives the same estimate as the same age in months.
  await click('#preset-senior-dog');
  const inMonths = await text('metric-risk');
  await setValue('[name=Age]', '7');
  await setValue('[name=AgeUnit]', 'years', 'change');
  await click('#analyze-btn');
  check(await text('metric-risk') === inMonths && /7 years old/.test(await text('age-words')),
    `age in years matches months (${inMonths}, ${await text('age-words')})`);
  check(/^about \d+% \(/.test(inMonths), `the estimate is rounded (${inMonths})`);

  // Unrecognised text gets a warning; Malay does not.
  await setValue('[name=Description]', 'qzxv wkpj hgrt bnmq zzvx plkj');
  await click('#analyze-btn');
  check(await shown('text-warning'), 'nonsense description shows a warning');
  await setValue('[name=Description]', 'Anak kucing comel perlukan rumah baru, sudah divaksin dan sihat.');
  await click('#analyze-btn');
  check(!(await shown('text-warning')), 'Malay description shows no warning');

  // Claiming no photos lifts a kitten's estimate a lot, so the plan needs review.
  await click('#preset-kitten-litter');
  check(!(await shown('review-box')), 'sample kittens need no review');
  await setValue('[name=Quantity]', '1');
  await setValue('[name=Gender]', '2');
  await setValue('[name=PhotoAmt]', '8');
  await click('#analyze-btn');
  check(/day 21/.test(await text('advisory-list')) && /outside the goal/.test(await text('donor-advisory-list')) &&
    !(await shown('review-box')) && !(await shown('donor-review-box')),
    'young single-month plan shows a separate food advisory without triggering fraud review hold');
  await click('#open-donor');
  await evaluate(`document.querySelector('.pledge-form').requestSubmit()`);
  await wait(200);
  check(!(await shown('reviewer-box')) && !(await evaluate(`return document.querySelector('#proof-list button').disabled`)),
    'day-21 food advisory does not lock sample receipts behind reviewer approval');
  await click('#reset-campaign-btn');
  await click('[data-view=rescuer]');
  await click('#preset-kitten-litter');
  await setValue('[name=PhotoAmt]', '0');
  await click('#analyze-btn');
  check(await shown('review-box') && /photo and video counts/.test(await text('review-list')), `claiming 0 photos is flagged (${await text('review-list')})`);
  await setValue('[name=Quantity]', '20');
  await click('#analyze-btn');
  check(/vet quote/.test(await text('review-list')), 'a large goal is flagged');

  // Adding a photo corrects a count of 0.
  await click('#preset-senior-dog');
  await setValue('[name=PhotoAmt]', '0');
  await upload(DOG);
  check(await evaluate(`return document.querySelector('[name=PhotoAmt]').value === '1'`) && /set to 1/.test(await text('photo-count-note')),
    'adding a photo sets the photo count to at least 1');
  const blank = await upload('blank.png');
  check(blank.previewHidden && /blank/.test(blank.error), `a blank picture is refused (${blank.error})`);
  const huge = await upload('huge.png');
  check(huge.previewHidden && /too large/.test(huge.error), `a 108 MP photo is refused before decoding (${huge.error})`);

  // The page stays responsive while a photo is checked on a slow phone.
  await cmd('Emulation.setCPUThrottlingRate', { rate: 6 });
  await evaluate(`window.__longest = 0; new PerformanceObserver((l) => { for (const e of l.getEntries()) window.__longest = Math.max(window.__longest, e.duration); }).observe({ type: 'longtask' });`);
  await upload(DOG);
  const longest = await evaluate('return window.__longest');
  await cmd('Emulation.setCPUThrottlingRate', { rate: 1 });
  check(longest < 400, `no long freeze while checking a photo at 6x slowdown (longest task ${Math.round(longest)} ms)`);

  // Shared links: an old version-1 link still opens, is marked unverified and hides contact details.
  const link = (profile) => base + '#pet=' + Buffer.from(JSON.stringify(profile)).toString('base64url');
  const maxProfile = { Name: 'Rex call 012-345 6789', Type: 1, Breed1: 307, Breed2: 0, Gender: 1, Color1: 2, Color2: 0, Color3: 0, Age: 84,
    Quantity: 1, MaturitySize: 2, FurLength: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2, Health: 3, Fee: 0, State: 41326,
    PhotoAmt: 2, VideoAmt: 0, Description: 'Old link test' };
  const oldCosts = { foodPerPetMonth: 70, vaccinationPerPet: 60, dewormingPerPet: 5, sterilizationPerPet: 150, minorInjury: 100, seriousInjury: 600 };
  await reloadAt(link({ ...maxProfile, costs: oldCosts }));
  check(await shown('view-donor') && await shown('unverified-note') && !(await shown('form-error')),
    'an old version-1 campaign link opens and is marked unverified');
  check(await evaluate(`return document.getElementById('cost-foodDogMonth').value === '70'`), 'old link food price is kept');
  check(!/345/.test(await text('donor-pet-name')) && /removed/.test(await text('donor-pet-name')), `phone number hidden (${await text('donor-pet-name')})`);
  await evaluate(`location.hash = ${JSON.stringify(new URL(link({ ...maxProfile, v: 2, Name: 'Second link' })).hash)}`);
  await wait(500);
  check(await text('donor-pet-name') === 'Second link', 'a second link in the same tab opens');

  // The road home follows the steps taken: nothing yet, a gift, a receipt, a new pet.
  await evaluate(`localStorage.clear()`);
  await reloadAt(base);
  await click('#preset-senior-dog');
  const road = () => evaluate(`return [...document.querySelectorAll('.road-lit')].map((r) => Number(r.style.getPropertyValue('--lit')))`);
  check(JSON.stringify(await road()) === '[1,0.5,0]', `the road stops at the gift before any gift (${await road()})`);
  await click('#open-donor');
  await evaluate(`document.querySelector('.pledge-form').requestSubmit()`);
  check(JSON.stringify(await road()) === '[1,1,0.15]', `a gift lights the road to the proof stop (${await road()})`);
  check(await evaluate(`return document.querySelector('#proof-list button').disabled && !document.getElementById('reviewer-box').classList.contains('hidden')`), 'a flagged campaign holds its receipts until it is reviewed');
  await click('#review-approve');
  await evaluate(`document.querySelector('#proof-list button').click()`);
  check((await road())[2] === 1, 'a receipt completes the road');
  await click('#reset-campaign-btn');
  check(JSON.stringify(await road()) === '[1,0.5,0]', 'starting again clears the road');
  await evaluate(`localStorage.clear()`);
  await reloadAt(base);

  // Every view fits narrow phones, and stays readable in the dark theme.
  const views = ['home', 'donor', 'rescuer', 'sponsor', 'cost'];
  for (const width of [768, 390, 320]) {
    await cmd('Emulation.setDeviceMetricsOverride', { width, height: 800, deviceScaleFactor: 1, mobile: true });
    for (const view of views) {
      await click(`[data-view=${view}]`);
      await wait(200);
      check(!(await evaluate('return document.documentElement.scrollWidth > innerWidth')), `${view} view fits ${width} px`);
      if (process.env.SHOTS && width === 390) {
        const shot = await cmd('Page.captureScreenshot', { captureBeyondViewport: true });
        fs.writeFileSync(path.join(process.env.SHOTS, `${view}-phone.png`), Buffer.from(shot.result.data, 'base64'));
      }
    }
    await click('[data-view=donor]');
    await wait(200);
    check(await evaluate(`return [...document.querySelectorAll('.stop')].every((s) => { const h = s.querySelector('h2'); return !h || !h.getClientRects().length || s.querySelector('.road').getBoundingClientRect().right <= h.getBoundingClientRect().left; })`),
      `the road stays clear of the text at ${width} px`);
    const tabs = width > 680 || await evaluate(`document.getElementById('menu-toggle').click();
      const all = [...document.querySelectorAll('.view-nav button')].every((b) => { const r = b.getBoundingClientRect(); return r.width > 0 && r.left >= 0 && r.right <= innerWidth && r.bottom <= innerHeight; });
      document.getElementById('menu-toggle').click();
      return all && !document.getElementById('view-nav').classList.contains('open')`);
    check(tabs, `all five pages are reachable from the menu at ${width} px`);
  }
  await cmd('Emulation.setDeviceMetricsOverride', { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
  if (process.env.SHOTS) {
    await click('[data-view=home]');
    await wait(300);
    const shot = await cmd('Page.captureScreenshot', { captureBeyondViewport: true });
    fs.writeFileSync(path.join(process.env.SHOTS, 'home.png'), Buffer.from(shot.result.data, 'base64'));
  }

  // The 3D start scene draws, and the gift buttons change what it shows.
  await reloadAt(base);
  await click('[data-view=home]');
  await wait(3200);
  // Copies a WebGL scene into a 2D canvas so its pixels can be read.
  const pixels = (selector) => `const c = document.querySelector('${selector}'); if (!c) return null;
    const flat = Object.assign(document.createElement('canvas'), { width: c.width, height: c.height }).getContext('2d');
    flat.drawImage(c, 0, 0);
    const px = flat.getImageData(0, 0, c.width, c.height).data;`;
  const scene = () => evaluate(`${pixels('.home-pet .stage3d')}
    let solid = 0, sum = 0; for (let i = 3; i < px.length; i += 4) if (px[i] > 200) { solid++; sum += px[i - 3]; }
    return { share: solid / (px.length / 4), sum };`);
  await click('[data-gift="10"]');
  await wait(1900);
  const small = await scene();
  await click('[data-gift="50"]');
  await wait(1900);
  const large = await scene();
  check(small && small.share > 0.1, `the start page's 3D scene draws (${small?.share.toFixed(2)} of the canvas)`);
  check(small && large && small.sum !== large.sum, 'a bigger gift changes the food in the 3D bowl');

  // Only the sample Max wears the green scarf; another dog must not look like him.
  // Max keeps moving on his own, and every action ends.
  const frames = (selector) => evaluate(`return Number(document.querySelector('${selector}').dataset.drawn)`);
  const framesBefore = await frames('.home-pet .stage3d');
  await wait(1000);
  check(await frames('.home-pet .stage3d') > framesBefore + 5, 'Max is animated');
  await click('[data-act=boop]');
  await wait(3500);
  check(await evaluate(`return document.querySelector('.home-pet .stage3d').dataset.mood`) === 'rest', 'an action ends and Max rests');

  // The gestures the caption promises, made with a real pointer on the canvas.
  await evaluate(`document.querySelector('.home-pet .stage3d').scrollIntoView({ block: 'center' })`);
  await wait(300);
  const at = async (part) => evaluate(`const c = document.querySelector('.home-pet .stage3d'), b = c.getBoundingClientRect();
    const [x, y] = (Object.fromEntries(c.dataset.parts.split(' ').map((s) => s.split(':')))['${part}'] || '0.04,0.5').split(',');
    return { x: b.left + x * b.width, y: b.top + y * b.height };`);
  const mouse = (type, p, buttons = 0) => cmd('Input.dispatchMouseEvent', { type, x: p.x, y: p.y, button: buttons || type !== 'mouseMoved' ? 'left' : 'none', buttons, clickCount: 1 });
  const mood = () => evaluate(`return document.querySelector('.home-pet .stage3d').dataset.mood`);
  const tap = async (part) => { const p = await at(part); await mouse('mouseMoved', p); await mouse('mousePressed', p, 1); await mouse('mouseReleased', p); await wait(300); };
  for (const [part, wanted] of [['nose', 'boop'], ['paw', 'paw']]) {
    await tap(part);
    check(await mood() === wanted, `tapping his ${part} on the picture works (${await mood()})`);
    await mouse('mouseMoved', { x: 2, y: 2 });
    await wait(3200);
  }
  const top = await at('head');
  for (let i = 0; i < 14; i++) await mouse('mouseMoved', { x: top.x + (i % 2 ? 16 : -16), y: top.y });
  await wait(200);
  check(await mood() === 'pet', `stroking his head works (${await mood()})`);
  await mouse('mouseMoved', { x: 2, y: 2 });
  await wait(3000);
  const yaw = () => evaluate(`return Number(document.querySelector('.home-pet .stage3d').dataset.yaw)`);
  const facing = await yaw(), empty = await at('floor');
  await mouse('mouseMoved', empty);
  await mouse('mousePressed', empty, 1);
  await mouse('mouseMoved', { x: empty.x + 160, y: empty.y }, 1);
  await mouse('mouseReleased', { x: empty.x + 160, y: empty.y });
  await wait(700);
  check(Math.abs(await yaw() - facing) > 0.3, 'dragging beside Max turns the view');
  await reloadAt(base);
  await click('[data-view=home]');
  for (let i = 0; i < 100 && !await evaluate(`const f = document.querySelector('.home-pet'); return f.classList.contains('has3d') && !f.classList.contains('waiting') && !!f.querySelector('.stage3d').dataset.pet`); i++) await wait(200);
  await wait(1500);

  // Each thing Max can do changes what is drawn.
  const resting = await scene();
  for (const act of ['pet', 'paw', 'ball', 'boop']) {
    await click(`[data-act=${act}]`);
    await wait(act === 'ball' ? 1500 : 500);
    const mood = await evaluate(`return document.querySelector('.home-pet .stage3d').dataset.mood`);
    const during = await scene();
    check(mood === act && during.sum !== resting.sum, `"${act}" changes how Max looks`);
  }

  const greenShare = () => evaluate(`${pixels('.meet-photo .stage3d')}
    let green = 0; for (let i = 0; i < px.length; i += 4) if (px[i + 3] > 200 && px[i + 1] > px[i] * 1.15) green++;
    return green / (px.length / 4);`);
  await reloadAt(base);
  await click('[data-view=donor]');
  // The model is made in a worker: wait for it, not for a fixed time.
  const portraitDrawn = async (kind) => { for (let i = 0; i < 100 && !await evaluate(`return document.querySelector('.meet-photo.has3d .stage3d')?.dataset.pet?.startsWith('${kind}') || false`); i++) await wait(200); await wait(800); };
  await portraitDrawn('dog 1 max');
  const scarfed = await greenShare();
  await click('[data-view=rescuer]');
  await evaluate(`const n = document.querySelector('#pet-form [name=Name]'); n.value = 'Bella'; n.dispatchEvent(new Event('input', { bubbles: true })); document.getElementById('pet-form').requestSubmit();`);
  await wait(1000);
  await click('[data-view=donor]');
  await wait(2500);
  const plain = await greenShare();
  check(scarfed > 0.005 && plain < scarfed / 5, `only the sample Max wears the scarf (${scarfed.toFixed(3)} against ${plain.toFixed(3)})`);

  // Every dog and cat on the form gets its own model, drawn from its details.
  const portrait = () => evaluate(`const f = document.querySelector('.meet-photo'); return f.classList.contains('has3d') ? f.querySelector('.stage3d').dataset.pet : 'picture'`);
  const shade = () => evaluate(`${pixels('.meet-photo .stage3d')}
    let sum = 0; for (let i = 0; i < px.length; i += 4) if (px[i + 3] > 200) sum += px[i]; return sum;`);
  const appears = async (kind) => {
    for (let i = 0; i < 60 && !(await portrait()).startsWith(kind); i++) await wait(200);
    await wait(600);
    return portrait();
  };
  await click('[data-view=rescuer]');
  await click('#preset-kitten-litter');
  await evaluate(`document.getElementById('analyze-btn').click()`);
  const between = await portrait();
  check(between === 'picture' || between.startsWith('kitten'), `the last dog is never shown under a cat's name (${between})`);
  await click('[data-view=donor]');
  check(await appears('kitten') === 'kitten 3 1-7-0 1', `a litter of kittens is three kittens in the form's colours (${await portrait()})`);
  await evaluate(`document.querySelector('.meet-photo [data-act=paw]').focus()`);
  for (const type of ['keyDown', 'keyUp']) await cmd('Input.dispatchKeyEvent', { type, key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, ...(type === 'keyDown' ? { text: '\r' } : {}) });
  await wait(300);
  check(await evaluate(`return document.querySelector('.meet-photo .stage3d').dataset.mood === 'paw' && /offer a paw/.test(document.querySelector('.meet-photo .playsay').textContent)`), 'the keyboard can ask the kittens for a paw');
  const drawnAs = async (fields) => {
    await click('[data-view=rescuer]');
    await evaluate(`const f = document.getElementById('pet-form').elements;
      Object.entries(${JSON.stringify(fields)}).forEach(([k, v]) => { f[k].value = v; f[k].dispatchEvent(new Event('change', { bubbles: true })); });
      document.getElementById('analyze-btn').click()`);
    await click('[data-view=donor]');
    await wait(2500);
    return { pet: await portrait(), sum: await shade() };
  };
  const black = await drawnAs({ Quantity: '1', Color1: '1', Color2: '0', FurLength: '1' });
  const white = await drawnAs({ Color1: '7' });
  const fluffy = await drawnAs({ FurLength: '3' });
  check(black.pet === 'kitten 1 1-0-0 1' && white.pet === 'kitten 1 7-0-0 1' && white.sum > black.sum * 1.5, 'the colour on the form colours the cat');
  check(fluffy.pet === 'kitten 1 7-0-0 3' && fluffy.sum !== white.sum, 'the fur length on the form changes the coat');
  // A tap on a kitten at the side counts too.
  await click('[data-view=rescuer]');
  await click('#preset-kitten-litter');
  await evaluate(`document.getElementById('analyze-btn').click()`);
  await click('[data-view=donor]');
  await wait(2500);
  const side = await evaluate(`const c = document.querySelector('.meet-photo .stage3d'); c.scrollIntoView({ block: 'center' }); const b = c.getBoundingClientRect();
    const [x, y] = Object.fromEntries(c.dataset.parts.split(' ').map((s) => s.split(':'))).nose1.split(','); return { x: b.left + x * b.width, y: b.top + y * b.height };`);
  for (const type of ['mousePressed', 'mouseReleased']) await cmd('Input.dispatchMouseEvent', { type, ...side, button: 'left', clickCount: 1 });
  await wait(300);
  check(await evaluate(`return document.querySelector('.meet-photo .stage3d').dataset.mood`) === 'boop', 'a kitten at the side can be booped');
  await click('[data-view=rescuer]');
  await click('#preset-senior-dog');
  await evaluate(`const f = document.getElementById('pet-form').elements; f.Color1.value = '1'; document.getElementById('analyze-btn').click()`);
  await click('[data-view=donor]');
  check(await appears('dog 1 1') === 'dog 1 1-0-0 1', `a black dog named Max is not drawn as the sample dog (${await portrait()})`);
  await evaluate(`document.getElementById('donor-pet-photo').src = 'data:image/gif;base64,R0lGODlhAQABAAAAACw='`);
  await wait(200);
  check(await portrait() === 'picture', "a rescuer's own photo is shown instead of a model");

  // The start page offers the kittens too, and a gift does not strand anyone on one pet.
  await reloadAt(base);
  await click('[data-view=home]');
  await click('[data-who=mochi]');
  for (let i = 0; i < 60 && !await evaluate(`const f = document.querySelector('.home-pet'); return !f.classList.contains('waiting') && f.querySelector('.stage3d').dataset.pet === 'mochi'`); i++) await wait(200);
  check(await evaluate(`return document.getElementById('home-title').textContent === 'RM 20 feeds Mochi’s kittens for about 3 days' && document.querySelector('.home-pet .playbar button').textContent === 'Pet them'`), 'the start page plays with the kittens and prices their food');
  await click('#door-help');
  await wait(800);
  check(await evaluate(`return document.getElementById('donor-pet-name').textContent === 'Mochi & Siblings'`), "the kittens' gift button opens the kittens");
  await evaluate(`document.querySelector('.pledge-form').requestSubmit()`);
  await wait(400);
  await click('[data-view=home]');
  await click('[data-who=max]');
  await click('#door-help');
  await wait(400);
  check(await evaluate(`const r = document.getElementById('other-pet').getBoundingClientRect(); return r.height > 0 && r.top >= 0 && r.bottom <= innerHeight`), 'after a gift, asking for the other pet says so on the first screen');
  await click('#other-pet-btn');
  await wait(800);
  check(await evaluate(`return document.getElementById('donor-pet-name').textContent === 'Max' && document.getElementById('other-pet').classList.contains('hidden')`), 'starting again from there opens the pet that was asked for');
  await click('[data-view=rescuer]');
  await click('#unlock-btn');
  await wait(300);
  check(await evaluate(`return !document.getElementById('preset-senior-dog').disabled && document.getElementById('unlock-btn').classList.contains('hidden')`), '"Start again" beside the samples unlocks them');
  await click('#preset-senior-dog');
  await evaluate(`const f = document.getElementById('pet-form').elements; document.querySelector('[data-view=donor]').click();
    for (const c of [1, 2, 3, 4, 5, 6, 1, 7]) { f.Color1.value = c; document.getElementById('analyze-btn').click(); }`);
  for (let i = 0; i < 60 && await evaluate(`return document.querySelector('.meet-photo .stage3d')?.dataset.pet`) !== 'dog 1 7-0-0 1'; i++) await wait(200);
  check(await evaluate(`return document.querySelector('.meet-photo.has3d .stage3d')?.dataset.pet === 'dog 1 7-0-0 1'`), 'quick changes of colour end on the last one');

  // The pieces added after the audit.
  await reloadAt(base);
  await click('[data-view=home]');
  await click('[data-gift="50"]');
  await click('#door-help');
  await wait(800);
  check(await evaluate(`return document.getElementById('trail-give').textContent === 'Your RM 50'`), 'the trail names the chosen gift');
  await evaluate(`document.querySelector('.pledge-form').requestSubmit()`);
  await wait(300);
  await evaluate(`document.getElementById('review-reject').scrollIntoView({ block: 'center' })`); // where the reviewer is when they press it
  await click('#review-reject');
  await wait(300);
  check(await evaluate(`const n = document.getElementById('review-result'), r = n.getBoundingClientRect();
    return /returned/.test(n.textContent) && r.height > 0 && r.top >= 0 && r.top < innerHeight &&
      document.getElementById('unlock-btn').classList.contains('hidden') &&
      /Rejected & returned/.test(document.getElementById('ledger-list').textContent)`),
    'a rejected claim returns the gift and preserves the audit log entry');
  await evaluate(`const f = document.querySelector('.pledge-form'); [...f.querySelectorAll('.chip')].find((c) => c.textContent === 'RM 50').click(); f.requestSubmit()`);
  await wait(300);
  check(await evaluate(`return document.getElementById('trail-give').textContent === 'Your RM 50'`), 'the trail keeps the given amount');
  await click('#reset-campaign-btn');
  await evaluate(`Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true });`);
  await click('#copy-link-btn');
  for (let i = 0; i < 50 && !await evaluate(`return location.hash.startsWith('#pet=')`); i++) await wait(100);
  const signedLink = await evaluate(`return location.href`);
  const code = await evaluate(`return document.getElementById('campaign-code').textContent.match(/code (\\S{14})/)?.[1]`);
  await reloadAt(signedLink);
  await wait(400);
  check(!!code && await evaluate(`const n = document.getElementById('unverified-note'), r = n.getBoundingClientRect(); return n.textContent.includes(${JSON.stringify(code)}) && r.height > 0 && r.top >= 0 && r.top < innerHeight`), 'an untouched link shows its code on the first screen');
  // Forwarding it, from a browser with another key, keeps the rescuer's signature.
  await evaluate(`await new Promise((done) => { const d = indexedDB.deleteDatabase('fur-raiser'); d.onsuccess = d.onerror = d.onblocked = done; });
    Object.defineProperty(navigator, 'clipboard', { value: { writeText: async (t) => { window.__copied = t; } }, configurable: true });`);
  await click('#copy-link-btn');
  await wait(400);
  check(await evaluate(`return window.__copied === ${JSON.stringify(signedLink)}`), 'forwarding a link does not re-sign it');
  const tampered = await evaluate(`const [at, hash] = ${JSON.stringify(signedLink)}.split('#pet=');
    const bytes = Uint8Array.from(atob(hash.replace(/-/g, '+').replace(/_/g, '/')), (c) => c.charCodeAt(0));
    const data = JSON.parse(new TextDecoder().decode(bytes)); data.Age += 1;
    return at + '#pet=' + btoa(String.fromCharCode(...new TextEncoder().encode(JSON.stringify(data)))).replace(/\\+/g, '-').replace(/\\//g, '_').replace(/=+$/, '')`);
  await reloadAt(tampered);
  await wait(400);
  check(await evaluate(`const n = document.getElementById('unverified-note'), r = n.getBoundingClientRect(); return /changed after it was signed/.test(n.textContent) && r.top >= 0 && r.top < innerHeight`), 'an edited link is called changed on the first screen');
  await evaluate(`window.__copied = ''; Object.defineProperty(navigator, 'clipboard', { value: { writeText: async (t) => { window.__copied = t; } }, configurable: true });`);
  await click('#copy-link-btn');
  await wait(300);
  check(await evaluate(`return window.__copied === ''`), 'an edited link cannot be passed on');
  // Without crypto.subtle (plain http) nothing is called tampered, and links can still be copied.
  const none = await cmd('Page.addScriptToEvaluateOnNewDocument', { source: "Object.defineProperty(crypto, 'subtle', { value: undefined }); Object.defineProperty(navigator, 'clipboard', { value: { writeText: async (t) => { window.__copied = t; } } });" });
  await reloadAt(signedLink);
  await wait(500);
  await click('#copy-link-btn');
  await wait(300);
  check(await evaluate(`return /cannot check its signature/.test(document.getElementById('unverified-note').textContent) && window.__copied === ${JSON.stringify(signedLink)}`), 'an unchecked link is not called changed');
  await reloadAt(base);
  await click('#preset-senior-dog');
  await click('#open-donor');
  await wait(300);
  await click('#copy-chat');
  await wait(300);
  check(await evaluate(`return /#pet=/.test(window.__copied) && !/Code|undefined|null/.test(window.__copied)`), 'a browser that cannot sign still shares the plan, with no code');
  await cmd('Page.removeScriptToEvaluateOnNewDocument', { identifier: none.result.identifier });
  // The trail never names a refused amount, and a phone keeps the give button in reach.
  await reloadAt(base);
  await click('#preset-senior-dog');
  await click('#open-donor');
  await wait(400);
  await evaluate(`const i = document.querySelector('.pledge-form input'); i.value = '2500'; i.dispatchEvent(new Event('input')); document.querySelector('.pledge-form').requestSubmit()`);
  check(await evaluate(`return document.getElementById('trail-give').textContent === 'Your gift'`), 'the trail never names a refused amount');
  check(await evaluate(`const i = document.querySelector('.pledge-form input'); i.value = '20'; i.dispatchEvent(new Event('input')); return document.querySelector('.gift-preview').textContent.includes('for 4 months, your gifts alone would add RM 78.80') && [...document.querySelectorAll('.gift-preview')].slice(1).every((p) => !p.textContent.includes('each month'))`), 'the monthly figure covers food only, without the match');
  await cmd('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  await evaluate(`scrollTo(0, document.getElementById('quick-gift').getBoundingClientRect().bottom + scrollY + 20)`);
  await wait(400);
  check(await evaluate(`const b = document.getElementById('give-float').getBoundingClientRect(); return b.height > 30 && b.bottom <= innerHeight`), 'a phone shows the give button past the first one');
  await click('#give-float');
  await wait(1200);
  check(await evaluate(`return document.getElementById('give-float').classList.contains('hidden')`), 'it steps aside at the needs');
  await click('[data-view=sponsor]');
  await click('#pool-young');
  check(await evaluate(`return document.querySelector('#pool-rows small')?.getBoundingClientRect().height > 0`), 'a phone shows the backup food');
  await click('#pool-young');
  await cmd('Emulation.clearDeviceMetricsOverride');
  // The share tools, with the clipboard and downloads captured.
  await reloadAt(base);
  await evaluate(`window.__files = []; const make = URL.createObjectURL.bind(URL); URL.createObjectURL = (b) => { window.__files.push(b); return make(b); };
    HTMLAnchorElement.prototype.click = function () {};
    Object.defineProperty(navigator, 'clipboard', { value: { writeText: async (t) => { window.__copied = t; } }, configurable: true });`);
  await click('#preset-senior-dog');
  await click('#open-donor');
  await wait(800);
  await click('#copy-chat');
  await wait(400);
  check(await evaluate(`return /Max needs care/.test(window.__copied) && /#pet=/.test(window.__copied) && /Code [0-9A-Z-]{14}/.test(window.__copied)`), 'the chat message carries the needs, code and link');
  await click('#save-card');
  await wait(1500);
  check(await evaluate(`const f = window.__files.at(-1); return f?.type === 'image/png' && f.size > 20000`), 'the pet card is saved as a picture');
  await evaluate(`document.getElementById('link-details').open = true`);
  await wait(300);
  check(await evaluate(`return /"signature"/.test(document.getElementById('link-preview').textContent) && /signed link/.test(document.getElementById('link-length').textContent)`),
    'link preview displays the signed payload matching the copied link');
  await click('#copy-widget');
  await wait(400);
  const frame = await evaluate(`return window.__copied.match(/src="([^"]+)"/)[1]`);
  await evaluate(`const f = document.createElement('iframe'); f.id = 'probe'; f.src = ${JSON.stringify(frame)}; document.body.append(f)`);
  await wait(1500);
  check(await evaluate(`const d = document.getElementById('probe').contentDocument;
    return d.getElementById('name').textContent === 'Help care for Max' &&
      /RM 1,415\\.00/.test(d.getElementById('goal').textContent) &&
      /about \\d+%/.test(d.getElementById('risk').textContent) &&
      /Code [0-9A-Z-]{14}/.test(d.getElementById('code').textContent)`),
    'the listing add-on verifies the signed payload inside a frame');
  const forgedFrame = await evaluate(`const [at, hash] = ${JSON.stringify(frame)}.split('#pet=');
    const bytes = Uint8Array.from(atob(hash.replace(/-/g, '+').replace(/_/g, '/')), (c) => c.charCodeAt(0));
    const data = JSON.parse(new TextDecoder().decode(bytes)); data.Name = 'Forged';
    return at + '#pet=' + btoa(String.fromCharCode(...new TextEncoder().encode(JSON.stringify(data)))).replace(/\\+/g, '-').replace(/\\//g, '_').replace(/=+$/, '')`);
  await evaluate(`const f = document.createElement('iframe'); f.id = 'probe-bad'; f.src = ${JSON.stringify(forgedFrame)}; document.body.append(f)`);
  await wait(1000);
  check(await evaluate(`const d = document.getElementById('probe-bad').contentDocument;
    return /changed after it was signed/.test(d.getElementById('status').textContent) && d.getElementById('open').hidden`),
    'the listing add-on refuses a tampered payload');
  await evaluate(`document.getElementById('probe')?.remove(); document.getElementById('probe-bad')?.remove()`);
  await click('#evidence-btn');
  await wait(150);
  check(await evaluate(`return document.getElementById('evidence-dialog').open && /ms/.test(document.getElementById('evidence-latency').textContent)`),
    'Model & data dialog opens with live inference latency');
  await click('#evidence-close');
  await wait(100);
  check(await evaluate(`return !document.getElementById('evidence-dialog').open`), 'Model & data dialog closes cleanly');
  await click('[data-view=sponsor]');
  check(await evaluate(`return new Set([...document.querySelectorAll('.policy-result')].map((c) => c.textContent.replace(c.querySelector('strong').textContent, ''))).size === 3`), 'the three sponsor policies pay visibly different plans on load');
  await click('#pool-csv');
  check(await evaluate(`const text = await window.__files.at(-1).text(); return text.startsWith('"Order","Pet"') && text.split('\\r\\n').length >= 7`), 'the allocation downloads as CSV');
  await reloadAt(base);
  await click('[data-view=sponsor]');
  await evaluate(`document.querySelectorAll('#pool-comparison button')[2].click()`);
  check(await evaluate(`return document.getElementById('pool-policy').value === 'efficiency' && !document.getElementById('pool-caution').classList.contains('hidden')`), 'a comparison card switches the policy');
  await click('#pool-young');
  check(await evaluate(`return /backup food to hold/.test(document.getElementById('pool-rows').textContent)`), 'young pets show a backup month');

  if (real) {
    // Each built-in sample shows what its button says.
    await reloadAt(base);
    await click('[data-view=rescuer]');
    const tried = async (kind) => {
      await evaluate(`document.getElementById('metric-paw').dataset.score = ''; document.querySelector('[data-sample=${kind}]').click()`);
      for (let i = 0; i < 200; i++) {
        await evaluate(`if (!document.getElementById('photo-consent').classList.contains('hidden')) document.getElementById('photo-consent-yes').click()`);
        if (await evaluate(`return /[0-9]/.test(document.getElementById('metric-paw').dataset.score)`)) break;
        await wait(200);
      }
      return evaluate(`return document.getElementById('photo-tips-list').textContent`);
    };
    const tips = { clear: await tried('clear'), text: await tried('text'), other: await tried('other') };
    console.log('     sample tips', JSON.stringify(tips));
    check(/found nothing/.test(tips.clear) && !/looks unlike/.test(tips.clear), 'the clear sample is read as a pet photo and gets no tip');
    check(/Text or labels cover/.test(tips.text) && !/looks unlike/.test(tips.text), 'the text sample is told about its text');
    check(/looks unlike the pet photos/.test(tips.other), 'the non-pet sample is called out');
    await click('[data-view=donor]');
    check(await evaluate(`return !document.getElementById('donor-pet-photo').src.startsWith('blob:')`), 'a sample picture is not shown to donors as the pet');
    await click('[data-view=rescuer]');
    await evaluate(`document.querySelector('[data-sample=clear]').click()`);
    await wait(60);
    await upload(path.join(APP, 'assets/sample-dog.webp')); // stands in for the rescuer's own file
    await click('[data-view=donor]');
    check(await evaluate(`return document.getElementById('donor-pet-photo').src.startsWith('blob:')`), 'a file chosen while a sample is scoring is shown as the pet');
  }

  // "Keep still" holds the scene until an action is asked for, on any device setting.
  await cmd('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'reduce' }] });
  await evaluate(`localStorage.setItem('fur-raiser-paused', 'yes')`);
  await reloadAt(base);
  await click('[data-view=home]');
  // Sculpting happens in a worker, so wait for the scene rather than a fixed time.
  for (let i = 0; i < 100 && !await evaluate(`return Number(document.querySelector('.home-pet.has3d:not(.waiting) .stage3d')?.dataset.drawn || 0) > 0`); i++) await wait(200);
  await wait(1200);
  const drawn = () => evaluate(`return Number(document.querySelector('.home-pet .stage3d').dataset.drawn)`);
  const before = await drawn();
  await wait(800);
  check(before > 0 && await drawn() === before, '"Keep still" draws one still scene');
  const beforeMouse = await drawn(), picture = await scene();
  await evaluate(`document.querySelector('.home').dispatchEvent(new PointerEvent('pointermove', { pointerType: 'mouse', clientX: 1200, clientY: 100, bubbles: true }))`);
  await wait(400);
  check((await scene()).sum === picture.sum, 'held still, the pointer does not turn his head');
  await click('[data-act=pet]');
  await wait(600);
  check(await drawn() <= beforeMouse + 2 && await drawn() > beforeMouse, 'held still, an action is a single change of pose');
  await click('.letmove');
  await wait(800);
  check(await drawn() > before + 5, '"Let Max move" turns the motion on');
  await deviceTheme('light');

  // A lost WebGL context brings the picture and its caption back.
  await reloadAt(base);
  await click('[data-view=home]');
  await wait(1200);
  await evaluate(`const real = HTMLCanvasElement.prototype.getContext; window.__lost = true;
    document.querySelector('.home-pet').dataset.had = String(document.querySelectorAll('.stage3d').length);`);
  const lostCheck = await cmd('Page.addScriptToEvaluateOnNewDocument', { source: `
    const real = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (type, ...rest) {
      const ctx = real.call(this, type, ...rest);
      if (type === 'webgl2' && ctx) window.__gl = ctx;
      return ctx;
    };` });
  await reloadAt(base);
  await click('[data-view=home]');
  await wait(1200);
  await evaluate(`window.__gl.getExtension('WEBGL_lose_context').loseContext();`);
  await wait(400);
  const restored = () => evaluate(`const img = document.querySelector('.home-pet img'); return !document.querySelector('.stage3d, .has3d') && getComputedStyle(img).visibility === 'visible' && document.querySelector('.home-pet figcaption').textContent.includes('drawn by this app')`);
  check(await restored(), 'a lost WebGL context shows the picture and its caption again');
  await cmd('Page.removeScriptToEvaluateOnNewDocument', { identifier: lostCheck.result.identifier });

  // Without WebGL the page keeps its pictures.
  const blocked = await cmd('Page.addScriptToEvaluateOnNewDocument', { source: `
    const real = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (type, ...rest) { return type === 'webgl2' ? null : real.call(this, type, ...rest); };` });
  await reloadAt(base);
  await click('[data-view=home]');
  await wait(600);
  check(await restored(), 'without WebGL the start page shows the picture and its caption');
  await cmd('Page.removeScriptToEvaluateOnNewDocument', { identifier: blocked.result.identifier });

  // The start page's gift: the headline follows the food price, and the button lands on food with the amount filled in.
  await reloadAt(base);
  await click('[data-view=home]');
  await click('[data-gift="50"]');
  check(await evaluate(`return document.getElementById('home-title').textContent === 'RM 50 feeds Max for about 10 days'`), 'the headline states the gift as days of food after the fee');
  await click('#door-help');
  await wait(200);
  check(await evaluate(`const food = document.querySelector('.milestone-item[data-need="food_shelter"]');
    return food.open && food.querySelector('input').value === '50' && document.activeElement === food.querySelector('input')`), 'the gift button lands on food with RM 50 filled in');

  check(await evaluate(`const needs = [...document.querySelectorAll('.milestone-item')];
    return needs.length > 1 && needs.every((n) => /^Not checked\. Still missing: a.+\.$|^Not checked\. Still missing: proof.+\.$/.test(n.querySelector('.unverified').textContent))`), 'every need says what evidence is missing');

  // Layout: one left edge, full rows, a result panel that stays in reach, stops that land under the trail.
  for (const [width, height] of [[1280, 720], [1024, 768], [768, 900], [700, 900], [390, 844]]) {
    await cmd('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: width < 700 });
    const header = await evaluate(`return Math.round(document.querySelector('.topbar').getBoundingClientRect().height)`);
    check(header <= 80, `the header is one row at ${width} px (${header})`);
    check(await evaluate(`const r = document.querySelector('.badge-sim').getBoundingClientRect(); return r.width > 40 && r.left >= 0 && r.right <= innerWidth`), `the simulation label is visible at ${width} px`);
    if (width <= 680) await click('#menu-toggle');
    const unnamed = await evaluate(`return [...document.querySelectorAll('.view-nav button')].filter((b) => ![...b.children].some((c) => c.getClientRects().length && c.getBoundingClientRect().width > 8)).length`);
    check(unnamed === 0, `every tab shows a label at ${width} px`);
    if (width <= 680) await click('#menu-toggle');
    await click('[data-view=home]');
    const fold = await evaluate(`scrollTo(0, 0); return Math.round(document.getElementById('door-help').getBoundingClientRect().bottom)`);
    check(fold <= height, `the gift button is on the first screen at ${width} by ${height} (${fold})`);
    const edges = [];
    for (const view of ['rescuer', 'sponsor', 'cost']) {
      await click(`[data-view=${view}]`);
      await wait(100);
      edges.push(await evaluate(`return [...document.querySelectorAll('#view-${view} .card')].map((c) => Math.round(c.getBoundingClientRect().left))[0]`));
    }
    check(new Set(edges).size === 1 && edges[0] >= 16, `the three tool pages share one left edge at ${width} px (${edges})`);
    await click('[data-view=rescuer]');
    const short = await evaluate(`return [...document.querySelectorAll('#view-rescuer fieldset, .costs-card .form-grid')].filter((box) => {
      const items = [...box.children].filter((c) => c.tagName !== 'LEGEND' && c.getClientRects().length);
      if (!items.length) return false;
      const rows = new Map();
      for (const c of items) { const r = c.getBoundingClientRect(); const row = Math.round(r.top / 24); rows.set(row, Math.max(rows.get(row) || 0, r.right)); }
      const right = box.getBoundingClientRect().right;
      return [...rows.values()].some((v) => right - v >= 6);
    }).map((box) => (box.querySelector('legend') || box).textContent.trim().slice(0, 20) + ' ' + [...box.children].map((c) => Math.round(c.getBoundingClientRect().right - box.getBoundingClientRect().right) + '/' + Math.round(c.getBoundingClientRect().bottom)).join(' '))`);
    check(short.length === 0, `no field row is left part empty at ${width} px ${short.join(' | ')}`);
    if (width === 1280) {
      await evaluate('window.scrollTo(0, 700)');
      check(await evaluate(`const r = document.querySelector('.result-card').getBoundingClientRect(); return r.top >= 0 && r.bottom <= innerHeight`),
        'the care goal panel stays fully on screen beside the form');
      const covered = await evaluate(`const panel = document.querySelector('.result-card');
        return [0, 700, 1100, 1500, 1900, 9999].filter((y) => {
          scrollTo(0, y);
          return panel.getBoundingClientRect().bottom > document.querySelector('.why-card').getBoundingClientRect().top;
        })`);
      check(covered.length === 0, `the care goal panel never covers the cards below it (${covered})`);
      await evaluate('window.scrollTo(0, 0)');
    }
    await click('[data-view=donor]');
    for (const stop of ['stop-give', 'stop-proof']) {
      const gap = await evaluate(`document.documentElement.style.scrollBehavior = 'auto';
        document.querySelector('[data-stop=${stop}]').click();
        return Math.round(document.getElementById('${stop}').getBoundingClientRect().top - document.querySelector('.trail').getBoundingClientRect().bottom) || 0`); // CDP drops -0
      check(gap >= -12 && gap <= 12, `the ${stop} jump lands under the trail at ${width} px (${gap})`);
    }
    await evaluate(`document.documentElement.style.scrollBehavior = ''; window.scrollTo(0, 0)`);
    if (process.env.SHOTS) {
      for (const view of ['home', 'donor', 'rescuer', 'sponsor', 'cost']) {
        await click(`[data-view=${view}]`);
        await evaluate('window.scrollTo(0, 0)');
        await wait(250);
        const shot = await cmd('Page.captureScreenshot', { captureBeyondViewport: width === 1280 });
        fs.writeFileSync(path.join(process.env.SHOTS, `${view}-${width}.png`), Buffer.from(shot.result.data, 'base64'));
      }
    }
  }
  await cmd('Emulation.setDeviceMetricsOverride', { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
  await click('[data-view=rescuer]');
  await setValue('[name=Name]', 'Bella two');
  check(await evaluate(`return !document.getElementById('plan-stale').classList.contains('hidden')`), 'an edited form says the plan is out of date');
  await evaluate(`document.getElementById('analyze-btn').click()`);
  check(await evaluate(`return document.getElementById('plan-stale').classList.contains('hidden')`), 'calculating clears the out-of-date line');

  // The start page's pet, its species and its name must agree on the next page.
  const meet = () => evaluate(`return document.getElementById('donor-pet-name').textContent + ' | ' + document.getElementById('donor-pet-facts').textContent.split(' ')[0] + ' | ' + document.getElementById('donor-pet-photo').getAttribute('src').split('/').pop()`);
  await evaluate(`localStorage.removeItem('fur-raiser-draft')`);
  await reloadAt(base);
  await click('[data-view=donor]');
  await wait(300);
  check(await meet() === 'Max | Dog | max.webp', `the journey tab shows the start page's dog on a first visit (${await meet()})`);
  await click('[data-view=rescuer]');
  await click('#preset-senior-dog');
  await setValue('[name=Type]', '2', 'change');
  check(await evaluate(`const f = document.getElementById('pet-form').elements; return f.Name.value === '' && f.Description.value === ''`),
    'changing a sample dog to a cat drops its name and story');

  // The drawings must hold up at the edges: no gifts, a fee larger than the gift, no pets, a bad fund.
  const set = (id, value, event = 'input') => setValue(`#${id}`, value, event);
  const drawing = () => evaluate(`return ['flow-browser', 'flow-server', 'pool-ribbon', 'visitor-dots'].map((i) => document.getElementById(i).innerHTML).join('')`);
  const textOf = (id) => evaluate(`return document.getElementById('${id}').textContent`);
  await set('calc-conv-pct', '0');
  check(/nothing to draw/.test(await textOf('flow-note')) && !/NaN|Infinity/.test(await drawing()), 'no gifts draws nothing and says why');
  await set('calc-conv-pct', '2');
  await set('calc-avg-pledge', '1');
  await set('calc-method', 'fpx');
  check(!/NaN|Infinity/.test(await drawing()), 'a fee larger than the gift still draws cleanly');
  check(/more than the gifts bring in/.test(await textOf('flow-note')), 'a server dearer than the gifts is said in words');
  await set('calc-avg-pledge', '20');
  await set('calc-method', 'wallet');
  await click('[data-view=sponsor]');
  await set('pool-size', '-1');
  check(await evaluate(`return document.getElementById('pool-ribbon').children.length === 0 && !!document.getElementById('pool-error').textContent`), 'an invalid fund clears the drawing and explains');
  await set('pool-size', '1500');
  await set('pool-species', 'cat', 'change');
  await set('pool-need', 'medical', 'change');
  check(!/NaN|Infinity/.test(await drawing()), 'filtered pets draw cleanly');
  await set('pool-species', 'all', 'change');
  await set('pool-need', 'all', 'change');
  for (const [motion, moves] of [['on', true], ['still', false]]) {
    await evaluate(`document.documentElement.dataset.motion = '${motion}'`);
    await set('pool-species', 'cat', 'change'); // fewer rows, so the strands travel to new places
    await wait(100);
    const first = await evaluate(`return document.querySelector('#pool-ribbon').innerHTML`);
    await wait(150);
    check((first !== await evaluate(`return document.querySelector('#pool-ribbon').innerHTML`)) === moves,
      `the strands ${moves ? 'spring to the new split' : 'jump straight there when motion is off'}`);
    await wait(1500);
    await set('pool-species', 'all', 'change');
    await wait(1500);
  }
  await evaluate(`document.documentElement.dataset.motion = 'on'`);
  await cmd('Emulation.setEmulatedMedia', { features: [] });

  await click('#theme-toggle');
  for (const view of views) {
    await click(`[data-view=${view}]`);
    await wait(200);
    const low = await contrast();
    check(low.length === 0, `${view} view text contrast is at least 4.5:1 in the dark theme ${low.slice(0, 3).join(' | ')}`);
    if (process.env.SHOTS) {
      const shot = await cmd('Page.captureScreenshot', { captureBeyondViewport: true });
      fs.writeFileSync(path.join(process.env.SHOTS, `${view}-dark.png`), Buffer.from(shot.result.data, 'base64'));
    }
  }
  await click('#theme-toggle');

  // A draft survives a reload and can be cleared.
  await reloadAt(base);
  await setValue('[name=Name]', 'Draft Pet');
  await wait(800);
  await reloadAt(base);
  check(await evaluate(`return document.querySelector('[name=Name]').value === 'Draft Pet'`) && await shown('draft-note'), 'a reload restores the draft');
  await click('#clear-draft');
  check(await evaluate(`return document.querySelector('[name=Name]').value === 'Max' && !localStorage.getItem('fur-raiser-draft')`), 'clearing removes the draft and restores Max');
  await click('#preset-blank');
  check(await evaluate(`return document.querySelector('[name=Name]').value === '' && !document.getElementById('plan-stale').classList.contains('hidden')`), 'New blank pet clears the form for fresh entry');
  await click('#preset-senior-dog');

  // Light and dark theme.
  await click('#theme-toggle');
  check(await evaluate(`return document.documentElement.dataset.theme === 'dark' && getComputedStyle(document.documentElement).colorScheme === 'dark'`), 'dark theme switches on');
  await click('#theme-toggle');
  check(await evaluate(`return document.documentElement.dataset.theme === 'light'`), 'light theme comes back');
  check(await text('analyze-btn') === '4. Calculate care plan', 'final step label survives theme changes');
  await evaluate(`localStorage.removeItem('fur-raiser-theme')`);
  await deviceTheme('dark');
  await reloadAt(base);
  check(await evaluate(`return document.documentElement.dataset.theme === 'dark'`), 'a dark device setting is followed on a first visit');
  await deviceTheme('light');

  // Opened needs stay open after a gift, and the keyboard stays with a receipt.
  await reloadAt(base);
  await click('#preset-senior-dog');
  await click('#open-donor');
  const openNeeds = () => evaluate(`return [...document.querySelectorAll('#milestones-list details')].map((d) => d.open)`);
  check((await openNeeds())[0] === true, 'the first need starts open');
  await evaluate(`const rows = document.querySelectorAll('#milestones-list details'); rows[0].open = false; rows[2].open = true;
    rows[2].querySelector('.pledge-form').requestSubmit();`);
  await wait(300);
  check(JSON.stringify((await openNeeds()).slice(0, 3)) === '[false,false,true]', `a gift keeps the open need open (${await openNeeds()})`);
  await click('#review-approve');
  await evaluate(`const add = document.querySelector('#proof-list button'); add.focus(); add.click();`);
  check(await evaluate(`return document.getElementById('proof-list').contains(document.activeElement)`), 'adding a receipt keeps keyboard focus on that need');
  await evaluate(`localStorage.clear()`);
  await reloadAt(base);
  await evaluate(`document.querySelector('#milestones-list details').open = false`);
  await click('#preset-kitten-litter');
  check((await openNeeds())[0] === true, 'a new pet starts with its first need open');

  // A link is not made while the name or story holds contact details.
  await evaluate(`window.__copied = []; navigator.clipboard.writeText = async (t) => { window.__copied.push(t); };`);
  await setValue('[name=Name]', 'Rex 012.345.6789');
  await click('#analyze-btn');
  await click('#copy-link-btn');
  await click('#copy-passport');
  await wait(200);
  check(await evaluate(`return window.__copied.length === 0 && location.hash === ''`) &&
    /Take the phone number/.test(await text('copy-link-status')) && /Take the phone number/.test(await text('passport-copy-status')),
    'a phone number in the name blocks both links');
  await setValue('[name=Name]', 'Rex');
  await setValue('[name=Description]', 'Vaccinated 12.10.2023.');
  await click('#analyze-btn');
  await click('#copy-link-btn');
  await wait(200);
  check(await evaluate(`return window.__copied.length === 1`), 'a date in the story does not block the link');
  await click('#clear-draft');

  // Choosing another file settles a download question that is still open.
  await reloadAt(base);
  const choose = async (name) => {
    const doc = await cmd('DOM.getDocument');
    const node = await cmd('DOM.querySelector', { nodeId: doc.result.root.nodeId, selector: '#photo-input' });
    await cmd('DOM.setFileInputFiles', { nodeId: node.result.nodeId, files: [path.join(work, name)] });
    await wait(500);
  };
  await choose('plain0.jpg');
  const asked = await shown('photo-consent');
  await choose('huge.png'); // refused before the question is asked
  check(asked && !(await shown('photo-consent')), 'a bad second file closes the download question');

  // A cancelled download stops at once and leaves no error.
  slowModels = !!server;
  await reloadAt(base);
  const doc = await cmd('DOM.getDocument');
  const input = await cmd('DOM.querySelector', { nodeId: doc.result.root.nodeId, selector: '#photo-input' });
  await cmd('DOM.setFileInputFiles', { nodeId: input.result.nodeId, files: [path.join(work, 'plain0.jpg')] });
  await wait(400);
  check(await shown('photo-consent'), 'the first photo check asks before downloading');
  await click('#photo-consent-yes');
  await wait(1500);
  const progress = await text('photo-progress-text');
  const loadedMb = parseFloat(progress.split(': ')[1]);
  check(!server || (/Downloading the photo check: \d/.test(progress) && loadedMb > 0 && loadedMb < 10), `download progress is shown on a slow connection (${progress})`);
  await click('#photo-cancel');
  await wait(300);
  check(!(await shown('photo-busy')) && !(await shown('form-error')) && /about/.test(await text('metric-risk')), 'cancel stops the download and keeps the plan');
  slowModels = false;

  // One missing file must not stop the risk estimate, and the retry button recovers.
  await cmd('Network.setBlockedURLs', { urls: ['*photo_model.json*'] });
  await reloadAt(base);
  check(/about/.test(await text('metric-risk')) && /unavailable/.test(await text('model-status-badge')) && await shown('retry-load'),
    'risk estimate works when the photo settings fail to load');
  await cmd('Network.setBlockedURLs', { urls: ['*adoption_risk_model.json*'] });
  await reloadAt(base);
  for (let i = 0; i < 20 && /Getting ready/.test(await text('model-status-badge')); i++) await wait(250);
  check(/Unavailable/.test(await text('model-status-badge')) && await shown('retry-load'), 'a missing risk model shows a retry button');
  check(await shown('home-error'), 'the start page says the model did not load');
  await cmd('Network.setBlockedURLs', { urls: [] });
  await click('[data-view=home]');
  await evaluate(`document.getElementById('home-retry').focus(); document.getElementById('home-retry').click();`);
  for (let i = 0; i < 40 && await evaluate(`return document.getElementById('door-help').disabled`); i++) await wait(250);
  await wait(300);
  check(!(await shown('home-error')) && await evaluate(`return document.activeElement.id === 'door-help'`),
    'retry on the start page enables Help Max and moves focus to it');
  await cmd('Network.setBlockedURLs', { urls: ['*adoption_risk_model.json*'] });
  await reloadAt(base);
  await cmd('Network.setBlockedURLs', { urls: [] });
  await click('[data-view=rescuer]');
  await click('#retry-load');
  for (let i = 0; i < 40 && !/about/.test(await text('metric-risk')); i++) await wait(250);
  check(/about/.test(await text('metric-risk')) && !(await shown('retry-load')), 'retry recovers after the network returns');

  // A browser without WebAssembly SIMD keeps the risk estimate and hides the photo check.
  const noSimd = await cmd('Page.addScriptToEvaluateOnNewDocument', { source: 'WebAssembly.validate = () => false;' });
  await reloadAt(base);
  check(/about/.test(await text('metric-risk')) && await shown('photo-unsupported') &&
    await evaluate(`return document.getElementById('photo-input').disabled`), 'old browsers keep the estimate without the photo check');
  await cmd('Page.removeScriptToEvaluateOnNewDocument', { identifier: noSimd.result.identifier });
  await evaluate(`localStorage.clear()`);
  await reloadAt(base);
  check(cspViolations.length === 0, `no content security policy violations ${cspViolations.slice(0, 2).join(' | ')}`);

  if (media) {
    const { captureDemo } = await import('../tools/capture_demo.mjs');
    await captureDemo({cmd, evaluate, click, wait, reloadAt, base, setValue});
  }
  // Security review cases.
  const draftName = () => evaluate(`return JSON.parse(localStorage.getItem('fur-raiser-draft'))?.fields.Name`);
  const linkOf = (more) => Buffer.from(JSON.stringify({ v: 2, Name: 'Linked', Description: 'Needs care', Type: 1, Age: 84, AgeUnit: 'months', Quantity: 1, Fee: 0, PhotoAmt: 2, VideoAmt: 0, Breed1: 307, Breed2: 0, Gender: 1, Color1: 2, Color2: 0, Color3: 0, MaturitySize: 2, FurLength: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2, Health: 3, State: 41326, ...more })).toString('base64url');
  await evaluate(`localStorage.clear()`);
  await reloadAt(base);
  await setValue('[name=Name]', 'Keeper');
  await wait(800);
  await reloadAt(base + '#pet=AAAA');
  await setValue('[name=Name]', 'Passing by');
  await click('#analyze-btn');
  await wait(800);
  await click('#copy-link-btn');
  for (let i = 0; i < 50 && !await evaluate(`return location.hash.length > 20`); i++) await wait(100);
  check(await draftName() === 'Keeper', 'typing after a bad link does not replace the saved draft');
  check(await evaluate(`return location.hash.length > 20`), 'a new pet can still be shared after a bad link');
  await evaluate(`localStorage.clear()`);
  const dear = Object.fromEntries(['foodCatMonth', 'foodDogMonth', 'vaccinationPerPet', 'dewormingPerPet', 'sterilizationPerPet', 'minorInjury', 'seriousInjury'].map((k) => [k, 5000]));
  await reloadAt(base + '#pet=' + linkOf({ costs: dear }));
  await click('#preset-kitten-litter');
  await wait(800);
  check(await evaluate(`return document.getElementById('cost-foodDogMonth').value !== '5000'`), 'costs from a link do not become the visitor\'s own');
  const card = () => evaluate(`return ['name', 'goal'].map((id) => document.getElementById(id).textContent).join('|')`);
  await reloadAt(base + 'widget.html#pet=' + linkOf({}));
  await wait(1500);
  const firstCard = await card();
  await evaluate(`location.hash = 'pet=!!!'`);
  await wait(500);
  check(/Linked\|.+/.test(firstCard) && /unavailable\|$/.test(await card()), 'the care card drops old content after a bad link');
  await evaluate(`location.hash = 'pet=${linkOf({ Type: '__proto__' })}'`);
  await wait(800);
  check(/unavailable/.test(await card()), 'the care card refuses a link the app refuses');
  await evaluate(`localStorage.clear()`);
  await reloadAt(base);

  // The page moves from the first visit, whatever the device setting; "Keep still" stops it.
  for (const [value, paused] of [['no-preference', false], ['reduce', false], ['reduce', true]]) {
    await cmd('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value }] });
    await evaluate(`localStorage.clear(); if (${paused}) localStorage.setItem('fur-raiser-paused', 'yes')`);
    await reloadAt(base);
    await wait(2000);
    const bowl = () => evaluate(`return document.getElementById('gift-bowl').toDataURL()`);
    await evaluate(`document.querySelector('[data-gift="50"]').click()`);
    await wait(100);
    const first = await bowl();
    await wait(150);
    const second = await bowl();
    await wait(5000);
    const rest = await bowl();
    await wait(300);
    const on = !paused;
    check((first !== second) === on && rest === await bowl(), `kibble ${on ? 'falls and settles' : 'stays still'}`);
    check(await evaluate(`return document.documentElement.dataset.motion`) === (on ? 'on' : 'still'), `the motion switch is ${on ? 'on' : 'off'} with ${value}`);
  }

  // The first-visit question, and Back between tabs.
  await cmd('Page.removeScriptToEvaluateOnNewDocument', { identifier: answered.result.identifier });
  await cmd('Emulation.setEmulatedMedia', { features: [] });
  const fresh = async () => { await evaluate(`localStorage.clear()`); await reloadAt(base); await wait(1500); };
  const askOpen = () => evaluate(`return document.getElementById('motion-ask').open`);
  const answer = (v) => evaluate(`document.querySelector('#motion-ask button[value=${v}]').click()`);
  const stage = () => evaluate(`const c = [...document.querySelectorAll('.stage3d')].find((x) => x.offsetParent); return c ? { layers: Number(c.dataset.layers), drawn: Number(c.dataset.drawn || 0), ratio: c.width / c.clientWidth } : null`);
  const tab = async (name) => { await click(`[data-view=${name}]`); for (let i = 0; i < 150 && !(await stage())?.drawn; i++) await wait(200); await wait(1500); };
  const movesOn = async (name) => { await tab(name); const a = await stage(); await wait(900); const b = await stage(); return { more: b.drawn - a.drawn, ratio: b.ratio, layers: b.layers }; };
  const stored = () => evaluate(`return [localStorage.getItem('fur-raiser-paused'), localStorage.getItem('fur-raiser-graphics'), document.documentElement.dataset.motion].join()`);
  await cmd('Emulation.setDeviceMetricsOverride', { width: 1280, height: 900, deviceScaleFactor: 2, mobile: false });
  for (const choice of ['yes', 'no']) {
    await fresh();
    check(await askOpen(), `a first visit is asked about graphics and movement (${choice})`);
    for (let i = 0; i < 150 && !(await stage())?.drawn; i++) await wait(200);
    await wait(600);
    const a = await stage(); await wait(900);
    check(a.drawn > 0 && (await stage()).drawn === a.drawn, 'the pets stay still until the question is answered');
    await answer(choice);
    check(!await askOpen() && await stored() === (choice === 'yes' ? 'no,full,on' : 'yes,limited,still'), `"${choice}" closes the question and is kept (${await stored()})`);
    await click('#preset-senior-dog');
    for (const view of ['home', 'donor', 'sponsor']) {
      const r = await movesOn(view);
      check(choice === 'yes' ? r.more > 5 && r.ratio > 1.9 : r.more === 0 && Math.abs(r.ratio - 1) < 0.02 && r.layers === 5, `"${choice}": the ${view} pet ${choice === 'yes' ? 'moves, drawn sharp' : 'is still, drawn at limited detail'} (${r.more} frames, x${r.ratio.toFixed(2)})`);
    }
    const kept = await stored();
    await reloadAt(base); await wait(800);
    check(await askOpen(), `"${choice}" is asked again when the page is reopened`);
    for (const type of ['keyDown', 'keyUp']) await cmd('Input.dispatchKeyEvent', { type, key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
    await wait(600);
    check(!await askOpen() && await stored() === kept, `Escape then keeps "${choice}" (${await stored()})`);
  }
  await tab('home');
  await click('.home-pet .letmove');
  const freed = await movesOn('home');
  check(freed.more > 5 && freed.ratio > 1.9 && await stored() === 'no,full,on', `after "No", "Let Max move" brings back movement and detail (${freed.more} frames, x${freed.ratio.toFixed(2)})`);

  await fresh();
  for (const type of ['keyDown', 'keyUp']) await cmd('Input.dispatchKeyEvent', { type, key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
  await wait(600);
  check(!await askOpen() && await stored() === ',,on', `Escape closes the question without saving (${await stored()})`);
  for (let i = 0; i < 150 && !(await stage())?.drawn; i++) await wait(200);
  await wait(600);
  const held = await stage(); await wait(900);
  check((await stage()).drawn === held.drawn && await evaluate(`return localStorage.getItem('fur-raiser-paused')`) === null, 'after Escape the pets stay still');
  await reloadAt(base); await wait(800);
  check(await askOpen(), 'after Escape the next visit asks again');
  check(await evaluate(`return document.activeElement?.value`) === 'yes', 'the keyboard starts on "Yes"');
  for (const type of ['keyDown', 'keyUp']) await cmd('Input.dispatchKeyEvent', { type, key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, ...(type === 'keyDown' ? { text: '\r' } : {}) });
  await wait(600);
  check(!await askOpen() && await stored() === 'no,full,on', `Enter answers "Yes" (${await stored()})`);

  for (const [width, theme] of [[320, 'light'], [320, 'dark'], [1280, 'light'], [1280, 'dark']]) {
    await cmd('Emulation.setDeviceMetricsOverride', { width, height: width === 320 ? 568 : 800, deviceScaleFactor: 1, mobile: width === 320 });
    await evaluate(`localStorage.clear(); localStorage.setItem('fur-raiser-theme', '${theme}')`);
    await reloadAt(base); await wait(600);
    const fit = await evaluate(`const d = document.getElementById('motion-ask'), r = d.getBoundingClientRect(), [y, n] = d.querySelectorAll('button'); return r.left >= 0 && r.right <= innerWidth && r.top >= 0 && r.bottom <= innerHeight && d.scrollWidth <= d.clientWidth + 1 && Math.abs(y.offsetWidth - n.offsetWidth) < 2 && y.offsetHeight >= 44`);
    check(fit, `the question fits at ${width}px in the ${theme} theme, with equal buttons`);
    const shot = await cmd('Page.captureScreenshot');
    fs.writeFileSync(path.join(work, `ask-${width}-${theme}.png`), Buffer.from(shot.result.data, 'base64'));
  }
  await cmd('Emulation.setDeviceMetricsOverride', { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });

  for (const [what, source] of [['storage blocked', "Object.defineProperty(window, 'localStorage', { get() { throw new Error('blocked'); } });"], ['no WebGL', 'const g = HTMLCanvasElement.prototype.getContext; HTMLCanvasElement.prototype.getContext = function (k, ...a) { return k === \'webgl2\' ? null : g.call(this, k, ...a); };']]) {
    await evaluate(`localStorage.clear()`);
    const added = await cmd('Page.addScriptToEvaluateOnNewDocument', { source });
    await reloadAt(base); await wait(1200);
    if (what === 'no WebGL') check(!await askOpen() && await evaluate(`return document.documentElement.dataset.motion`) === 'on', 'without WebGL nothing is asked and the page still moves');
    else {
      check(await askOpen(), 'with storage blocked the question is still asked');
      await answer('yes');
      const r = await movesOn('home');
      check(r.more > 5 && await evaluate(`return document.documentElement.dataset.motion`) === 'on', `with storage blocked "Yes" still starts the movement (${r.more} frames)`);
      await answer('no');
    }
    await cmd('Page.removeScriptToEvaluateOnNewDocument', { identifier: added.result.identifier });
    await reloadAt(base);
  }

  await cmd('Page.addScriptToEvaluateOnNewDocument', { source: answeredSource });
  await evaluate(`localStorage.clear(); localStorage.setItem('fur-raiser-paused', 'no')`);
  await reloadAt(base);
  const view = () => evaluate(`return document.querySelector('[data-view][aria-pressed=true]').dataset.view`);
  const back = async (way = 'back') => { await evaluate(`history.${way}()`); await wait(400); return view(); };
  await click('#preset-senior-dog');
  // Real mouse clicks: Chrome skips history entries made without one.
  for (const name of ['donor', 'sponsor', 'cost']) {
    const at = await evaluate(`window.scrollTo(0, 0); const r = document.querySelector('[data-view=${name}]').getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }`);
    for (const type of ['mousePressed', 'mouseReleased']) await cmd('Input.dispatchMouseEvent', { type, ...at, button: 'left', clickCount: 1 });
    await wait(500);
  }
  const trail = [await back(), await back(), await back(), await back('forward')];
  check(trail.join() === 'sponsor,donor,home,donor', `Back and Forward follow the tabs (${trail})`);

  // Back never brings a shared link's pet back over an edited one, or undoes a gift.
  const pointerTap = async (selector) => {
    const at = await evaluate(`const e = document.querySelector('${selector}'); e.scrollIntoView({ block: 'center' }); const r = e.getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }`);
    for (const type of ['mousePressed', 'mouseReleased']) await cmd('Input.dispatchMouseEvent', { type, ...at, button: 'left', clickCount: 1 });
    await wait(500);
  };
  const rename = (name) => evaluate(`const f = document.getElementById('pet-form'); f.elements.Name.value = '${name}'; f.elements.Name.dispatchEvent(new Event('input', { bubbles: true })); document.getElementById('analyze-btn').click()`);
  const petNow = () => evaluate(`return document.querySelector('#pet-form [name=Name]').value`);
  await evaluate(`localStorage.clear(); localStorage.setItem('fur-raiser-paused', 'no')`);
  await reloadAt(base);
  await pointerTap('[data-view=rescuer]');
  await pointerTap('#preset-senior-dog');
  await rename('Linked');
  await evaluate(`navigator.clipboard.writeText = () => Promise.reject(new Error('denied'))`);
  await click('#copy-link-btn');
  await wait(1200);
  check(await evaluate(`return location.hash.startsWith('#pet=')`), 'a refused copy puts the link in the address bar');
  for (const name of ['donor', 'sponsor', 'rescuer']) await pointerTap(`[data-view=${name}]`);
  await rename('Edited');
  await pointerTap('[data-view=cost]');
  const kept = [];
  for (let i = 0; i < 3; i++) { await back(); kept.push(await petNow()); }
  check(kept.every((n) => n === 'Edited'), `Back keeps the edited pet after a copied link (${kept})`);
  await reloadAt(base);
  await pointerTap('[data-view=rescuer]');
  await reloadAt(base);
  await pointerTap('[data-view=sponsor]');
  check(await back() === 'home', 'after a reload, Back returns to the tab that was showing');
  await pointerTap('[data-view=rescuer]');
  await pointerTap('#preset-senior-dog');
  await pointerTap('[data-view=donor]');
  await evaluate(`document.querySelector('.pledge-form').requestSubmit()`);
  await wait(500);
  const given = () => evaluate(`return document.getElementById('proof-summary').textContent`);
  const gift = await given();
  await pointerTap('[data-view=cost]');
  check(await back() === 'donor' && await back('back') === 'rescuer' && await given() === gift && gift !== '', `Back after a gift keeps the gift (${gift.slice(0, 50)})`);

  await reloadAt(base);
  await pointerTap('[data-view=rescuer]');
  await pointerTap('#preset-senior-dog');
  await pointerTap('[data-view=sponsor]');
  await pointerTap('[data-view=rescuer]');
  await evaluate(`const a = document.querySelector('#pet-form [name=Age]'); a.value = '-5'; a.dispatchEvent(new Event('input', { bubbles: true }))`);
  await pointerTap('[data-view=donor]');
  check(await view() === 'rescuer' && await back() === 'sponsor', 'an edit that fails the checks stays on the form, and Back still works');

  await evaluate(`localStorage.clear(); localStorage.setItem('fur-raiser-paused', 'no')`);
  await reloadAt(base);
  await wait(3000);
  await pointerTap('[data-view=donor]');
  await wait(800);
  const stop = await evaluate(`return [scrollY, document.querySelector("[data-view][aria-pressed=true]").dataset.view, [...document.querySelectorAll(".trail button")].map((b) => b.hasAttribute("aria-current")).join("/"), [...document.querySelectorAll(".stop")].map((s) => Math.round(s.getBoundingClientRect().top)).join("/"), innerHeight].join()`);
  check(stop.startsWith("0,donor,true/false/false"), `opening "Help a pet" marks the first step of the journey (${stop})`);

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
