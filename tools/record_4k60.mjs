// Record the demo scenes at 3414x1920, 60 fps, one rendered frame at a time.
// The page runs on a clock this script advances by exactly 1/60 s per frame, so the
// speed of the computer cannot make the motion stutter. Nothing is interpolated.
// Usage: node tools/record_4k60.mjs [scene ...]   (PROTO=seconds records only that much)
import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const APP = path.join(ROOT, 'app');
const OUT = path.join(ROOT, 'data', 'demo-build', 'live_4k');
const AUDIO = path.join(ROOT, 'data', 'demo-build', 'prompt_exact_work', 'audio');
const FPS = 60;
const PROTO = Number(process.env.PROTO || 0);
const ONLY = process.argv.slice(2);
fs.mkdirSync(OUT, { recursive: true });

const TYPES = {
  '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.wasm': 'application/wasm', '.webp': 'image/webp', '.png': 'image/png',
  '.woff2': 'font/woff2', '.txt': 'text/plain', '.bin': 'application/octet-stream', '.svg': 'image/svg+xml',
};
const server = http.createServer((req, res) => {
  const u = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  const f = path.join(APP, u === '/' ? 'index.html' : u);
  if (!f.startsWith(APP) || !fs.existsSync(f) || !fs.statSync(f).isFile()) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { 'content-type': TYPES[path.extname(f)] ?? 'application/octet-stream' });
  fs.createReadStream(f).pipe(res);
}).listen(0, '127.0.0.1');
await new Promise((r) => server.on('listening', r));
const base = `http://127.0.0.1:${server.address().port}/`;

const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'rumah-rec-'));
const chrome = spawn('C:/Program Files/Google/Chrome/Application/chrome.exe', [
  '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
  '--no-first-run', '--no-default-browser-check', '--disable-extensions',
  '--ignore-gpu-blocklist', '--force_high_performance_gpu', '--enable-gpu', '--use-angle=d3d11', '--hide-scrollbars',
  '--window-size=1920,1080', 'about:blank',
], { stdio: 'ignore' });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function wsUrl() {
  for (let i = 0; i < 100; i++) {
    const pf = path.join(profile, 'DevToolsActivePort');
    if (fs.existsSync(pf)) {
      const port = fs.readFileSync(pf, 'utf8').split('\n')[0].trim();
      const page = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find((t) => t.type === 'page');
      if (page) return page.webSocketDebuggerUrl;
    }
    await sleep(150);
  }
  throw new Error('no browser');
}
const ws = new WebSocket(await wsUrl());
await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
let id = 0;
const pending = new Map();
ws.onmessage = (e) => {
  const m = JSON.parse(e.data);
  const p = pending.get(m.id);
  if (!p) return;
  pending.delete(m.id);
  if (m.error) p.reject(new Error(m.error.message)); else p.resolve(m.result);
};
const cmd = (method, params = {}) => new Promise((resolve, reject) => {
  pending.set(++id, { resolve, reject });
  ws.send(JSON.stringify({ id, method, params }));
});
const ev = async (code) => {
  const r = await cmd('Runtime.evaluate', { expression: `(async()=>{${code}})()`, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || 'page error');
  return r.result.value;
};

// Runs in the page before any of its own code.
const CLOCK = `
  try {
    localStorage.setItem('fur-raiser-theme', 'dark');
    localStorage.setItem('fur-raiser-paused', 'no');
  } catch {}
  const show = HTMLDialogElement.prototype.showModal;
  HTMLDialogElement.prototype.showModal = function () { if (this.id !== 'motion-ask') return show.call(this); };
  Object.defineProperty(navigator, 'clipboard', { value: { writeText: async () => {} }, configurable: true });
  (() => {
    const nNow = performance.now.bind(performance), nDate = Date.now;
    const nRaf = requestAnimationFrame.bind(window), nCaf = cancelAnimationFrame.bind(window);
    const nSet = setTimeout.bind(window), nClear = clearTimeout.bind(window), nInt = setInterval.bind(window), nClearInt = clearInterval.bind(window);
    const epoch = nDate() - nNow();
    let manual = false, vnow = 0, offset = 0, next = 1e9;
    const rafs = new Map(), timers = new Map(), tweens = [];
    const now = () => manual ? vnow : nNow() + offset;
    performance.now = now;
    Date.now = () => Math.round(epoch + now());
    window.requestAnimationFrame = (f) => { if (!manual) return nRaf((t) => f(t + offset)); rafs.set(++next, f); return next; };
    window.cancelAnimationFrame = (h) => { if (!rafs.delete(h)) nCaf(h); };
    window.setTimeout = (f, ms = 0, ...a) => { if (!manual) return nSet(f, ms, ...a); timers.set(++next, { f, at: vnow + Math.max(0, ms), a }); return next; };
    window.clearTimeout = (h) => { if (!timers.delete(h)) nClear(h); };
    window.setInterval = (f, ms = 0, ...a) => { if (!manual) return nInt(f, ms, ...a); timers.set(++next, { f, at: vnow + ms, every: Math.max(4, ms), a }); return next; };
    window.clearInterval = (h) => { if (!timers.delete(h)) nClearInt(h); };
    const born = new WeakMap();
    const ease = (k) => k < 0.5 ? 4 * k * k * k : 1 - (-2 * k + 2) ** 3 / 2;
    const rawScrollTo = window.scrollTo.bind(window);
    const tween = (to, ms, linear) => {
      tweens.length = 0;
      const max = document.documentElement.scrollHeight - innerHeight;
      tweens.push({ from: scrollY, to: Math.max(0, Math.min(max, to)), t0: now(), ms, linear });
    };
    window.__tween = tween;
    const rawInto = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = function (o) {
      const from = scrollY;
      rawInto.call(this, typeof o === 'object' ? { ...o, behavior: 'instant' } : o);
      if (!manual || typeof o !== 'object' || o.behavior !== 'smooth') return;
      const to = scrollY;
      rawScrollTo({ top: from, behavior: 'instant' });
      tween(to, 900);
    };
    window.scrollTo = function (x, y) {
      tweens.length = 0;
      if (manual && typeof x === 'object' && x.behavior === 'smooth') return tween(x.top ?? scrollY, 900);
      return rawScrollTo(x, y);
    };
    window.__manual = (on) => { if (on === manual) return; if (on) vnow = now(); else offset = vnow - nNow(); manual = on; };
    window.__step = (ms) => {
      vnow += ms;
      for (const [h, t] of [...timers].sort((a, b) => a[1].at - b[1].at)) {
        if (t.at > vnow || !timers.has(h)) continue;
        if (t.every) t.at += t.every; else timers.delete(h);
        typeof t.f === 'function' && t.f(...t.a);
      }
      const due = [...rafs.values()];
      rafs.clear();
      for (const f of due) f(vnow);
      for (const w of [...tweens]) {
        const k = Math.min(1, (vnow - w.t0) / w.ms);
        rawScrollTo({ top: w.from + (w.to - w.from) * (w.linear ? k : ease(k)), behavior: 'instant' });
        if (k === 1) tweens.splice(tweens.indexOf(w), 1);
      }
      for (const a of document.getAnimations()) {
        if (!born.has(a)) born.set(a, vnow - (Number(a.currentTime) || 0));
        const t = vnow - born.get(a);
        const end = a.effect?.getComputedTiming().endTime;
        if (Number.isFinite(end) && t >= end) a.finish();
        else { a.pause(); a.currentTime = t; }
      }
    };
    addEventListener('DOMContentLoaded', () => {
      const s = document.createElement('style');
      s.textContent = 'html, * { scroll-behavior: auto !important; }';
      document.head.append(s);
    });
  })();
`;

const q = (s) => JSON.stringify(s);
const click = (sel) => ev(`document.querySelector(${q(sel)})?.click();`);
const clickText = (sel, text) => ev(`[...document.querySelectorAll(${q(sel)})].find((x) => x.textContent.includes(${q(text)}))?.click();`);
const topOf = (sel, off) => `(document.querySelector(${q(sel)}).getBoundingClientRect().top + scrollY + ${off})`;
const jump = (sel, off) => ev(`window.scrollTo({ top: ${topOf(sel, off)}, behavior: 'instant' });`);
const glide = (sel, off, ms = 1100) => ev(`window.__tween(${topOf(sel, off)}, ${ms});`);
const drift = (dy, ms) => ev(`window.__tween(scrollY + ${dy}, ${ms}, true);`);
const set = (sel, v) => ev(`const e = document.querySelector(${q(sel)}); e.value = ${q(v)}; e.dispatchEvent(new Event('input', { bubbles: true })); e.dispatchEvent(new Event('change', { bubbles: true }));`);
// Ease a range or number box from its value to a new one, on the page clock.
const slide = (sel, to, ms) => ev(`
  const e = document.querySelector(${q(sel)}), from = +e.value, t0 = performance.now();
  const run = () => {
    const k = Math.min(1, (performance.now() - t0) / ${ms});
    const v = from + (${to} - from) * k * (2 - k), st = +e.step || 1;
    e.value = String(Math.round(v / st) * st);
    e.dispatchEvent(new Event('input', { bubbles: true }));
    if (k < 1) requestAnimationFrame(run);
  };
  requestAnimationFrame(run);`);
const step = () => ev(`window.__step(${1000 / FPS});`);
// Let background work finish without filming the wait.
async function until(cond, what) {
  for (let i = 0; i < 2400; i++) {
    if (await ev(`return !!(${cond});`)) return;
    await step();
    await sleep(25);
  }
  throw new Error(`timed out: ${what}`);
}
const pet3d = (sel) => until(`document.querySelector(${q(`${sel} canvas`)})?.width > 1`, sel);

const speech = (i) => Number(execFileSync('ffprobe', ['-v', 'error', '-show_entries', 'format=duration', '-of', 'default=nw=1:nk=1', path.join(AUDIO, `v_${String(i).padStart(2, '0')}.mp3`)]).toString());

let size = { w: 1920, h: 1080, dpr: 16 / 9, outW: 3414, outH: 1920, mobile: false };
const viewport = (s) => { size = s; return cmd('Emulation.setDeviceMetricsOverride', { width: s.w, height: s.h, deviceScaleFactor: s.dpr, mobile: s.mobile }); };

// Film one scene. cues: [seconds, action]. zoom: [from, to, focusX, focusY] as shares of the view.
async function film(name, index, cues, zoom = [1, 1.035, 0.5, 0]) {
  const dur = Math.round((speech(index) + 0.55) * 100) / 100;
  if (ONLY.length && !ONLY.includes(name)) {
    // Still run the actions, so that later scenes start from the right state.
    await ev('window.__manual(true);');
    for (const [, act] of cues) { await act(); for (let i = 0; i < 20; i++) await step(); }
    return;
  }
  const frames = Math.ceil((PROTO || dur + 3) * FPS);
  const file = path.join(OUT, `${name}.mp4`);
  const ff = spawn('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', '-f', 'image2pipe', '-framerate', String(FPS),
    '-c:v', 'mjpeg', '-i', '-', '-vf', `scale=${size.outW}:${size.outH}:flags=lanczos,format=yuv420p`,
    '-c:v', 'h264_nvenc', '-preset', 'p5', '-rc', 'vbr', '-cq', '19', '-b:v', '0', '-r', String(FPS), file], { stdio: ['pipe', 'inherit', 'inherit'] });
  const closed = new Promise((r) => ff.on('close', r));
  await ev('window.__manual(true);');
  let next = 0;
  const t0 = Date.now();
  for (let i = 0; i < frames; i++) {
    const t = i / FPS;
    while (next < cues.length && cues[next][0] <= t) await cues[next++][1]();
    await step();
    const k = Math.min(1, i / Math.max(1, Math.ceil(dur * FPS) - 1));
    const z = zoom[0] + (zoom[1] - zoom[0]) * k * k * (3 - 2 * k);
    const [sx, sy] = await ev('return [scrollX, scrollY];');
    const w = size.w / z, h = size.h / z;
    const shot = await cmd('Page.captureScreenshot', {
      format: 'jpeg', quality: 95, optimizeForSpeed: true,
      clip: { x: sx + (size.w - w) * zoom[2], y: sy + (size.h - h) * zoom[3], width: w, height: h, scale: z },
    });
    if (!ff.stdin.write(Buffer.from(shot.data, 'base64'))) await new Promise((r) => ff.stdin.once('drain', r));
  }
  ff.stdin.end();
  await closed;
  console.log(`${name}: ${frames} frames (${(frames / FPS).toFixed(2)} s) in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  if (PROTO) process.exitCode = 0;
}

try {
  await cmd('Page.enable');
  await cmd('Page.addScriptToEvaluateOnNewDocument', { source: CLOCK });
  await viewport(size);
  await cmd('Page.navigate', { url: base });
  await sleep(2500);
  await pet3d('.home-pet');
  console.log('canvas', await ev(`const c = document.querySelector('.home-pet canvas'); return [c.width, c.height, c.clientWidth, devicePixelRatio];`));

  // Fetch the photo check before filming, so the scene does not sit on a download bar.
  await click('[data-view=rescuer]');
  await sleep(400);
  await click('[data-sample=clear]');
  for (let i = 0; i < 900; i++) {
    await ev(`const c = document.getElementById('photo-consent'); if (c && !c.classList.contains('hidden')) document.getElementById('photo-consent-yes').click();`);
    if (await ev(`const t = document.getElementById('metric-paw')?.textContent.trim(); return !!t && t !== '—' && !/Scoring/.test(t);`)) break;
    await sleep(300);
  }
  await cmd('Page.navigate', { url: base });
  await sleep(2000);
  await pet3d('.home-pet');

  await film('c1', 0, [
    [0.4, () => click('.home-pet [data-act=pet]')],
    [3.2, () => click('.home-pet [data-act=paw]')],
    [5.6, () => click('.home-pet [data-act=ball]')],
  ], [1, 1.05, 0.45, 0]);

  await click('#door-help');
  await jump('#view-donor', -140).catch(() => ev('window.scrollTo(0, 0);'));
  await ev(`window.scrollTo({ top: 0, behavior: 'instant' });`);
  await pet3d('.meet-photo');
  await film('c2', 1, [
    [0.8, () => click('.meet-photo [data-act=pet]')],
    [3.2, () => ev(`document.querySelector('#stop-meet details.how').open = true;`)],
    [3.3, () => glide('#stop-meet details.how', -260, 1600)],
    [5.2, () => drift(90, 5500)],
  ]);

  await jump('#milestones-list', -230);
  await film('c3', 2, [
    [0.3, () => drift(110, 2600)],
    [3.3, () => clickText('#milestones-list button', 'Give (practice)')],
    [6.4, () => glide('#pledge-receipt', -320, 1500)],
    [8.2, () => drift(120, 3500)],
  ]);

  await click('#stop-care .btn-next[data-stop=stop-proof]');
  await jump('#proof-title', -200);
  await film('c4', 3, [
    [0.3, () => drift(70, 1600)],
    [2.2, () => click('#review-approve')],
    [3.9, () => clickText('#stop-proof button', 'Add a sample receipt')],
    [5.0, () => drift(110, 2600)],
  ], [1, 1.06, 0.3, 0]);

  await jump('.share', -330);
  await film('c5', 4, [
    [0.2, () => glide('.share', -170, 1400)],
    [1.7, () => click('#copy-link-btn')],
    [2.4, () => drift(100, 2400)],
  ], [1, 1.07, 0.3, 0]);

  await clickText('button', 'Start again');
  await click('[data-view=rescuer]');
  await sleep(300);
  await click('#preset-blank');
  await ev(`window.scrollTo({ top: 0, behavior: 'instant' });`);
  await film('c6', 5, [
    [0.3, () => glide('#preset-blank', -130, 900)],
    [0.5, () => set('[name=Name]', 'K')], [0.65, () => set('[name=Name]', 'Ko')], [0.8, () => set('[name=Name]', 'Kop')], [0.95, () => set('[name=Name]', 'Kopi')],
    [1.2, () => set('[name=Type]', '1')], [1.4, () => set('[name=Age]', '36')], [1.6, () => set('[name=Health]', '2')],
    [1.7, () => set('[name=Description]', 'Friendly rescued dog waiting for a kind home and daily meals.')],
    [1.9, () => glide('[data-sample=clear]', -420, 900)],
    [2.9, () => click('[data-sample=clear]')],
    [3.3, async () => {
      await ev(`const c = document.getElementById('photo-consent'); if (c && !c.classList.contains('hidden')) document.getElementById('photo-consent-yes').click();`);
      await until(`(() => { const t = document.getElementById('metric-paw').textContent.trim(); return t && t !== '—' && !/Scoring/.test(t); })()`, 'photo rating');
    }],
    [3.9, () => click('#analyze-btn')],
    [4.3, () => ev(`window.__tween(0 + ${topOf('#analyze-btn', -560)}, 900);`)],
    [6.4, () => glide('.why-card', -230, 1400)],
    [8.0, () => drift(90, 4000)],
  ]);

  await click('[data-view=sponsor]');
  await ev(`window.scrollTo({ top: 0, behavior: 'instant' });`);
  await pet3d('#sponsor-stage').catch(() => {});
  await jump('#view-sponsor .card', -110);
  await film('c7', 7, [
    [2.6, () => set('#pool-policy', 'efficiency')],
    [4.0, () => drift(140, 3800)],
    [8.4, () => set('#pool-policy', 'risk')],
    [9.2, () => drift(-60, 3000)],
    [13.0, () => ev(`const d = [...document.querySelectorAll('#view-sponsor details.how')].find((d) => d.textContent.includes('How we tested these choices')); d.open = true; window.__tween(d.getBoundingClientRect().top + scrollY - 300, 1800);`)],
    [15.2, () => drift(80, 4500)],
  ], [1, 1.04, 0.5, 0]);

  await click('[data-view=cost]');
  await ev(`window.scrollTo({ top: 0, behavior: 'instant' });`);
  await jump('#view-cost .card', -110);
  await film('c8a', 8, [
    [0.8, () => slide('#calc-visitors', 5000, 2000)],
    [3.6, () => slide('#calc-visitors', 1000, 1600)],
    [5.6, () => glide('#flow-browser', -260, 1800)],
    [7.8, () => drift(70, 3000)],
  ]);
  await film('c8b', 9, [
    [0.1, () => glide('#view-cost .card', -110, 1300)],
    [2.2, () => slide('#calc-conv-pct', 2, 900)],
    [5.4, () => glide('#flow-browser', -260, 1500)],
    [8.2, () => slide('#calc-conv-pct', 0.5, 900)],
    [9.2, () => glide('#view-cost .card', -110, 1400)],
    [10.8, () => drift(90, 3000)],
  ]);

  await viewport({ w: 390, h: 750, dpr: 2.56, outW: 998, outH: 1920, mobile: true });
  await ev('window.__manual(false);');
  await cmd('Page.navigate', { url: base });
  await sleep(2000);
  await pet3d('.home-pet');
  await film('c9a', 10, [
    [0.6, () => click('.home-pet [data-act=pet]')],
    [3.2, () => click('.home-pet [data-act=paw]')],
    [5.4, () => drift(330, 3000)],
    [8.6, () => drift(260, 3200)],
  ], [1, 1, 0.5, 0.5]);
  await film('c9b', 11, [
    [0.2, () => drift(420, 3200)],
    [3.6, () => ev(`window.__tween(0, 1500);`)],
    [4.9, () => click('.home-pet [data-act=ball]')],
  ], [1, 1, 0.5, 0.5]);
} finally {
  ws.close();
  chrome.kill();
  server.close();
  await sleep(500);
  try { fs.rmSync(profile, { recursive: true, force: true }); } catch {}
}
