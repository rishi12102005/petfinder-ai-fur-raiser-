// Optional, local-only product capture, invoked by tests/browser_check.mjs --media.
// The test guest has a fresh profile. The only upload is the public-domain sample dog photo.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const gallery = path.join(root, 'submission', 'media');
const work = path.join(root, 'data', 'demo-build');

export async function captureDemo({cmd, evaluate, click, wait, reloadAt, base, setValue}) {
  fs.mkdirSync(work, {recursive:true});
  const max = path.join(gallery, 'max-render.png');
  // The first-visit question is answered before filming.
  await cmd('Page.enable');
  const answered = await cmd('Page.addScriptToEvaluateOnNewDocument', { source: "try { localStorage.setItem('fur-raiser-paused', 'no'); } catch {} const open = HTMLDialogElement.prototype.showModal; HTMLDialogElement.prototype.showModal = function () { if (this.id !== 'motion-ask') open.call(this); };" });
  const scale = async (width, height, mobile=false) => cmd('Emulation.setDeviceMetricsOverride',
    {width, height, deviceScaleFactor: 1, mobile});
  const top = async (y = 0) => evaluate('window.scrollTo(0,' + y + '); document.activeElement.blur()');
  // Scroll an element just under the header (and the journey's trail bar), wherever the layout puts it.
  const show = async (selector) => evaluate(`const el = document.querySelector(${JSON.stringify(selector)});
    const trail = el.closest('.journey') ? document.querySelector('.trail').offsetHeight : 0;
    window.scrollTo(0, el.getBoundingClientRect().top + scrollY - document.querySelector('.topbar').offsetHeight - trail - 16);
    document.activeElement.blur()`);
  const shoot = async (name, full = false, keep = full) => {
    await wait(170);
    const shot = await cmd('Page.captureScreenshot', {format:'png', captureBeyondViewport:full});
    if (!shot.result?.data) throw new Error('No capture for ' + name);
    fs.writeFileSync(path.join(keep ? gallery : work, name + '.png'), Buffer.from(shot.result.data, 'base64'));
  };
  // Waits for a 3D scene to be on screen and past its first frames.
  const drawn = async (where) => {
    for (let i = 0; i < 100; i++) {
      if (await evaluate(`return Number(document.querySelector('${where}.has3d:not(.waiting) .stage3d')?.dataset.drawn || 0) > 0`)) return wait(1500);
      await wait(200);
    }
    throw new Error('No 3D scene in ' + where);
  };
  const motion = (value) => cmd('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value }] });
  // A few seconds of the live page after `act`, as timed frames for the video.
  const record = async (name, act = '', seconds = 3.5) => {
    const dir = path.join(work, name + '.frames');
    fs.rmSync(dir, {recursive:true, force:true});
    fs.mkdirSync(dir);
    await motion('no-preference');
    await wait(500);
    if (act) await evaluate(act);
    const frames = [], start = Date.now();
    while (Date.now() - start < seconds * 1000) {
      const at = Date.now();
      const shot = await cmd('Page.captureScreenshot', {format:'jpeg', quality:92});
      const file = `f${String(frames.length).padStart(3, '0')}.jpg`;
      fs.writeFileSync(path.join(dir, file), Buffer.from(shot.result.data, 'base64'));
      frames.push({file, at});
    }
    fs.writeFileSync(path.join(dir, 'list.txt'), frames.map((f, i) =>
      `file '${f.file}'\nduration ${(((frames[i + 1]?.at ?? f.at + 100) - f.at) / 1000).toFixed(3)}`).join('\n'));
    await motion('reduce');
  };
  const press = (selector) => `document.querySelector(${JSON.stringify(selector)}).click()`;
  await scale(1280, 720);
  // Nothing may be mid-animation or mid-scroll when a picture is taken.
  await cmd('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'reduce' }] });
  // The browser checks leave the dark theme stored; the gallery and video use the light one.
  await evaluate("localStorage.setItem('fur-raiser-theme', 'light')");
  await reloadAt(base);
  await top();
  // The start page is pictured with Max in 3D, without the reduced-motion button.
  await cmd('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'no-preference' }] });
  await drawn('.home-pet');
  await shoot('start', false, true);
  await shoot('start');
  await record('start', press('.home-pet [data-act=ball]'));
  await motion('no-preference');
  await click('[data-who=mochi]');
  await drawn('.home-pet');
  await shoot('kittens');
  await record('kittens', press('.home-pet [data-act=paw]'));
  await click('[data-who=max]');
  await wait(300);
  await click('[data-view=rescuer]');
  await click('#preset-senior-dog');
  await top();
  await drawn('#rescuer-stage');
  await shoot('profile');
  await setValue('[name=Age]', '90');
  await shoot('edit');
  await click('#analyze-btn');
  await top();
  await drawn('#rescuer-stage');
  await shoot('estimate');
  await setValue('#cost-vaccinationPerPet', '50');
  await show('.costs-card');
  await shoot('cost-edit');
  const doc = await cmd('DOM.getDocument');
  const input = await cmd('DOM.querySelector', {nodeId:doc.result.root.nodeId, selector:'#photo-input'});
  await cmd('DOM.setFileInputFiles', {nodeId:input.result.nodeId, files:[path.join(root, 'app', 'assets', 'sample-dog.webp')]});
  for (let i=0; i<600; i++) {
    // The first photo check of a visit asks before its download.
    await evaluate("if (!document.getElementById('photo-consent').classList.contains('hidden')) document.getElementById('photo-consent-yes').click()");
    if (await evaluate("return !!document.querySelector('#photo-preview').naturalWidth")) break;
    await wait(200);
  }
  if (!await evaluate("return !!document.querySelector('#photo-preview').naturalWidth")) throw new Error('Portrait did not load');
  await show('.why-card');
  await shoot('photo');
  // A window shot, not a full page one: the result panel only stays beside the form while scrolling.
  await scale(1280, 900);
  await top(172);
  await shoot('rescuer', false, true);
  await scale(1280, 720);
  await click('#open-donor');
  await show('#passport-title');
  await shoot('campaign');
  await show('#milestones-list');
  await shoot('pledge');
  await evaluate("document.querySelector('.pledge-form').requestSubmit()");
  await show('#pledge-receipt');
  await evaluate('window.scrollBy(0, -420)');
  await shoot('receipt');
  const receipt = await evaluate("return document.querySelector('#pledge-receipt').textContent");
  if (!receipt.includes('29.70')) throw new Error('Unexpected demo receipt');
  await setValue('.pledge-form input', '2500');
  await evaluate("document.querySelector('.pledge-form').requestSubmit()");
  await show('#pledge-error');
  await evaluate('window.scrollBy(0, -420)');
  await shoot('guard');
  await setValue('.pledge-form input', '20');
  await show('.share');
  // Headless Chrome has no clipboard permission; this shows the message a visitor gets.
  await evaluate("Object.defineProperty(navigator, 'clipboard', { value: { writeText: async () => {} }, configurable: true })");
  await click('#copy-link-btn');
  await wait(600);
  await shoot('share');
  await evaluate("document.querySelector('.pledge-form input').focus()");
  await show('#stop-proof');
  await shoot('ledger');
  // A new clean session lets us capture all four views with the same successful pledge.
  await cmd('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'no-preference' }] });
  await reloadAt(base);
  await click('#preset-senior-dog');
  await setValue('[name=Age]', '90');
  await setValue('#cost-vaccinationPerPet', '50');
  await click('#analyze-btn');
  await click('#open-donor');
  await drawn('.meet-photo');
  await show('#stop-meet');
  await drawn('.meet-photo');
  await shoot('meet');
  await record('meet', press('.meet-photo [data-act=paw]'));
  await motion('no-preference');
  await evaluate("document.querySelector('.pledge-form').requestSubmit()");
  await top();
  await shoot('donor', true);
  await scale(390,844,true);
  await top();
  await drawn('.meet-photo');
  // Make the window as tall as the page, so the fixed bottom tabs sit at the bottom of the picture.
  await scale(390, await evaluate('return document.documentElement.scrollHeight'), true);
  await shoot('mobile', true);
  await cmd('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'reduce' }] });
  await scale(1280,720);
  await click('[data-view=sponsor]');
  await top();
  await drawn('#sponsor-stage');
  await shoot('sponsor', true);
  await show('#view-sponsor .card');
  await shoot('risk');
  await record('risk', "document.getElementById('pool-policy').dispatchEvent(new Event('change'))", 2.5);
  await setValue('#pool-policy','efficiency','change');
  await show('#view-sponsor .card');
  await shoot('efficiency');
  await record('efficiency', "document.getElementById('pool-policy').dispatchEvent(new Event('change'))", 2.5);
  await evaluate("document.querySelector('#view-sponsor details.how').open = true");
  await show('#view-sponsor details.how');
  await evaluate('window.scrollBy(0, -130)');
  await shoot('compare');
  await evaluate("document.querySelector('#view-sponsor details.how').open = false");
  await click('[data-view=cost]');
  await top();
  await shoot('costs', true);
  await show('#view-cost .card');
  await shoot('cost');
  await setValue('#calc-conv-pct','0');
  await show('#view-cost .card');
  await shoot('zero');
  const values = await evaluate(`return Object.fromEntries(['metric-risk','metric-goal','metric-paw','pledge-receipt','pool-summary','photo-tips-list'].map(id => [id,document.getElementById(id).textContent]))`);
  console.log('Demo outputs', JSON.stringify(values));
  fs.writeFileSync(path.join(work, 'demo.json'), JSON.stringify(values));
  await scale(1280, 900);
  await motion('no-preference');
  await reloadAt(base);
  await click('[data-view=home]');
  await drawn('.home-pet');
  await evaluate("const c = document.querySelector('.home-pet .stage3d'); c.style.width = '760px'; c.style.height = '760px'");
  await wait(1200);
  const portrait = await evaluate("return document.querySelector('.home-pet .stage3d').toDataURL('image/png')");
  await motion('reduce');
  await scale(1600,900);
  await evaluate(`
    const logo = document.querySelector('.sprite').outerHTML + document.querySelector('.brand svg').outerHTML;
    document.body.innerHTML = '<section class="cover"><div class="story"><div class="mark">' + logo +
      ' AI Fur-Raiser</div><h1>Fund care<br>while they<br><em>wait.</em></h1><p>One pet. One shared pool.<br>See where each ringgit goes.</p>' +
      '<div class="tag">PETFINDER.MY &nbsp; / &nbsp; AI FUR GOOD</div></div><img src="${portrait}" alt=""></section>';
    // The page's content security policy blocks inline <style> elements, so use a constructed sheet.
    const style = new CSSStyleSheet();
    style.replaceSync('.cover{display:grid;grid-template-columns:49% 51%;background:#dce8d2;color:#12332b;height:900px;overflow:hidden}' +
      '.cover img{width:720px;height:720px;object-fit:cover;place-self:center;background:radial-gradient(circle at 50% 45%,#ffe0c6,#f0a684 78%);border-radius:48% 48% 40px 40px}.story{padding:76px 0 72px 95px;display:flex;flex-direction:column;align-items:flex-start}' +
      '.mark{display:flex;align-items:center;gap:18px;font-size:38px;font-weight:650;letter-spacing:-1px}.mark svg{fill:#12332b}' +
      '.story h1{font-size:116px;line-height:1.01;margin:auto 0 0;letter-spacing:-6px;font-weight:700}.story em{font:italic 134px/0.98 Georgia;color:#8a5600}' +
      '.story p{font-size:34px;line-height:1.35;margin:38px 0 auto;color:#12332b}.tag{letter-spacing:3px;font-size:21px;font-weight:600;color:#1d5a45}');
    document.adoptedStyleSheets = [...document.adoptedStyleSheets, style];
    await document.querySelector('.cover img').decode();
    window.scrollTo(0,0);
  `);
  await shoot('cover',true);
  // Later checks must see the first-visit question again.
  await cmd('Page.removeScriptToEvaluateOnNewDocument', { identifier: answered.result.identifier });
}
