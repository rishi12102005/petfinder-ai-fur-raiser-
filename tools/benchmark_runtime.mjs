// Local Node benchmark for the shipped risk model. Browser timing is checked separately.
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { gzipSync } from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { predictAdoptionRisk } from '../app/src/inference.js';
import { DEMO_PETS } from '../app/src/demoPets.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const app = path.join(root, 'app');
const model = JSON.parse(fs.readFileSync(path.join(app, 'models/adoption_risk_model.json'), 'utf8'));
const list = (dir) => fs.readdirSync(dir, { withFileTypes: true }).flatMap((d) => {
  const full = path.join(dir, d.name);
  return d.isDirectory() ? list(full) : [full];
});
const files = list(app).filter((f) => !/^(LICENSE|NOTICE)/.test(path.basename(f)));
const photoExtra = (f) => f.includes(`${path.sep}vendor${path.sep}`) || f.endsWith('.onnx');
const closer = (f) => path.dirname(f) === path.join(app, 'models', 'encoder');
const sizes = (subset) => ({ raw: subset.reduce((s, f) => s + fs.statSync(f).size, 0),
  gzip: subset.reduce((s, f) => s + gzipSync(fs.readFileSync(f), { level: 9 }).length, 0) });
for (let i = 0; i < 100; i++) predictAdoptionRisk(model, DEMO_PETS[i % DEMO_PETS.length]);
const times = [];
for (let i = 0; i < 1000; i++) {
  const start = performance.now();
  predictAdoptionRisk(model, DEMO_PETS[i % DEMO_PETS.length]);
  times.push(performance.now() - start);
}
times.sort((a, b) => a - b);
console.log(JSON.stringify({
  environment: `Node ${process.version} on ${process.platform}/${process.arch}`,
  riskMs: { median: times[499], p95: times[949], max: times[999] },
  firstLoadBytes: sizes(files.filter((f) => !photoExtra(f) && !closer(f))),
  closerExtraBytes: sizes(files.filter(closer)),
  photoExtraBytes: sizes(files.filter(photoExtra))
}, null, 2));
