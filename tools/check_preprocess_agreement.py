"""Do the trainer's and the app's photo inputs give the same tips from the shipped network?

Uses 400 adoption TEST first photos, which no network here was trained on. The app side runs photoInput() and
interpretPhoto() from app/src/inference.js in Node. Prints aggregate numbers only.
unified_v3 disagreed on 28.0% of these photos. Usage: python tools/check_preprocess_agreement.py [folder with photo_model.*]
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnxruntime as ort

from photo_preprocess import ROOT, lap_center50, load_rgb, photo_input

SCRIPT = """
import fs from 'node:fs';
import { photoInput } from './app/src/inference.js';
import { lapCenter50 } from './app/src/photo.js';
const [file, list] = process.argv.slice(1);
const out = fs.openSync(file, 'w');
const laps = JSON.parse(list).map(({ raw, w, h }) => {
  const rgba = fs.readFileSync(raw);
  fs.writeSync(out, Buffer.from(Uint8Array.from(photoInput(rgba, w, h))));
  return lapCenter50(rgba, w, h);
});
console.log(JSON.stringify(laps));
"""


def app_side(job):
    folder, part, rows = job
    listing = []
    for i, path in rows:
        rgb = load_rgb(path)
        raw = folder / f"{i}.rgba"
        raw.write_bytes(np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)]).tobytes())
        listing.append(dict(raw=str(raw), w=rgb.shape[1], h=rgb.shape[0]))
    target = folder / f"part{part}.bin"
    done = subprocess.run(["node", "--input-type=module", "-e", SCRIPT, str(target), json.dumps(listing)], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr[-1500:]
    for item in listing:
        Path(item["raw"]).unlink()
    return np.fromfile(target, np.uint8).reshape(-1, 224, 224, 3), json.loads(done.stdout)


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "app/models"
    meta = json.loads((folder / "photo_model.json").read_text(encoding="utf-8"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    net = ort.InferenceSession(str(folder / "photo_model.onnx"), options, providers=["CPUExecutionProvider"])
    photos = sorted((ROOT / "data/petfinder-adoption-prediction/test_images").glob("*-1.jpg"))
    photos = [photos[i] for i in np.random.default_rng(0).choice(len(photos), 400, replace=False)]
    sig = lambda z: 1 / (1 + np.exp(-z))

    def answers(pixels, lap):
        z = net.run(None, {"pixels": pixels[None].astype(np.float32)})[0][0]
        on = {t["label"] for t in meta["tips"] if (sig(z[t["index"]]) if t["bad"] else 1 - sig(z[t["index"]])) >= t["threshold"]}
        if c := meta.get("blur_calibrator"):
            if sig(c["intercept"] + c["coef_logit"] * z[c["index"]] + c["coef_lap"] * lap) >= c["threshold"]:
                on.add("Blur")
        return on, 100 * sig(z[0])

    rows = list(enumerate(photos))
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
        app = list(pool.map(app_side, [(Path(tmp), k, rows[k * 100:(k + 1) * 100]) for k in range(4)]))
        app_pixels, app_laps = np.concatenate([a for a, _ in app]), [v for _, laps in app for v in laps]
        trainer = list(pool.map(lambda p: (photo_input(r := load_rgb(p)), lap_center50(r)), photos))
    changed, gaps = 0, []
    for a, lap, (t, tlap) in zip(app_pixels, app_laps, trainer):
        (tips_a, score_a), (tips_t, score_t) = answers(a, lap), answers(t, tlap)
        changed += tips_a != tips_t
        gaps.append(abs(score_a - score_t))
    print(json.dumps(dict(photos=len(photos), photos_with_different_tips=changed, largest_score_gap=round(float(max(gaps)), 4),
                          largest_pixel_gap=int(max(np.abs(a.astype(int) - t).max() for a, (t, _) in zip(app_pixels, trainer))))))
    assert changed == 0


if __name__ == "__main__":
    main()
