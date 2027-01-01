"""Make test photos and the scores Python gives them, for browser_check.mjs.

Default inputs are synthetic. --real adds local-only paths, never copies dataset photos.
Usage: python tests/browser_reference.py OUTPUT_DIR [--real]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import onnxruntime as ort
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from photo_preprocess import shared_features  # noqa: E402


def textured(width, height, seed):
    """Gradient, shapes and noise, so that resizing differences would show."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    base = np.stack([x * 255 / width, y * 255 / height, (x + y) % 256], axis=-1)
    img = Image.fromarray(np.clip(base + rng.normal(0, 30, base.shape), 0, 255).astype("uint8"))
    draw = ImageDraw.Draw(img)
    for _ in range(12):
        left, top = int(rng.integers(0, width)), int(rng.integers(0, height))
        color = tuple(int(v) for v in rng.integers(0, 256, 3))
        draw.ellipse([left, top, left + width // 5, top + height // 5], fill=color)
    return img


def make_photos(out):
    names = []
    for i, size in enumerate([(640, 480), (480, 640), (1280, 960), (224, 224), (150, 100), (1001, 667)]):
        textured(*size, seed=i).save(out / f"plain{i}.jpg", quality=90)
        names.append(f"plain{i}.jpg")
    rotated = Image.Exif()
    rotated[274] = 6  # EXIF orientation: turn 90 degrees clockwise to display
    textured(800, 500, seed=20).save(out / "rotated.jpg", quality=90, exif=rotated)
    see_through = textured(500, 500, seed=21).convert("RGBA")
    see_through.putalpha(Image.linear_gradient("L").resize((500, 500)))
    see_through.save(out / "transparent.png")
    (out / "corrupt.jpg").write_bytes(b"not an image")
    return names + ["rotated.jpg", "transparent.png"]


def photo_outputs(feature, heads, risk):
    """The same sums as peOutputs() in app/src/inference.js."""
    f = feature.astype(float)
    unit = f / max(np.linalg.norm(f), 1e-8)
    W, b = heads[:13 * 768].reshape(13, 768), heads[13 * 768:13 * 768 + 13]
    rest = heads[13 * 768 + 13:]
    mean, basis, scale, leftover = rest[:768], rest[768:33 * 768].reshape(32, 768), rest[33 * 768:-1], rest[-1]
    z = W @ unit + b
    score = np.clip(z[0], 0.01, 0.99)
    away = unit - mean
    p = basis @ away
    far = (((p * scale) ** 2).sum() + ((away ** 2).sum() - (p ** 2).sum()) * leftover) / 768
    shift = np.clip(risk["bias"] + float(np.dot(risk["weights"], f)), risk["low"], risk["high"])
    return np.array([np.log(score / (1 - score)), *z[1:], shift, far])


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    ns = shared_features()
    meta = json.loads((ROOT / "app" / "models" / "photo_model.json").read_text(encoding="utf-8"))
    folder = ROOT / "app" / "models" / "encoder"
    head = json.loads((folder / "head.json").read_text(encoding="utf-8"))
    session = ort.InferenceSession(b"".join((folder / p).read_bytes() for p in head["parts"]), providers=["CPUExecutionProvider"])
    heads = np.fromfile(folder / "heads.bin", "<f4").astype(float)
    sigmoid = lambda v: 1 / (1 + np.exp(-v))
    expected = {}
    photos = {name: out / name for name in make_photos(out)}
    # A generated dog picture (not a dataset photo), so the photo range check sees a pet.
    photos["demo-dog.png"] = ROOT / "submission" / "media" / "max-render.png"
    if '--real' in sys.argv:
        data = ROOT / 'data' / 'petfinder-pawpularity-score'
        frame = pd.read_csv(data / 'train.csv')
        sample = pd.concat([frame.loc[frame.Blur == v].sample(n, random_state=42)
                            for v, n in [(1, 10), (0, 20)]])
        photos.update({f'local-{i:02d}': data / 'train' / f'{pid}.jpg' for i, pid in enumerate(sample.Id)})
    for name, path in photos.items():
        rgb = ns["load_rgb"](path)
        pixels = ns["photo_input"](rgb)[None].astype("float32")
        logits = photo_outputs(session.run(None, {"pixels": pixels})[0][0], heads, head)
        tips = [
            t["advice"] for t in meta["tips"]
            if (sigmoid(logits[t["index"]]) if t["bad"] == 1 else 1 - sigmoid(logits[t["index"]])) >= t["threshold"]
        ]
        lap = ns["lap_center50"](rgb)
        if cal := meta.get("blur_calibrator"):
            z = cal["intercept"] + cal["coef_logit"] * float(logits[cal["index"]]) + cal["coef_lap"] * lap
            if sigmoid(z) >= cal["threshold"]:
                tips.append(cal["advice"])
        expected[name] = {"score": float(np.clip(sigmoid(logits[0]) * 100, 1, 100)), "tips": tips,
                          "path": str(path), "lap": lap}
        if rng := meta.get("out_of_range"):
            expected[name]["distance"] = float(logits[rng["index"]])
        if stack := meta.get("risk_head"):
            shift = np.clip(float(logits[stack["index"]]) - stack["centre"], stack["low"], stack["high"])
            expected[name]["riskShift"] = float(shift)
    (out / "expected.json").write_text(json.dumps(expected), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
