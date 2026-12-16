"""Make synthetic test photos and the scores Python gives them, for browser_check.mjs.

No competition photos are used, so this is safe to publish and run anywhere.
Usage: python tests/browser_reference.py OUTPUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent


def shared_features():
    """The notebook's photo loading and resizing functions."""
    nb = json.loads((ROOT / "notebooks" / "petfinder_fundraising_model.ipynb").read_text(encoding="utf-8"))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    imports = "\n".join(
        line for line in "".join(cells[0]["source"]).splitlines() if line.startswith(("import ", "from "))
    )
    shared = next(c for c in cells if "shared-features" in c["metadata"].get("tags", []))
    ns = {}
    exec(imports + "\n" + "".join(shared["source"]), ns)
    return ns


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


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    ns = shared_features()
    meta = json.loads((ROOT / "app" / "models" / "photo_model.json").read_text(encoding="utf-8"))
    session = ort.InferenceSession(str(ROOT / "app" / "models" / "photo_model.onnx"), providers=["CPUExecutionProvider"])
    sigmoid = lambda v: 1 / (1 + np.exp(-v))
    expected = {}
    for name in make_photos(out):
        pixels = ns["photo_input"](ns["load_rgb"](out / name))[None].astype("float32")
        logits = session.run(None, {"pixels": pixels})[0][0]
        tips = [
            t["advice"] for t in meta["tips"]
            if (sigmoid(logits[t["index"]]) if t["bad"] == 1 else 1 - sigmoid(logits[t["index"]])) >= t["threshold"]
        ]
        expected[name] = {"score": float(np.clip(sigmoid(logits[0]) * 100, 1, 100)), "tips": tips}
    (out / "expected.json").write_text(json.dumps(expected), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
