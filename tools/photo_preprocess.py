"""The one place a photo becomes network input for training or evaluation in Python.

The functions come from the notebook's `shared-features` cell, which tests/test_models.py compares with
app/src/inference.js. Do not write another resize: unified_v3 was trained on a private centre crop while
the app fed it whole photos, and no test noticed. See docs/PROJECT_FLOW.md.

Run as a script to prepare many photos in separate processes:
    python tools/photo_preprocess.py paths.json out.npy     (also writes out.lap.npy)
"""
import json
from multiprocessing import Pool
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "petfinder_fundraising_model.ipynb"


def shared_features() -> dict:
    """Run the notebook's imports and shared feature cell, without touching any data."""
    cells = [c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    imports = "\n".join(
        line for line in "".join(cells[0]["source"]).splitlines() if line.startswith(("import ", "from "))
    )
    shared = next(c for c in cells if "shared-features" in c["metadata"].get("tags", []))
    ns = {}
    exec(imports + "\n" + "".join(shared["source"]), ns)
    return ns


_ns = shared_features()
PHOTO_SIZE = _ns["PHOTO_SIZE"]
PHOTO_PREPROCESS_ID = _ns["PHOTO_PREPROCESS_ID"]
load_rgb = _ns["load_rgb"]
photo_input = _ns["photo_input"]
lap_center50 = _ns["lap_center50"]


def prepare(path: str):
    rgb = load_rgb(path)
    return photo_input(rgb), lap_center50(rgb)


if __name__ == "__main__":
    import numpy as np

    paths, target = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), Path(sys.argv[2])
    part = target.with_suffix(".part")  # renamed only when complete, so a stopped run is never reused
    pixels = np.lib.format.open_memmap(part, mode="w+", dtype=np.uint8, shape=(len(paths), PHOTO_SIZE, PHOTO_SIZE, 3))
    laps = np.empty(len(paths), np.float32)
    with Pool(max(1, (os.cpu_count() or 4) * 3 // 8)) as pool:  # leave most of the processor for other work
        for i, (pixels[i], laps[i]) in enumerate(pool.imap(prepare, paths, chunksize=16)):
            if i % 2000 == 0:
                print(f"  {i}/{len(paths)} photos", flush=True)
    pixels.flush()
    del pixels
    np.save(target.with_suffix(".lap.npy"), laps)
    part.replace(target)
