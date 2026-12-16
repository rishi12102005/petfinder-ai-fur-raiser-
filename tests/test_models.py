import json
import subprocess
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "petfinder_fundraising_model.ipynb"
PARITY_FILE = ROOT / "data" / "parity_reference.json"


def notebook_source(tag=None):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    if tag:
        cells = [c for c in cells if tag in c["metadata"].get("tags", [])]
    return ["".join(c["source"]) for c in cells]


@pytest.fixture(scope="module")
def nb():
    """The notebook's imports and shared feature functions, without touching any data."""
    imports = "\n".join(
        line for line in notebook_source()[0].splitlines() if line.startswith(("import ", "from "))
    )
    ns = {}
    exec(imports + "\n" + notebook_source("shared-features")[0], ns)
    export = next(s for s in notebook_source() if "def lgb_to_json" in s)
    exec(export.split("# Full fit for Adoption")[0], ns)
    return ns


def run_js(body, payload, tmp_path):
    """Run `body` in Node with inference.js as `m` and `payload` as `d`."""
    data = tmp_path / "payload.json"
    data.write_text(json.dumps(payload), encoding="utf-8")
    script = f"""
    import fs from 'node:fs';
    import * as m from './app/src/inference.js';
    const d = JSON.parse(fs.readFileSync({json.dumps(str(data))}, 'utf8'));
    {body}
    """
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_notebook_code_compiles():
    for i, source in enumerate(notebook_source()):
        compile(source, f"cell {i}", "exec")


def test_tree_parity_with_categories_and_missing_values(nb, tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(600, 4))
    X[:, 3] = rng.integers(0, 40, 600)
    y = ((X[:, 0] > 0) ^ np.isin(X[:, 3], [3, 7, 11, 30])).astype(int)
    X[::9, 1] = np.nan
    clf = lgb.LGBMClassifier(n_estimators=25, num_leaves=7, min_child_samples=5, random_state=42, verbose=-1)
    clf.fit(X, y, categorical_feature=[3])
    model = nb["lgb_to_json"](clf.booster_, list("abcd"), "binary")
    assert '"=="' in json.dumps(model), "the test must exercise categorical splits"

    rows = np.vstack([X[:200], [[0.1, 0.2, 0.3, 999]]])  # 999: category unseen in training
    js_rows = [[None if np.isnan(v) else v for v in r] for r in rows.tolist()]
    js = run_js("console.log(JSON.stringify(d.rows.map(r => m.predictLightGBM(d.model, r))));",
                {"model": model, "rows": js_rows}, tmp_path)
    np.testing.assert_allclose(js, clf.predict_proba(rows)[:, 1], atol=1e-9)


def test_adoption_feature_parity_on_awkward_text(nb, tmp_path):
    descriptions = [
        "Friendly dog, needs vaccine. Friendly!",
        "Kucing comel 猫猫 sangat manja café dog",
        "Puppy \U0001f436\U0001f436 loves\r\nfood\tand  walks daily",
        "dog " * 700,  # longer than the 2,000 characters shown on the page
        "<b>dog</b> free_to_good home 2 months",
        "   ",
        None,
    ]
    names = ["Max", "", "  ", None, "猫", "A&B", "No Name"]
    df = pd.DataFrame({c: np.arange(len(names)) % 3 for c in nb["TABULAR_COLS"]})
    df["Name"], df["Description"] = names, descriptions
    X, tfidf = nb["build_adoption_features"](df, fit=True)
    model = {"tfidf_vocab": {k: int(v) for k, v in tfidf.vocabulary_.items()}, "tfidf_idf": tfidf.idf_.tolist()}
    profiles = json.loads(df.to_json(orient="records"))
    js = run_js("console.log(JSON.stringify(d.profiles.map(p => m.buildAdoptionFeatureVector(p, d.model))));",
                {"model": model, "profiles": profiles}, tmp_path)
    np.testing.assert_allclose(js, X.to_numpy(), atol=1e-12)


def test_rare_breeds_are_pooled_the_same_way(nb, tmp_path):
    df = pd.DataFrame({c: [1, 1, 1] for c in nb["TABULAR_COLS"]})
    df["Breed1"], df["Breed2"] = [307, 5, 266], [0, 266, 42]
    df["Name"], df["Description"] = "x", "dog"
    X, _ = nb["build_adoption_features"](df, breeds=[266, 307], text=False)
    assert X["Breed1"].tolist() == [307, 999, 266] and X["Breed2"].tolist() == [0, 266, 999]
    js = run_js("console.log(JSON.stringify(d.profiles.map(p => m.buildAdoptionFeatureVector(p, d.model))));",
                {"model": {"breeds": [266, 307]}, "profiles": json.loads(df.to_json(orient="records"))}, tmp_path)
    np.testing.assert_allclose(js, X.to_numpy())


@pytest.mark.parametrize("w,h", [(960, 720), (333, 501), (448, 896), (224, 224), (90, 60)])
def test_photo_input_parity_on_textured_photo(nb, tmp_path, w, h):
    rng = np.random.default_rng(w)
    gradient = np.linspace(0, 200, w)[None, :, None] * np.ones((h, 1, 3))
    rgb = (gradient + rng.normal(30, 40, (h, w, 3))).clip(0, 255).astype(np.uint8)
    rgba = np.dstack([rgb, np.full((h, w), 255, np.uint8)])
    js = run_js("console.log(JSON.stringify(Array.from(m.photoInput(d.rgba, d.w, d.h))));",
                {"rgba": rgba.ravel().tolist(), "w": w, "h": h}, tmp_path)
    # Resizing by an uneven factor can round a value that is almost exactly x.5 either way.
    diff = np.abs(np.array(js) - nb["photo_input"](rgb).ravel())
    assert diff.max() <= 1 and (diff > 0).mean() < 1e-3


def test_photo_loading_applies_rotation_and_white_background(nb, tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways
    Image.new("RGB", (40, 20), "red").save(tmp_path / "r.jpg", exif=exif)
    assert nb["load_rgb"](tmp_path / "r.jpg").shape == (40, 20, 3)
    Image.new("RGBA", (8, 8), (0, 0, 0, 0)).save(tmp_path / "t.png")
    assert (nb["load_rgb"](tmp_path / "t.png") == 255).all()


@pytest.mark.skipif(not PARITY_FILE.exists(), reason="run the notebook locally on the Kaggle data first")
def test_exported_models_match_notebook_on_real_rows(tmp_path):
    ref = json.loads(PARITY_FILE.read_text(encoding="utf-8"))
    model = json.loads((ROOT / "app" / "models" / "adoption_risk_model.json").read_text(encoding="utf-8"))
    js = run_js("""console.log(JSON.stringify(
      d.profiles.map(p => m.predictLightGBM(d.model, m.buildAdoptionFeatureVector(p, d.model)))));""",
                {"model": model, "profiles": ref["profiles"]}, tmp_path)
    np.testing.assert_allclose(js, ref["adoption_pred"], atol=1e-6)
