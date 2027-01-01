import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "petfinder_fundraising_model.ipynb"
PARITY_FILE = ROOT / "data" / "parity_reference.json"
sys.path.insert(0, str(ROOT / "tools"))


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


def test_photo_section_uses_no_imagenet_linked_weights():
    import ast

    source = "\n".join(notebook_source())
    for name in ("mobilenet", "torchvision", "dinov2", "siglip", "weights='DEFAULT'"):
        assert name not in source.lower() and name not in source
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    # The previously inspected group is not scored again in the public notebook.
    assert len([n for n in calls if n.func.id == "fit_blend"]) == 3  # the third is the 100-day target


def test_deployment_fits_the_bandwidth_calculator():
    files = [p for p in (ROOT / "app").rglob("*") if p.is_file() and not p.name.startswith(("LICENSE", "NOTICE"))]  # licence texts are never downloaded
    photo = [p for p in files if p.parent == ROOT / "app" / "models" / "encoder"]  # fetched with a first photo check
    assert sum(p.stat().st_size for p in photo) <= 98_200_000 and all(p.stat().st_size <= 25 * 1024 * 1024 for p in photo)
    slow = [p for p in files if p.parent == ROOT / "app" / "models" / "slow"]  # fetched only when a visitor asks
    assert slow and sum(p.stat().st_size for p in slow) <= 600_000
    sample = [p for p in files if p.name == "sample-dog.webp"]  # fetched only when a sample is tried
    files = [p for p in files if p not in photo + sample and p not in slow]
    runtime = [p for p in files if "vendor" in p.parts]
    assert sum(p.stat().st_size for p in runtime) <= 15_100_000
    assert sum(p.stat().st_size for p in photo + runtime + sample) <= 113_300_000  # the page says 113 MB
    assert sum(p.stat().st_size for p in files if p not in runtime) <= 1_250_000  # the cost page rounds this to 1.2 MB; 1.25 MB is the most the owner allows


def test_slow_risk_matches_python_and_its_photo_heads(tmp_path):
    run = ROOT / "data/review/slow_risk_run"
    if not (run / "slow_parity.json").exists() or not PARITY_FILE.exists():
        pytest.skip("needs the local 100-day run and reference profiles")
    profiles = json.loads(PARITY_FILE.read_text(encoding="utf-8"))["profiles"]
    shifts = [-1.5, 0.0, 1.5]
    got = run_js("""
    const read = (p) => JSON.parse(fs.readFileSync(p, 'utf8'));
    const model = read('app/models/adoption_risk_model.json'), slow = read('app/models/slow/model.json');
    const risk = (p, o) => m.predictSlowRisk(model, slow, p, o);
    console.log(JSON.stringify({ heads: slow.heads, raw: d.profiles.map((p) => risk(p).raw),
      photo: ['photo'].map((kind) => d.shifts.map((shift) => d.profiles.map((p) => risk(p, { shift, kind })))),
      capped: d.profiles.map((p) => risk(p, { ceiling: 0.05 }).prob) }));
    """, {"profiles": profiles, "shifts": shifts}, tmp_path)
    raw = np.array(got["raw"])
    np.testing.assert_allclose(raw, json.loads((run / "slow_parity.json").read_text()), atol=1e-6)
    logit = np.log(raw / (1 - raw))
    for kind, by_shift in zip(("photo",), got["photo"]):
        intercept, on_profile, on_photo = got["heads"][kind]
        for shift, rows in zip(shifts, by_shift):
            want = 1 / (1 + np.exp(-(intercept + on_profile * logit + on_photo * shift)))
            assert {r["used"] for r in rows} == {kind}
            np.testing.assert_allclose([r["prob"] for r in rows], want, atol=1e-9)
    assert max(got["capped"]) <= 0.05


def test_photo_output_contract():
    folder = ROOT / "app" / "models"
    meta = json.loads((folder / "photo_model.json").read_text())
    head = json.loads((folder / "encoder" / "head.json").read_text())
    together = b"".join((folder / "encoder" / part).read_bytes() for part in head["parts"])
    heads = (folder / "encoder" / "heads.bin").read_bytes()
    assert len(together) == head["bytes"] and hashlib.sha256(together).hexdigest() == head["sha256"]
    assert len(heads) == head["heads_bytes"] and hashlib.sha256(heads).hexdigest() == head["heads_sha256"]
    assert len(heads) == 4 * (13 * 768 + 13 + 768 + 32 * 768 + 32 + 1) and len(head["weights"]) == 768
    assert head["preprocess"] == meta["preprocess"]
    assert len(meta["outputs"]) == 15 and meta["outputs"][0] == "Pawpularity"
    assert meta["risk_head"]["index"] == 13 and meta["risk_head"]["centre"] == 0
    for tip in meta["tips"] + ([meta["blur_calibrator"]] if "blur_calibrator" in meta else []):
        assert meta["outputs"][tip["index"]] == tip.get("label", "Blur")
        assert 0.8 <= tip["precision"] <= 1 and 0 <= tip["threshold"] <= 1


def test_photo_heads_read_the_feature_the_same_way_in_python_and_the_browser(tmp_path):
    rng = np.random.default_rng(3)
    feature = rng.normal(size=768) * 0.45  # about the length the network gives, far from 1
    heads = rng.normal(size=13 * 768 + 13 + 768 + 32 * 768 + 32 + 1).astype(np.float32) * 0.05
    heads[-33:] = np.abs(heads[-33:])
    risk = {"weights": (rng.normal(size=768) * 0.02).tolist(), "bias": 0.1, "low": -5, "high": 5}
    got = run_js("console.log(JSON.stringify(Array.from(m.peOutputs(Float32Array.from(d.f), Float32Array.from(d.h), d.r))));",
                 {"f": feature.tolist(), "h": heads.tolist(), "r": risk}, tmp_path)
    f = feature.astype(np.float32).astype(float)
    unit = f / np.linalg.norm(f)
    W, b = heads[:13 * 768].reshape(13, 768), heads[13 * 768:13 * 768 + 13]
    mean, rest = heads[13 * 768 + 13:][:768], heads[13 * 768 + 13 + 768:]
    basis, scale, leftover = rest[:32 * 768].reshape(32, 768), rest[32 * 768:-1], rest[-1]
    z = W @ unit + b
    score = np.clip(z[0], 0.01, 0.99)
    away = unit - mean
    p = basis @ away
    far = (((p * scale) ** 2).sum() + ((away ** 2).sum() - (p ** 2).sum()) * leftover) / 768
    shift = np.clip(risk["bias"] + np.dot(risk["weights"], f), -5, 5)  # the risk head reads the feature as it is
    want = [np.log(score / (1 - score)), *z[1:], shift, far]
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


def test_sponsor_notebook_and_browser_parity(tmp_path):
    source = next(s for s in notebook_source() if "def goal_sen" in s)
    ns = {"np": np, "pd": pd}
    food = next(s for s in notebook_source() if "FOOD_MONTH_CUTS = " in s)
    exec(food[:food.index("speed, qty")] + food[food.index("def food_months"):food.index("def earlier_rule")], ns)
    exec(source.split("def replay(")[0], ns)
    rng = np.random.default_rng(42)
    df = pd.DataFrame({k: rng.integers(1, 4, 280) for k in
                       ["Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity"]})
    df["Type"] = rng.integers(1, 3, 280)
    risk = rng.random(len(df))
    needs = ns["goal_sen"](df, risk)
    payload = []
    expected = []
    for i in range(0, len(df), 7):
        v = np.arange(i, i + 7)
        for policy in ("risk", "efficiency"):
            priority = risk[v] if policy == "risk" else risk[v] / needs[v]
            order = np.argsort(-priority, kind="stable")
            budget = int(rng.integers(0, 650000))
            net = ns["allocate_sen"](needs[v], order, budget)
            expected.append([needs[v].tolist(), net.tolist()])
            payload.append([df.iloc[v].to_dict(orient="records"), risk[v].tolist(), budget, policy])
    result = run_js("""
      const {computeCarePlan, allocateSponsorPool} = await import('./app/src/fundraising.js');
      console.log(JSON.stringify(d.map(([rows, risk, budget, policy]) => {
        const pets = rows.map((p, i) => ({i, longStayProb: risk[i], needSen: computeCarePlan(p, risk[i]).goalSen}));
        const net = allocateSponsorPool(pets, budget, policy).rows.sort((a,b) => a.i-b.i);
        return [pets.map(p => p.needSen), net.map(p => p.netSen)];
      })));
    """, payload, tmp_path)
    assert result == expected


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


def centre_crop_input(rgb):
    """The private resize that unified_v3 was trained on. Kept only to prove the check below catches it."""
    h, w = rgb.shape[:2]
    scale = max(224 / w, 224 / h)
    nw, nh = max(224, round(w * scale)), max(224, round(h * scale))
    x, y = (nw - 224) // 2, (nh - 224) // 2
    resized = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR)
    return np.asarray(resized.crop((x, y, x + 224, y + 224)))


def pixels_agree(a, b):
    diff = np.abs(np.asarray(a, float).ravel() - np.asarray(b, float).ravel())
    return diff.max() <= 1 and (diff > 0).mean() < 1e-3


@pytest.mark.parametrize("w,h,turned", [(960, 540, False), (540, 960, False), (600, 600, False), (800, 500, True)])
def test_trainer_and_app_see_the_same_pixels(tmp_path, w, h, turned):
    import photo_preprocess as trainer

    rng = np.random.default_rng(w)
    ramp = np.linspace(0, 200, w)[None, :, None] * np.ones((h, 1, 3)) * np.array([1, 0.6, 0.3])
    exif = Image.Exif()
    if turned:
        exif[0x0112] = 6
    file = tmp_path / "photo.png"
    Image.fromarray((ramp + rng.normal(30, 20, (h, w, 3))).clip(0, 255).astype(np.uint8)).save(file, exif=exif)
    rgb = trainer.load_rgb(file)
    assert rgb.shape[:2] == ((w, h) if turned else (h, w))
    rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
    app = run_js("console.log(JSON.stringify(Array.from(m.photoInput(d.rgba, d.w, d.h))));",
                 {"rgba": rgba.ravel().tolist(), "w": rgb.shape[1], "h": rgb.shape[0]}, tmp_path)
    assert pixels_agree(app, trainer.photo_input(rgb))
    assert not pixels_agree(app, centre_crop_input(rgb)), "this check must catch the unified_v3 mistake"


def test_shipped_photo_model_was_trained_on_the_app_input(tmp_path):
    import photo_preprocess as trainer

    meta = json.loads((ROOT / "app" / "models" / "photo_model.json").read_text(encoding="utf-8"))
    app_id = run_js("console.log(JSON.stringify(m.PHOTO_PREPROCESS_ID));", {}, tmp_path)
    assert meta["preprocess"] == trainer.PHOTO_PREPROCESS_ID == app_id


def test_photo_trainer_has_no_private_resize():
    source = (ROOT / "tools" / "train_unified_photo_v3.py").read_text(encoding="utf-8")
    assert "from photo_preprocess import" in source
    assert not re.search(r"def (photo_input|load_rgb)|\.resize\(|\.crop\(", source)


def test_photo_loading_applies_rotation_and_white_background(nb, tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways
    Image.new("RGB", (40, 20), "red").save(tmp_path / "r.jpg", exif=exif)
    assert nb["load_rgb"](tmp_path / "r.jpg").shape == (40, 20, 3)
    Image.new("RGBA", (8, 8), (0, 0, 0, 0)).save(tmp_path / "t.png")
    assert (nb["load_rgb"](tmp_path / "t.png") == 255).all()


@pytest.mark.parametrize("w,h", [(960, 720), (333, 501), (448, 896), (224, 224), (90, 60)])
def test_lap_center50_parity_with_js(nb, tmp_path, w, h):
    rng = np.random.default_rng(w + 7)
    rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    rgba = np.dstack([rgb, np.full((h, w), 255, np.uint8)])
    data = tmp_path / "lap.json"
    data.write_text(json.dumps({"rgba": rgba.ravel().tolist(), "w": w, "h": h}), encoding="utf-8")
    script = f"""
    import fs from 'node:fs';
    import {{ lapCenter50 }} from './app/src/photo.js';
    const d = JSON.parse(fs.readFileSync({json.dumps(str(data))}, 'utf8'));
    console.log(JSON.stringify(lapCenter50(d.rgba, d.w, d.h)));
    """
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    js_val = json.loads(proc.stdout)
    py_val = nb["lap_center50"](rgb)
    np.testing.assert_allclose(js_val, py_val, atol=1e-9)


def test_interpret_photo_blur_calibrator(tmp_path):
    meta = {
        "size": 224,
        "outputs": ["Pawpularity", "Blur"],
        "tips": [],
        "blur_calibrator": {
            "index": 1,
            "intercept": -1.0,
            "coef_logit": 1.2,
            "coef_lap": -0.8,
            "threshold": 0.5,
            "advice": "Blurry photo",
        },
    }
    res_blurry = run_js(
        "console.log(JSON.stringify(m.interpretPhoto(d.logits, d.meta, d.lapVar)));",
        {"logits": [0.0, 2.0], "meta": meta, "lapVar": 0.5}, tmp_path,
    )
    res_sharp = run_js(
        "console.log(JSON.stringify(m.interpretPhoto(d.logits, d.meta, d.lapVar)));",
        {"logits": [0.0, -1.0], "meta": meta, "lapVar": 3.0}, tmp_path,
    )
    assert res_blurry["tips"] == ["Blurry photo"]
    assert res_sharp["tips"] == []


@pytest.mark.skipif(not PARITY_FILE.exists(), reason="run the notebook locally on the Kaggle data first")
def test_exported_models_match_notebook_on_real_rows(tmp_path):
    ref = json.loads(PARITY_FILE.read_text(encoding="utf-8"))
    model = json.loads((ROOT / "app" / "models" / "adoption_risk_model.json").read_text(encoding="utf-8"))
    js = run_js("""console.log(JSON.stringify(
      d.profiles.map(p => m.predictAdoptionRisk(d.model, p))));""",
                {"model": model, "profiles": ref["profiles"]}, tmp_path)
    np.testing.assert_allclose(js, ref["adoption_pred"], atol=1e-6)
