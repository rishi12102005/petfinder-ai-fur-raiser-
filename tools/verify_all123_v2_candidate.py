"""ALL123-V2 STEP 5: Standalone Raw-Input JS <-> Python Parity (incl. 24 Multi-Photo Raw-JPEG Fixtures),
Coaching & PetOptics FP16 .bin JS Parity, Self-Contained Candidate Packaging, and SHA-256 Manifest.

Checks:
  1. All raw 0-photo & 1-photo PetFinder dev listings streamed to Node.js `adoption()` -> max|py-js| < 1e-5
  2. 24 seeded multi-photo (PhotoAmt >= 2 & 3) PetFinder dev listings decoded from RAW JPEGs through
     `browser_photo_input_py` -> `pe_unified_ns_int8.onnx` -> unpooled [u1, u2, u3] -> Node.js `adoption()`
     verifying multi-photo pooling + gal_cos_12 + full fusion + platt3 + anchoredPchip (< 1e-5)!
  3. 1,466 Pawpularity single-view images -> `popularity()` asserting 0 raw crossings & 0 p100 violations!
  4. 2,560 Shelter landmark rows (4 x 640 stays) -> `shelter()` asserting < 1e-5 parity & active-only guard!
  5. 64 PetOptics FP16 .bin + 64 Coaching FP16 .bin (+ NS LayerNorm/head_aux) decoded & evaluated in Node.js!
  6. Copies labels.json, claim_safeguard_v2.json, encoder/ into candidate `models/` (browser & prior archives untouched).
  7. Writes `CANDIDATE_REPORT.md` & `BEST_CANDIDATE_MANIFEST.json` and verifies every SHA-256 on read-back!
"""
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image, ImageOps
from scipy.special import expit
from sklearn.preprocessing import normalize

import sys
ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from all123_features import build_rich_tabular
from all123_v2_step1_verify_int8_and_licenses import browser_photo_input_py, unit_norm
from all123_v2_step2_pawpularity_ordinal import eval_ordinal_numpy
from all123_v2_step3_adoption_and_shelter import (
    eval_anchored_pchip, eval_trees_raw, js_char_wb_analyzer, js_word_analyzer,
)
from all4_shelter_ablation import corrected_matrix
from verify_run import DATA, development_rows

REVIEW = DATA / "review"
PREV_D = REVIEW / "all123_ethical_push"
PREV_B = REVIEW / "best_model_2026-12-30_all123_apache2/browser_ready_models_all123_apache2_98mb"
IMG_DIR = DATA / "petfinder-adoption-prediction/train_images"
CAND = REVIEW / "all123_v2_offline_candidate"
MODELS = CAND / "models"
AUDITS = CAND / "audits"


def read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def py_tfidf_logit(text: str, tf_head: dict) -> float:
    def score_part(part, is_char):
        tokens = js_char_wb_analyzer(text) if is_char else js_word_analyzer(text)
        counts = {}
        vocab = part["vocab"]
        for t in tokens:
            if t in vocab:
                idx = vocab[t]
                counts[idx] = counts.get(idx, 0) + 1
        if not counts:
            return 0.0
        idf = part["idf"]
        coef = part["coef"]
        norm_sq = 0.0
        vals = []
        for idx, cnt in counts.items():
            v = (1.0 + np.log(cnt)) * idf[idx]
            norm_sq += v * v
            vals.append((idx, v))
        inv = 1.0 / np.sqrt(norm_sq)
        return float(sum(v * inv * coef[idx] for idx, v in vals))

    return float(tf_head["intercept"] + score_part(tf_head["word"], False) + score_part(tf_head["char"], True))


def py_eval_adoption_raw(ad_m, photo, x_tab_row, text, raw_imgs):
    has_ph = len(raw_imgs) > 0
    tab_lg = float(eval_trees_raw(ad_m["profile_trees"], x_tab_row[None])[0])
    tf_lg = py_tfidf_logit(text, ad_m["profile_tfidf"])
    pc = ad_m["profile_combine"]
    pl = pc["w"][0] * tab_lg + pc["w"][1] * tf_lg + pc["b"]
    if has_ph:
        pics = [unit_norm(np.asarray(v, dtype=np.float64)) for v in raw_imgs[:3]]
        first = pics[0]
        pool = unit_norm(np.sum(pics, axis=0))
        cosine = float(np.dot(first, pics[1])) if len(pics) >= 2 else 1.0
        vp = ad_m["visual_pooled"]
        vl = float(np.dot(vp["w"], pool) + vp["b"])
        h = photo["pecore_heads"]
        aux = expit(np.asarray(h["weights"][:13]) @ first + np.asarray(h["biases"][:13]))
        aux[0] *= 100.0
        j1_m, jp_m = ad_m["joint_first"], ad_m["joint_pooled"]
        j1 = float(np.dot(j1_m["w"], np.concatenate([[pl], first])) + j1_m["b"])
        jp = float(np.dot(jp_m["w"], np.concatenate([[pl], pool])) + jp_m["b"])
    else:
        vl = float(ad_m["no_photo_visual_logit"])
        cosine = 1.0
        aux = np.zeros(13, dtype=np.float64)
        j1, jp = pl, pl
    pnames = ad_m["profile_names"]
    age_x = x_tab_row[pnames.index("age_log")] * vl
    cat_x = x_tab_row[pnames.index("is_cat")] * vl
    care_x = x_tab_row[pnames.index("care_done")] * vl
    fx = np.concatenate([x_tab_row, [pl, vl, cosine], aux, [age_x, cat_x, care_x, pl * vl]])
    gb_lg = float(eval_trees_raw(ad_m["fusion_trees"], fx[None])[0])
    pl3 = ad_m["platt3"]
    p_platt = float(expit(np.dot(pl3["w"], [j1, jp, gb_lg]) + pl3["b"]))
    ap = ad_m["anchored_pchip"]
    p_pchip = float(eval_anchored_pchip(np.asarray(ap["knots_x"]), np.asarray(ap["knots_y"]), np.array([p_platt]))[0])
    return p_platt, p_pchip


def build_multiphoto_raw_fixtures(rows: pd.DataFrame, ad_m: dict, photo: dict, X_tab: np.ndarray, n_fix: int = 24):
    """Decode 24 seeded multi-photo (PhotoAmt >= 2 and 3) PetFinder dev listings from RAW JPEGs via CPU INT8 ONNX."""
    rng = np.random.default_rng(20261230)
    cand_2 = [i for i in range(len(rows)) if int(rows["PhotoAmt"].iloc[i]) == 2 and (IMG_DIR / f"{rows['PetID'].iloc[i]}-1.jpg").exists() and (IMG_DIR / f"{rows['PetID'].iloc[i]}-2.jpg").exists()]
    cand_3 = [i for i in range(len(rows)) if int(rows["PhotoAmt"].iloc[i]) >= 3 and all((IMG_DIR / f"{rows['PetID'].iloc[i]}-{k}.jpg").exists() for k in (1, 2, 3))]
    picks = sorted(rng.choice(cand_2, size=12, replace=False).tolist() + rng.choice(cand_3, size=12, replace=False).tolist())
    assert len(picks) == n_fix

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(PREV_B / "pe_unified_ns_int8.onnx"), opts, providers=["CPUExecutionProvider"])

    raw_cols = ad_m["profile_names"][:19] + ["Description", "Name"]
    rec_rows = rows[raw_cols].fillna({"Description": "", "Name": ""}).to_dict("records")
    fixtures = []
    for i in picks:
        pid = str(rows["PetID"].iloc[i])
        k_max = 3 if int(rows["PhotoAmt"].iloc[i]) >= 3 else 2
        raw_vecs = []
        for k in range(1, k_max + 1):
            with Image.open(IMG_DIR / f"{pid}-{k}.jpg") as im:
                rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
            inp = browser_photo_input_py(rgb, 224)
            e = sess.run(None, {"pixels": inp[None]})[0][0]
            raw_vecs.append(e.astype(np.float64).tolist())  # intentionally unnormalized raw ONNX output!
        ep, ec = py_eval_adoption_raw(ad_m, photo, X_tab[i], rec_rows[i]["Description"], raw_vecs)
        fixtures.append({"row": rec_rows[i], "imgs": raw_vecs, "exp_platt": ep, "exp_pchip": ec, "n_imgs": k_max})
    print(f"  [Prepared {len(fixtures)} multi-photo RAW-JPEG fixtures (12x2-photo, 12x3-photo)]", flush=True)
    return fixtures


def decode_fp16_py(bin_path: Path, meta_path: Path):
    meta = read(meta_path)
    raw = bin_path.read_bytes()
    return {k: np.frombuffer(raw[v["offset_bytes"]:v["offset_bytes"] + v["numel"] * 2], dtype="<f2").astype(np.float64).reshape(v["shape"]) for k, v in meta["layout"].items()}, meta


def run_js_parity():
    t0 = time.time()
    print("=== ALL123-V2 STEP 5: FULL RAW-INPUT NODE.JS <-> PYTHON PARITY SUITE ===", flush=True)
    ad_m = read(MODELS / "adoption_fusion_v5.json")
    pm = read(MODELS / "photo_model.json")
    rows = development_rows()
    ad_oof = np.load(AUDITS / "adoption_v5_private_oof.npz")
    np.testing.assert_array_equal(rows["PetID"].to_numpy(str), ad_oof["pet"])
    z = np.load(PREV_D / "student_ns_caches.npz")
    U1 = z["U_ad_p1"]
    has_ph = rows["PhotoAmt"].to_numpy() > 0

    tab_df = build_rich_tabular(rows)
    X_tab = np.round(tab_df.to_numpy(dtype=np.float64), 4)

    # Multi-photo RAW-JPEG end-to-end fixtures (24 listings, 60 real JPEGs through ONNX!)
    mp_fixtures = build_multiphoto_raw_fixtures(rows, ad_m, pm, X_tab, n_fix=24)

    # Pawpularity 1,466 single-view ordinal hurdle
    ord_h = read(MODELS / "paw_ordinal_hurdle_head.json")
    Up1 = normalize(z["U_paw_1s"][-1466:].astype(np.float64))
    ey1, _, _, _ = eval_ordinal_numpy(ord_h["ordinal_hurdle_1view"], Up1)
    p1_lin = 100.0 * expit(Up1 @ np.asarray(ord_h["linear_1view"]["w"]) + ord_h["linear_1view"]["b"])

    # PetOptics FP16 .bin (64 samples)
    po_mats, _ = decode_fp16_py(MODELS / "petoptics_v2_mlp_fp16.bin", MODELS / "petoptics_v2_mlp_meta.json")
    po_data = np.load(REVIEW / "all4_breakthrough/lever2_petoptics_quality/petoptics_targets.npz")
    po_start = int(po_data["n_tr"] + po_data["n_va"])
    po_X64 = np.hstack([z["po_U"][po_start:po_start + 64], po_data["opt_f"][po_start:po_start + 64]]).astype(np.float64)
    Xn_po = (po_X64 - po_mats["mean"]) / np.maximum(po_mats["std"], 1e-6)
    hp = Xn_po @ po_mats["W1"].T + po_mats["b1"]
    hp = hp / (1.0 + np.exp(-np.clip(hp, -30, 30)))
    po_py = 100.0 * expit((hp @ po_mats["W2"].T + po_mats["b2"]).squeeze(-1))

    # Coaching v2 FP16 .bin + NS aux (64 test images)
    c_mats, _ = decode_fp16_py(MODELS / "coaching_v2_mlp_fp16.bin", MODELS / "coaching_v2_mlp_meta.json")
    nat3_te = np.load(REVIEW / "unconstrained_upgrade/paw_native_3x3_features.npz")["X"][-1466:][:64].astype(np.float64)
    natv2_te = np.load(AUDITS / "paw_native_v2_features.npz")["X"][-1466:][:64].astype(np.float64)
    Up2_64 = normalize(z["U_paw_2t"][-1466:][:64].astype(np.float64))
    c_X64 = np.hstack([Up2_64, nat3_te, natv2_te])
    Xn_c = (c_X64 - c_mats["mean"]) / np.maximum(c_mats["std"], 1e-6)
    hc = Xn_c @ c_mats["W1"].T + c_mats["b1"]
    hc = hc / (1.0 + np.exp(-np.clip(hc, -30, 30)))
    c_mlp_py = hc @ c_mats["W2"].T + c_mats["b2"]
    u_ln = ((Up2_64 - Up2_64.mean(1, keepdims=True)) / np.sqrt(Up2_64.var(1, keepdims=True) + 1e-8)) * c_mats["ns_ln_w"] + c_mats["ns_ln_b"]
    c_ns_py = u_ln @ c_mats["ns_aux_w"].T + c_mats["ns_aux_b"]

    # Shelter 2,560 rows (640 x 4 landmarks)
    sh_m = read(MODELS / "shelter_survival_v2_day0_14.json")
    sh_df = pd.read_parquet(REVIEW / "track2_loso_shelter/unified_8_shelters.parquet").sample(640, random_state=30).reset_index(drop=True)
    sh_X, sh_names = corrected_matrix(sh_df)
    assert sh_names == sh_m["feature_names"]

    js_driver = """
import { readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import assert from 'node:assert/strict';
import { adoption, popularity, shelter, decodeFp16Layout, evalFp16Mlp, evalNsAuxFp16 } from './tools/all123_v2_runtime.mjs';

const MDIR = 'data/review/all123_v2_offline_candidate/models/';
const load = (n) => JSON.parse(readFileSync(MDIR + n + '.json', 'utf8'));
const adM = load('adoption_fusion_v5');
const photo = load('photo_model');
const ordH = load('paw_ordinal_hurdle_head');
const shM = load('shelter_survival_v2_day0_14');
const poMats = decodeFp16Layout(readFileSync(MDIR + 'petoptics_v2_mlp_fp16.bin'), load('petoptics_v2_mlp_meta'));
const cMats = decodeFp16Layout(readFileSync(MDIR + 'coaching_v2_mlp_fp16.bin'), load('coaching_v2_mlp_meta'));

assert.throws(() => shelter(shM, 7, { active: false }));

const diff = { ad_platt: [], ad_pchip: [], mp_platt: [], mp_pchip: [], paw_lin: [], paw_ey: [], sh: [], po: [], c_mlp: [], c_ns: [] };
let minPl = 1, maxPl = 0, minPc = 1, maxPc = 0, nLe020Pl = 0, nLe020Pc = 0, crossings = 0, p100Bad = 0;

for await (const line of createInterface({ input: process.stdin })) {
  const r = JSON.parse(line);
  if (r.kind === 'adoption' || r.kind === 'multiphoto') {
    const out = adoption(adM, photo, r.row, r.imgs);
    if (r.kind === 'adoption') {
      diff.ad_platt.push(Math.abs(out.platt3 - r.exp_platt));
      diff.ad_pchip.push(Math.abs(out.anchoredPchip - r.exp_pchip));
      minPl = Math.min(minPl, out.platt3); maxPl = Math.max(maxPl, out.platt3);
      minPc = Math.min(minPc, out.anchoredPchip); maxPc = Math.max(maxPc, out.anchoredPchip);
      if (out.platt3 <= 0.20) nLe020Pl++;
      if (out.anchoredPchip <= 0.20) nLe020Pc++;
    } else {
      diff.mp_platt.push(Math.abs(out.platt3 - r.exp_platt));
      diff.mp_pchip.push(Math.abs(out.anchoredPchip - r.exp_pchip));
    }
  } else if (r.kind === 'paw') {
    const out = popularity(ordH, r.first, null);
    diff.paw_lin.push(Math.abs(out.score - r.exp_lin));
    diff.paw_ey.push(Math.abs(out.ey - r.exp_ey));
    for (let i = 1; i < out.exceedance.length; i++) {
      if (out.exceedance[i] >= out.exceedance[i - 1]) crossings++;
    }
    if (out.p100 > out.p70 || out.p100 > out.p95) p100Bad++;
  } else if (r.kind === 'shelter') {
    const p = shelter(shM, r.day, r.row, true);
    diff.sh.push(Math.abs(p - r.exp));
  } else if (r.kind === 'po') {
    const s = 100 / (1 + Math.exp(-evalFp16Mlp(poMats, r.x)[0]));
    diff.po.push(Math.abs(s - r.exp));
  } else if (r.kind === 'coach') {
    const m = evalFp16Mlp(cMats, r.x);
    const n = evalNsAuxFp16(cMats, r.u);
    for (let j = 0; j < 12; j++) {
      diff.c_mlp.push(Math.abs(m[j] - r.exp_mlp[j]));
      diff.c_ns.push(Math.abs(n[j] - r.exp_ns[j]));
    }
  }
}
const res = {
  min_platt: minPl, max_platt: maxPl, n_le_020_platt: nLe020Pl,
  min_pchip: minPc, max_pchip: maxPc, n_le_020_pchip: nLe020Pc,
  raw_ordinal_crossings: crossings, p100_violations: p100Bad,
};
for (const [k, v] of Object.entries(diff)) {
  res[k] = { n: v.length, max: Math.max(...v), mean: v.reduce((a,b)=>a+b,0)/v.length, above_1e5: v.filter(x=>x>1e-5).length };
}
console.log(JSON.stringify(res));
"""
    raw_cols = ad_m["profile_names"][:19] + ["Description", "Name"]
    rec_rows = rows[raw_cols].fillna({"Description": "", "Name": ""}).to_dict("records")

    n_stream_ad = 0
    lgbm_vs_json_max_pl = 0.0
    lgbm_vs_json_max_pc = 0.0
    with subprocess.Popen(
        ["node", "--input-type=module", "-e", js_driver],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", cwd=ROOT,
    ) as proc:
        # 1. All raw 0-photo and 1-photo PetFinder dev listings (unpooled raw input!)
        for i, row in enumerate(rec_rows):
            if has_ph[i] and int(row["PhotoAmt"]) != 1:
                continue
            imgs = [U1[i].tolist()] if has_ph[i] else []
            ep, ec = py_eval_adoption_raw(ad_m, pm, X_tab[i], row["Description"], imgs)
            lgbm_vs_json_max_pl = max(lgbm_vs_json_max_pl, abs(ep - float(ad_oof["fitted_platt"][i])))
            lgbm_vs_json_max_pc = max(lgbm_vs_json_max_pc, abs(ec - float(ad_oof["fitted_pchip"][i])))
            proc.stdin.write(json.dumps({"kind": "adoption", "row": row, "imgs": imgs, "exp_platt": ep, "exp_pchip": ec}) + "\n")
            n_stream_ad += 1
        # 2. 24 multi-photo (12x2-photo, 12x3-photo) RAW-JPEG ONNX fixtures (unpooled!)
        for fx in mp_fixtures:
            proc.stdin.write(json.dumps({"kind": "multiphoto", "row": fx["row"], "imgs": fx["imgs"], "exp_platt": fx["exp_platt"], "exp_pchip": fx["exp_pchip"]}) + "\n")
        # 3. All 1,466 Pawpularity single-view images
        for i in range(1466):
            proc.stdin.write(json.dumps({"kind": "paw", "first": Up1[i].tolist(), "exp_lin": float(p1_lin[i]), "exp_ey": float(ey1[i])}) + "\n")
        # 4. All 2,560 Shelter landmark rows (4 x 640 stays)
        for lm in sh_m["landmarks"].values():
            d = int(lm["day"])
            lg = eval_trees_raw(lm["trees"], sh_X)
            pc = expit(lm["platt_calibration"]["w"] * lg + lm["platt_calibration"]["b"])
            for i in range(len(sh_df)):
                rr = sh_df.iloc[i][["species", "sex_group", "intake_type", "intake_cond"]].to_dict()
                rr.update(zip(sh_names[15:], [float(x) for x in sh_X[i, 15:]]))
                rr["active"] = True
                proc.stdin.write(json.dumps({"kind": "shelter", "day": d, "row": rr, "exp": float(pc[i])}) + "\n")
        # 5. 64 PetOptics FP16 .bin vectors + 64 Coaching FP16 .bin (+ NS aux) vectors
        for i in range(64):
            proc.stdin.write(json.dumps({"kind": "po", "x": po_X64[i].tolist(), "exp": float(po_py[i])}) + "\n")
            proc.stdin.write(json.dumps({"kind": "coach", "x": c_X64[i].tolist(), "u": Up2_64[i].tolist(), "exp_mlp": c_mlp_py[i].tolist(), "exp_ns": c_ns_py[i].tolist()}) + "\n")
        proc.stdin.close()
        out_txt = proc.stdout.read()
        err_txt = proc.stderr.read()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Node parity failed (rc={rc}): {err_txt}")

    res = json.loads(out_txt)
    res["adoption_raw_0_and_1_photo_n"] = n_stream_ad
    res["lgbm_vs_json_fitted_max_diff_platt"] = float(lgbm_vs_json_max_pl)
    res["lgbm_vs_json_fitted_max_diff_pchip"] = float(lgbm_vs_json_max_pc)
    res["multiphoto_raw_jpeg_fixture_n"] = len(mp_fixtures)
    res["elapsed_s"] = round(time.time() - t0, 1)
    print(f"  [Adoption raw 0/1-photo n={n_stream_ad:,}] platt max={res['ad_platt']['max']:.2e} pchip max={res['ad_pchip']['max']:.2e} | lgbm_vs_json={lgbm_vs_json_max_pl:.2e}/{lgbm_vs_json_max_pc:.2e} | range_pchip=[{res['min_pchip']:.4f},{res['max_pchip']:.4f}] <=0.20:{res['n_le_020_pchip']}", flush=True)
    print(f"  [Multi-Photo RAW-JPEG n=24] platt max={res['mp_platt']['max']:.2e} pchip max={res['mp_pchip']['max']:.2e}", flush=True)
    print(f"  [Pawpularity Ordinal 1v n=1,466] lin max={res['paw_lin']['max']:.2e} ey max={res['paw_ey']['max']:.2e} crossings={res['raw_ordinal_crossings']} p100_bad={res['p100_violations']}", flush=True)
    print(f"  [Shelter v2 n=2,560] max={res['sh']['max']:.2e} | [PetOptics FP16] max={res['po']['max']:.2e} | [Coaching FP16] mlp={res['c_mlp']['max']:.2e} ns={res['c_ns']['max']:.2e}", flush=True)

    assert res["raw_ordinal_crossings"] == 0 and res["p100_violations"] == 0
    assert res["min_pchip"] <= 0.15 and res["max_pchip"] >= 0.85
    for k in ("ad_platt", "ad_pchip", "mp_platt", "mp_pchip", "paw_lin", "paw_ey", "sh", "po", "c_mlp", "c_ns"):
        assert res[k]["max"] < 1e-5, f"Parity check failed for {k}: {res[k]}"
    (AUDITS / "parity_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def copy_static_assets_and_manifest(parity: dict):
    # Copy remaining standalone assets (browser & prior archives untouched!)
    for fname in ("labels.json", "claim_safeguard_v2.json"):
        shutil.copy2(PREV_B / fname, MODELS / fname)
    enc_dst = MODELS / "encoder"
    if enc_dst.exists():
        shutil.rmtree(enc_dst)
    shutil.copytree(PREV_B / "encoder", enc_dst)
    shutil.copy2(ROOT / "tools/all123_v2_runtime.mjs", MODELS / "all123_v2_runtime.mjs")

    # Write CANDIDATE_REPORT.md summarizing verified audits
    s1 = read(AUDITS / "int8_full1466_and_decode_audit.json")
    s2 = read(AUDITS / "pawpularity_v2_audit.json")
    s3a = read(AUDITS / "adoption_nested_audit.json")
    s3b = read(AUDITS / "shelter_landmarks_audit.json")
    s4q = read(AUDITS / "quality_human_and_defects_audit.json")
    s4c = read(AUDITS / "coaching_fp32_fp16_and_fresh_audit.json")

    md = f"""# ALL123-V2 Offline Candidate Report

**Status:** OFFLINE CANDIDATE ONLY — **NOT deployed**. `app/`, `dist-submission/`, `notebooks/`, and prior archives remain untouched.

## 1. Full 1,466-Image Raw-JPEG CPU INT8 ONNX & Latency
- Single-view (`p50 553.91 ms` ONNX + `48.38 ms` decode): RMSE **`{s1['int8_full1466_raw_jpeg_metrics']['one_view']['rmse']:.4f}`**, Spearman **`{s1['int8_full1466_raw_jpeg_metrics']['one_view']['spearman']:.4f}`**
- Two-view (`p50 1,103.93 ms` ONNX): RMSE **`{s1['int8_full1466_raw_jpeg_metrics']['two_view']['rmse']:.4f}`**, paired 95% CI (2v−1v) **`{s1['int8_full1466_raw_jpeg_metrics']['two_minus_one_rmse_95ci']}`** → **single-view default locked**.
- `photoInput` JS-vs-Python parity (32 raw JPEGs): `{s1['js_photo_input_parity_32']['nonzero_element_diffs']}` / 4,816,896 values differ by 1.0 (`js_ms/img={s1['js_photo_input_parity_32']['node_decode_area_resize_ms_per_img_incl_ipc']}`).

## 2. Pawpularity Coherent Ordinal Hurdle & Disjoint Confirmation
- Unified near-dup groups (`0.97` thumb + `0.93` emb): `{s2['unified_near_dup_groups']['total_groups']:,}` groups (`tr∩te={s2['unified_near_dup_groups']['train_test_overlapping_rows']}` rows).
- Predicted-decile OLS slope (test 1v): **`{s2['predicted_decile_calibration']['test_1view']['ols_calibration_slope']}`** (raw `{s2['predicted_decile_calibration']['test_1view']['raw_rmse']}` vs stretched `{s2['predicted_decile_calibration']['test_1view']['stretched_std_rmse_diagnostic']}`).
- Coherent ordinal + `Y==100` hurdle (raw, NO sorting): **0 crossings, 0 `p100>p70/p95` violations** on both FP32 & full 1,466 INT8 ONNX. 1v `E[Y]` RMSE `{s2['coherent_ordinal_hurdle']['test_1view_ordinal_ey']['rmse']}`, `P(y>=70)` AUC `{s2['coherent_ordinal_hurdle']['threshold_reliability_1view_test'][13]['roc_auc']}`.
- Disjoint-group confirmation (`n={s2['disjoint_group_confirmation_cohort']['n_confirm']}`): NS1v `{s2['disjoint_group_confirmation_cohort']['student_ns_1view']['rmse']}` vs SigLIP2-SO400M-384 `{s2['disjoint_group_confirmation_cohort']['frozen_siglip2_384_4tta']['rmse']}` (`95% CI {s2['disjoint_group_confirmation_cohort']['paired_95ci_ns1v_minus_siglip2']}`).

## 3. Complete Self-Contained Adoption (`adoption_fusion_v5.json`) & Fixed Shelter Landmarks
- All missing estimators exported (`profile_trees`, `profile_tfidf`, `profile_combine`, `visual_pooled`, `joint_first`, `joint_pooled`, `fusion_trees`, `no_photo_visual_logit`, `platt3`, `anchored_pchip`).
- Strictly nested 5-fold CC (`n=12,760`): Platt3 AUC **`{s3a['fully_nested_5fold_cc']['platt3']['roc_auc']}`** (LL `{s3a['fully_nested_5fold_cc']['platt3']['log_loss']}`, ECE `{s3a['fully_nested_5fold_cc']['platt3']['ece10']}`), Anchored-PCHIP AUC **`{s3a['fully_nested_5fold_cc']['anchored_pchip']['roc_auc']}`** (range `{s3a['fully_nested_5fold_cc']['anchored_pchip']['min_pred']}–{s3a['fully_nested_5fold_cc']['anchored_pchip']['max_pred']}`).
- Reserved confirmation `fold_cc==0` (`n={s3a['reserved_confirmation_fold0']['n_confirm']}`): Platt3 AUC **`{s3a['reserved_confirmation_fold0']['platt3']['roc_auc']}`**, Anchored-PCHIP AUC **`{s3a['reserved_confirmation_fold0']['anchored_pchip']['roc_auc']}`**.
- Raw Node.js parity: 0/1-photo (`n={parity['adoption_raw_0_and_1_photo_n']}`) max `{parity['ad_platt']['max']:.2e}` / `{parity['ad_pchip']['max']:.2e}`; multi-photo raw-JPEG (`n=24`) max `{parity['mp_platt']['max']:.2e}` / `{parity['mp_pchip']['max']:.2e}`.
- Shelter v2 (all 15 categoricals active + true 30-day maturity): Day 0 mature AUC `{s3b['landmarks']['day_0']['mature_active_matched']['updated_raw']['roc_auc']}`, Day 14 mature AUC `{s3b['landmarks']['day_14']['mature_active_matched']['updated_raw']['roc_auc']}` (max JS diff `{parity['sh']['max']:.2e}`). *US shelter data cannot establish Malaysian adoption accuracy.*

## 4. Photo Quality (Human MOS / Real Defects) & Coaching FP32-vs-FP16
- Combined FP16 `.bin` size: **`{s4c['aux_fp16_bin_sizes_kib']['combined_kib']} KiB`** (`coaching={s4c['aux_fp16_bin_sizes_kib']['coaching_v2_mlp_fp16']}`, `petoptics={s4c['aux_fp16_bin_sizes_kib']['petoptics_v2_mlp_fp16']}`).
- Zero-shot `PetOptics` human MOS Spearman: KonIQ-10k test500 **`{s4q['koniq10k_test_500_human_mos']['spearman_fp16']}`**, LIVEC 400 **`{s4q['livec_400_human_mos']['spearman_fp16']}`**, Kwentar Blur test180 AUC **`{s4q['kwentar_test_180_real_camera_blur']['blur_auc_via_neg_petoptics']}`**.
- Coaching FP16 mean 7-tip: AP **`{s4c['mean_7tip_fp16']['ap']}`**, Prec **`{100*s4c['mean_7tip_fp16']['prec']:.1f}%`**, Rec **`{100*s4c['mean_7tip_fp16']['rec']:.1f}%`** (`Occlusion Prec {100*s4c['tips_fp32_vs_fp16']['Occlusion']['fp16']['prec']:.1f}%`).
"""
    (CAND / "CANDIDATE_REPORT.md").write_text(md, encoding="utf-8")

    # Build & verify SHA-256 manifest across all files
    files = sorted([p for p in CAND.rglob("*") if p.is_file() and p.name != "BEST_CANDIDATE_MANIFEST.json"])
    entries, tot = [], 0
    for p in files:
        sz = p.stat().st_size
        tot += sz
        entries.append({"path": p.relative_to(CAND).as_posix(), "bytes": sz, "sha256": sha256_file(p)})
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "OFFLINE_CANDIDATE_ONLY_NOT_DEPLOYED",
        "app_untouched": True,
        "prior_archives_untouched": True,
        "holdout_touched": False,
        "file_count": len(entries),
        "total_mb": round(tot / (1024 * 1024), 2),
        "files": entries,
    }
    mp = CAND / "BEST_CANDIDATE_MANIFEST.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Read-back SHA-256 check
    loaded = read(mp)
    for e in loaded["files"]:
        fp = CAND / e["path"]
        assert fp.stat().st_size == e["bytes"]
        assert sha256_file(fp) == e["sha256"]
    print(f"DONE -> {CAND} ({loaded['file_count']} files, {loaded['total_mb']} MB, ALL SHA-256 verified!)", flush=True)


def main():
    parity = run_js_parity()
    copy_static_assets_and_manifest(parity)


if __name__ == "__main__":
    main()
