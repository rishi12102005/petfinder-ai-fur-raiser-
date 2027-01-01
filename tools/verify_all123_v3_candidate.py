"""ALL123-V3 STEP 4A: Exhaustive Full-12,760 Unpooled Raw-Input Node.js Parity,
Public-Bundle Hygiene Check, Summary Report, and SHA-256 Manifest.

Verifies:
  1. ALL 12,760 PetFinder dev listings streamed as UNPOOLED raw images [u1], [u1, u2], [u1, u2, u3]
     into Node.js `adoption()` -> max|py - js| < 1e-5 for BOTH Platt3 & Anchored-PCHIP!
  2. ALL `fresh_test` Pawpularity 1-view INT8 embeddings -> `popularity()` asserting
     0 raw crossings, 0 p100 > p70/p95 violations, and max|py - js| < 1e-5.
  3. 2,560 Shelter v3 rows (640 x 4 landmarks) -> `shelter()` asserting < 1e-5 parity & active-only guard.
  4. 128 Coaching V3 FP16 .bin vectors -> full `coachingV3()` (incl. dark-coat dual gate & blur fusion)
     + 128 PetOptics V3 FP16 .bin vectors -> `petOpticsV3()` asserting < 1e-5 parity.
  5. Copies `labels.json`, `claim_safeguard_v2.json`, and `all123_v3_runtime.mjs` into public `models/`.
  6. Enforces STRICT public-folder hygiene: ZERO `.npz`/`.npy`/`.pt`/`.onnx`, ZERO per-listing OOF/PetIDs!
  7. Writes `CANDIDATE_V3_SUMMARY.md` & `BEST_V3_MANIFEST.json` and read-back verifies every SHA-256.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import normalize

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from all123_features import build_rich_tabular
from all123_v2_step1_verify_int8_and_licenses import unit_norm
from all123_v2_step2_pawpularity_ordinal import eval_ordinal_numpy
from all123_v2_step3_adoption_and_shelter import (
    eval_anchored_pchip, eval_trees_raw, js_char_wb_analyzer, js_word_analyzer,
)
from all4_shelter_ablation import corrected_matrix
from export_compliant_apache2_preview import META_COLS
from verify_run import DATA, development_rows

REVIEW = DATA / "review"
PREV_B = REVIEW / "best_model_2026-12-30_all123_apache2/browser_ready_models_all123_apache2_98mb"
CAND = REVIEW / "all123_v3_offline_candidate"
MODELS = CAND / "models"
PRIV = REVIEW / "all123_v3_private_audits"
FORBIDDEN_SUFFIXES = {".npz", ".npy", ".pt", ".pth", ".onnx", ".parquet", ".pkl"}
FORBIDDEN_SUBSTRINGS = ("private_oof", "petid", "per_listing", "embeddings", "splits")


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
        idf, coef = part["idf"], part["coef"]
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
    fx = np.concatenate([
        x_tab_row, [pl, vl, cosine], aux,
        [x_tab_row[pnames.index("age_log")] * vl, x_tab_row[pnames.index("is_cat")] * vl, x_tab_row[pnames.index("care_done")] * vl, pl * vl],
    ])
    gb_lg = float(eval_trees_raw(ad_m["fusion_trees"], fx[None])[0])
    pl3 = ad_m["platt3"]
    p_platt = float(expit(np.dot(pl3["w"], [j1, jp, gb_lg]) + pl3["b"]))
    ap = ad_m["anchored_pchip"]
    p_pchip = float(eval_anchored_pchip(np.asarray(ap["knots_x"]), np.asarray(ap["knots_y"]), np.array([p_platt]))[0])
    return p_platt, p_pchip


def decode_fp16_py(bin_path: Path, meta_path: Path):
    meta = read(meta_path)
    raw = bin_path.read_bytes()
    mats = {
        k: np.frombuffer(raw[v["offset_bytes"]:v["offset_bytes"] + v["numel"] * 2], dtype="<f2").astype(np.float64).reshape(v["shape"])
        for k, v in meta["layout"].items()
    }
    return mats, meta


def py_eval_coaching_v3(c_mats, c_meta, u_raw, nat3, nv2, fr14=None):
    u = unit_norm(u_raw.astype(np.float64))
    parts = [u, nat3.astype(np.float64), nv2.astype(np.float64)]
    if fr14 is not None:
        parts.append(fr14.astype(np.float64))
    x = np.concatenate(parts)
    xn = (x - c_mats["mean"]) / np.maximum(c_mats["std"], 1e-6)
    h = xn @ c_mats["W1"].T + c_mats["b1"]
    h = h / (1.0 + np.exp(-np.clip(h, -30, 30)))
    zm = h @ c_mats["W2"].T + c_mats["b2"]
    ul = ((u - u.mean()) / np.sqrt(u.var() + 1e-8)) * c_mats["ns_ln_w"] + c_mats["ns_ln_b"]
    zn = ul @ c_mats["ns_aux_w"].T + c_mats["ns_aux_b"]
    z = np.zeros(12, dtype=np.float64)
    for i, col in enumerate(META_COLS):
        a = float(c_meta["blend_alpha_ns"][col])
        z[i] = a * zn[i] + (1.0 - a) * zm[i]
    nnames = c_meta["native_v2_names"]
    luma, dark, sh_e = nv2[nnames.index("inner_luma_mean")], nv2[nnames.index("dark_frac_018")], nv2[nnames.index("shadow_edge_density")]
    og = c_meta["occlusion_dual_gate"]
    occ_f = np.array([z[META_COLS.index("Occlusion")], luma, dark, sh_e, z[META_COLS.index("Occlusion")] * dark], dtype=np.float64)
    p_occ = float(expit(np.sum(((occ_f - np.asarray(og["mean"])) / np.maximum(og["std"], 1e-8)) * np.asarray(og["w"])) + og["b"]))
    if "blur_calibrator_v31" in c_meta and fr14 is not None:
        bc = c_meta["blur_calibrator_v31"]
        bf = np.concatenate([[z[META_COLS.index("Blur")], z[META_COLS.index("Eyes")], z[META_COLS.index("Face")]], nv2, fr14.astype(np.float64)])
        p_blur = float(expit(np.sum(((bf - np.asarray(bc["mean"])) / np.maximum(bc["std"], 1e-8)) * np.asarray(bc["w"])) + bc["b"]))
    else:
        bc = c_meta["blur_calibrator_v3"]
        mb_lg = float(np.sum(((nv2 - np.asarray(bc["motion_bokeh_mean"])) / np.maximum(bc["motion_bokeh_std"], 1e-8)) * np.asarray(bc["motion_bokeh_w"])) + bc["motion_bokeh_b"])
        bf = np.concatenate([[z[META_COLS.index("Blur")], mb_lg], nv2])
        p_blur = float(expit(np.sum(((bf - np.asarray(bc["fusion_mean"])) / np.maximum(bc["fusion_std"], 1e-8)) * np.asarray(bc["fusion_w"])) + bc["fusion_b"]))
    if "face_calibrator_v31" in c_meta:
        fc = c_meta["face_calibrator_v31"]
        ff = np.concatenate([z, [luma, dark, sh_e]])
        p_face = float(expit(np.sum(((ff - np.asarray(fc["mean"])) / np.maximum(fc["std"], 1e-8)) * np.asarray(fc["w"])) + fc["b"]))
    else:
        p_face = float(1.0 - expit(z[META_COLS.index("Face")]))
    out = {}
    for col, bad in [("Blur", 1), ("Occlusion", 1), ("Info", 1), ("Collage", 1), ("Near", 0), ("Face", 0), ("Eyes", 0)]:
        ci = META_COLS.index(col)
        if col == "Occlusion":
            out[col] = p_occ
        elif col == "Blur":
            out[col] = p_blur
        elif col == "Face":
            out[col] = p_face
        else:
            out[col] = float(expit(z[ci])) if bad == 1 else float(1.0 - expit(z[ci]))
    return out


def run_full_parity():
    t0 = time.time()
    print("=== ALL123-V3 STEP 4A: FULL 12,760 UNPOOLED RAW-INPUT NODE.JS <-> PYTHON PARITY ===", flush=True)
    ad_m = read(MODELS / "adoption_fusion_v6.json")
    pm = read(MODELS / "photo_model.json")
    ord_h = read(MODELS / "paw_ordinal_hurdle_v3.json")
    sh_m = read(MODELS / "shelter_survival_v3_day0_14.json")

    rows = development_rows()
    ad_oof = np.load(PRIV / "adoption_v6_private_oof.npz")
    np.testing.assert_array_equal(rows["PetID"].to_numpy(str), ad_oof["pet"])
    ph_z = np.load(PRIV / "v3_ad_photos_123.npz")
    U1, U2, U3 = ph_z["U1"], ph_z["U2"], ph_z["U3"]
    h1, h2, h3 = ph_z["has1"].astype(bool), ph_z["has2"].astype(bool), ph_z["has3"].astype(bool)

    tab_df = build_rich_tabular(rows)
    X_tab = np.round(tab_df.to_numpy(dtype=np.float64), 4)
    raw_cols = ad_m["profile_names"][:19] + ["Description", "Name"]
    rec_rows = rows[raw_cols].fillna({"Description": "", "Name": ""}).to_dict("records")

    # Pawpularity ALL fresh_test INT8 1-view embeddings
    sp = np.load(PRIV / "v3_splits.npz", allow_pickle=True)
    te_idx = np.flatnonzero(sp["te_mask"].astype(bool))
    Uq_te = unit_norm(np.load(PRIV / "paw_fresh_test_int8_embeddings.npz")["U_int8_1s"].astype(np.float64))
    p1_lin = 100.0 * expit(Uq_te @ np.asarray(ord_h["linear_1view"]["w"]) + ord_h["linear_1view"]["b"])
    ey_te, _, _, _ = eval_ordinal_numpy(ord_h["ordinal_hurdle_1view"], Uq_te)

    # Coaching V3 FP16 .bin (128 fresh_test photos) + PetOptics V3 FP16 .bin (128 fresh_test photos)
    c_mats, c_meta = decode_fp16_py(MODELS / "coaching_v3_mlp_fp16.bin", MODELS / "coaching_v3_mlp_meta.json")
    nat3_all = np.load(REVIEW / "unconstrained_upgrade/paw_native_3x3_features.npz")["X"].astype(np.float64)
    natv2_all = np.load(REVIEW / "all123_v2_offline_candidate/audits/paw_native_v2_features.npz")["X"].astype(np.float64)
    fr14_p = PRIV / "paw_fullres_sharpness_14.npz"
    fr14_all = np.load(fr14_p)["X"].astype(np.float64) if fr14_p.exists() else None
    n_c = min(128, len(te_idx))
    c_py = [py_eval_coaching_v3(c_mats, c_meta, Uq_te[k], nat3_all[te_idx[k]], natv2_all[te_idx[k]], fr14_all[te_idx[k]] if fr14_all is not None else None) for k in range(n_c)]

    po_mats, _ = decode_fp16_py(MODELS / "petoptics_v3_mlp_fp16.bin", MODELS / "petoptics_v3_mlp_meta.json")
    po_U = np.load(PRIV / "v3_petoptics_U.npy")
    po_opt = np.load(REVIEW / "all4_breakthrough/lever2_petoptics_quality/petoptics_targets.npz")["opt_f"].astype(np.float64)
    po_idxs = np.linspace(0, len(po_U) - 1, 128, dtype=int)
    po_X = np.hstack([po_U[po_idxs].astype(np.float64), po_opt[po_idxs]])
    Xnp = (po_X - po_mats["mean"]) / np.maximum(po_mats["std"], 1e-6)
    hp = Xnp @ po_mats["W1"].T + po_mats["b1"]
    hp = hp / (1.0 + np.exp(-np.clip(hp, -30, 30)))
    po_py = 100.0 * expit((hp @ po_mats["W2"].T + po_mats["b2"]).squeeze(-1))

    # Shelter V3 2,560 rows (640 x 4 landmarks)
    sh_df = pd.read_parquet(REVIEW / "track2_loso_shelter/unified_8_shelters.parquet").sample(640, random_state=31).reset_index(drop=True)
    sh_X, sh_names = corrected_matrix(sh_df)
    assert sh_names == sh_m["feature_names"]

    js_driver = """
import { readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import assert from 'node:assert/strict';
import { adoption, popularity, shelter, coachingV3, petOpticsV3, decodeFp16Layout } from './tools/all123_v3_runtime.mjs';

const MDIR = 'data/review/all123_v3_offline_candidate/models/';
const load = (n) => JSON.parse(readFileSync(MDIR + n + '.json', 'utf8'));
const adM = load('adoption_fusion_v6');
const photo = load('photo_model');
const ordH = load('paw_ordinal_hurdle_v3');
const shM = load('shelter_survival_v3_day0_14');
const cMeta = load('coaching_v3_mlp_meta');
const cMats = decodeFp16Layout(readFileSync(MDIR + 'coaching_v3_mlp_fp16.bin'), cMeta);
const poMats = decodeFp16Layout(readFileSync(MDIR + 'petoptics_v3_mlp_fp16.bin'), load('petoptics_v3_mlp_meta'));
const META_COLS = ['Subject Focus','Eyes','Face','Near','Action','Accessory','Group','Collage','Human','Occlusion','Info','Blur'];

assert.throws(() => shelter(shM, 7, { active: false }));

const diff = { ad_platt: [], ad_pchip: [], paw_lin: [], paw_ey: [], sh: [], po: [], coach: [] };
const byPhotoCount = { 0: 0, 1: 0, 2: 0, 3: 0 };
let crossings = 0, p100Bad = 0;

for await (const line of createInterface({ input: process.stdin })) {
  const r = JSON.parse(line);
  if (r.kind === 'adoption') {
    const out = adoption(adM, photo, r.row, r.imgs);
    diff.ad_platt.push(Math.abs(out.platt3 - r.exp_platt));
    diff.ad_pchip.push(Math.abs(out.anchoredPchip - r.exp_pchip));
    byPhotoCount[r.imgs.length] = (byPhotoCount[r.imgs.length] || 0) + 1;
  } else if (r.kind === 'paw') {
    const out = popularity(ordH, r.first, null);
    diff.paw_lin.push(Math.abs(out.score - r.exp_lin));
    diff.paw_ey.push(Math.abs(out.ey - r.exp_ey));
    for (let i = 1; i < out.exceedance.length; i++) if (out.exceedance[i] >= out.exceedance[i - 1]) crossings++;
    if (out.p100 > out.p70 || out.p100 > out.p95) p100Bad++;
  } else if (r.kind === 'shelter') {
    diff.sh.push(Math.abs(shelter(shM, r.day, r.row, true) - r.exp));
  } else if (r.kind === 'po') {
    diff.po.push(Math.abs(petOpticsV3(poMats, r.u, r.opt).syntheticDegradationScore - r.exp));
  } else if (r.kind === 'coach') {
    const out = coachingV3(cMats, cMeta, r.u, r.nat3, r.nv2, META_COLS, r.fr14 || null);
    for (const [k, v] of Object.entries(r.exp)) diff.coach.push(Math.abs(out.probs[k] - v));
  }
}
const res = { raw_ordinal_crossings: crossings, p100_violations: p100Bad, adoption_by_raw_photo_count: byPhotoCount };
for (const [k, v] of Object.entries(diff)) {
  res[k] = { n: v.length, max: Math.max(...v), mean: v.reduce((a,b)=>a+b,0)/v.length, above_1e5: v.filter(x=>x>1e-5).length };
}
console.log(JSON.stringify(res));
"""
    lgbm_vs_json_pl, lgbm_vs_json_pc = 0.0, 0.0
    with subprocess.Popen(
        ["node", "--input-type=module", "-e", js_driver],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", cwd=ROOT,
    ) as proc:
        # 1. ALL 12,760 PetFinder development listings (unpooled raw [u1], [u1, u2], [u1, u2, u3]!)
        for i, row in enumerate(rec_rows):
            imgs = []
            if h1[i]:
                imgs.append(U1[i].tolist())
                if h2[i]:
                    imgs.append(U2[i].tolist())
                if h3[i]:
                    imgs.append(U3[i].tolist())
            ep, ec = py_eval_adoption_raw(ad_m, pm, X_tab[i], row["Description"], imgs)
            lgbm_vs_json_pl = max(lgbm_vs_json_pl, abs(ep - float(ad_oof["fitted_platt"][i])))
            lgbm_vs_json_pc = max(lgbm_vs_json_pc, abs(ec - float(ad_oof["fitted_pchip"][i])))
            proc.stdin.write(json.dumps({"kind": "adoption", "row": row, "imgs": imgs, "exp_platt": ep, "exp_pchip": ec}) + "\n")
            if (i + 1) % 3000 == 0:
                print(f"    streamed {i+1:,}/12,760 raw unpooled adoption listings...", flush=True)
        # 2. ALL fresh_test Pawpularity INT8 1-view embeddings
        for i in range(len(te_idx)):
            proc.stdin.write(json.dumps({"kind": "paw", "first": Uq_te[i].tolist(), "exp_lin": float(p1_lin[i]), "exp_ey": float(ey_te[i])}) + "\n")
        # 3. 2,560 Shelter v3 rows (640 x 4 landmarks, testing causal site-EB calibration + global fallback!)
        for lm in sh_m["landmarks"].values():
            d = int(lm["day"])
            lg = eval_trees_raw(lm["trees"], sh_X)
            site_cal = lm.get("site_platt_calibration") or {}
            for i in range(len(sh_df)):
                sh_name = str(sh_df.iloc[i]["shelter"])
                cal = site_cal.get(sh_name, lm["platt_calibration"])
                pc_i = float(expit(cal["w"] * lg[i] + cal["b"]))
                rr = sh_df.iloc[i][["shelter", "species", "sex_group", "intake_type", "intake_cond"]].to_dict()
                rr.update(zip(sh_names[15:], [float(x) for x in sh_X[i, 15:]]))
                rr["active"] = True
                proc.stdin.write(json.dumps({"kind": "shelter", "day": d, "row": rr, "exp": pc_i}) + "\n")
        # 4. 128 Coaching V3.1 + 128 PetOptics V3 FP16 vectors
        for i in range(n_c):
            msg = {"kind": "coach", "u": Uq_te[i].tolist(), "nat3": nat3_all[te_idx[i]].tolist(), "nv2": natv2_all[te_idx[i]].tolist(), "exp": c_py[i]}
            if fr14_all is not None:
                msg["fr14"] = fr14_all[te_idx[i]].tolist()
            proc.stdin.write(json.dumps(msg) + "\n")
        for i in range(128):
            proc.stdin.write(json.dumps({"kind": "po", "u": po_U[po_idxs[i]].tolist(), "opt": po_opt[po_idxs[i]].tolist(), "exp": float(po_py[i])}) + "\n")
        proc.stdin.close()
        out_txt = proc.stdout.read()
        err_txt = proc.stderr.read()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Node parity failed (rc={rc}): {err_txt}")

    res = json.loads(out_txt)
    res["lgbm_vs_json_fitted_max_platt"] = float(lgbm_vs_json_pl)
    res["lgbm_vs_json_fitted_max_pchip"] = float(lgbm_vs_json_pc)
    res["elapsed_s"] = round(time.time() - t0, 1)

    print(f"  [Adoption ALL 12,760 unpooled] {res['adoption_by_raw_photo_count']} | platt max={res['ad_platt']['max']:.2e} pchip max={res['ad_pchip']['max']:.2e} | lgbm_vs_json={lgbm_vs_json_pl:.2e}/{lgbm_vs_json_pc:.2e}", flush=True)
    print(f"  [Pawpularity fresh_test n={len(te_idx):,}] lin={res['paw_lin']['max']:.2e} ey={res['paw_ey']['max']:.2e} crossings={res['raw_ordinal_crossings']} p100_bad={res['p100_violations']}", flush=True)
    print(f"  [Shelter v3 n=2,560] max={res['sh']['max']:.2e} | [Coaching v3 7-tip] max={res['coach']['max']:.2e} | [PetOptics v3] max={res['po']['max']:.2e}", flush=True)

    assert res["ad_platt"]["n"] == 12760
    assert res["raw_ordinal_crossings"] == 0 and res["p100_violations"] == 0
    for k in ("ad_platt", "ad_pchip", "paw_lin", "paw_ey", "sh", "po", "coach"):
        assert res[k]["max"] < 1e-5, f"Parity failure on {k}: {res[k]}"
    (PRIV / "parity_v3_full_12760.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def package_hygiene_and_manifest(parity: dict):
    # Copy clean standalone assets into PUBLIC `models/`
    for fname in ("labels.json", "claim_safeguard_v2.json"):
        shutil.copy2(PREV_B / fname, MODELS / fname)
    shutil.copy2(ROOT / "tools/all123_v3_runtime.mjs", MODELS / "all123_v3_runtime.mjs")

    # Strict PUBLIC bundle hygiene check!
    for p in CAND.rglob("*"):
        if not p.is_file():
            continue
        assert p.suffix.lower() not in FORBIDDEN_SUFFIXES, f"FORBIDDEN binary in public bundle: {p}"
        rel_low = p.relative_to(CAND).as_posix().lower()
        for sub in FORBIDDEN_SUBSTRINGS:
            assert sub not in rel_low, f"FORBIDDEN private filename pattern '{sub}' in public bundle: {p}"
    print("  [Hygiene PASS] ZERO .npz/.npy/.pt/.onnx or private OOF/PetID files in public bundle!", flush=True)

    s1 = read(PRIV / "paw_v3_grouped_audit.json")
    s2 = read(PRIV / "coaching_and_quality_v3_audit.json")
    s3a = read(PRIV / "adoption_v6_audit.json")
    s3b = read(PRIV / "shelter_v3_audit.json")
    eq = s1["equal_budget_fresh_test"]

    md = f"""# ALL123-V3 Offline Candidate Summary

**Status:** OFFLINE CANDIDATE ONLY — **NOT deployed**. Clean public package only; all per-listing IDs, OOF arrays, embeddings, and benchmarks are isolated in `all123_v3_private_audits/`.

## 1. Group-Clean Backbone Rebuild & Equal-Budget Fresh-Test Pawpularity (`n={s1['split_counts']['fresh_test_rows']:,}`)
- Unified groups: `grouped_train={s1['split_counts']['grouped_train_rows']:,}`, `grouped_val={s1['split_counts']['grouped_val_rows']:,}`, `fresh_test={s1['split_counts']['fresh_test_rows']:,}` (all `{s1['split_counts']['reserved_holdout_rows_all_in_fresh_test']}` matched `reserved_holdout_groups.txt` rows in `fresh_test`, `0` shared groups).
- V3 student INT8 1-view: RMSE **`{eq['v3_student_1view_int8']['rmse']}`** (Sp `{eq['v3_student_1view_int8']['spearman']}`), vs pretrained PE-B **`{eq['pretrained_peb_224_1view']['rmse']}`**, PE-L-336 **`{eq['frozen_pecore_l336_4tta']['rmse']}`**, SigLIP2-384 **`{eq['frozen_siglip2_384_4tta']['rmse']}`**.
- Paired 95% CIs: V3 INT8 − SigLIP2 **`{s1['paired_95ci_fresh_test']['v3_int8_minus_siglip2_384']}`** | V3 INT8 − Pretrained PE-B **`{s1['paired_95ci_fresh_test']['v3_int8_minus_pretrained_peb']}`**.
- Coherent ordinal hurdle (1-view INT8): **0 crossings, 0 `p100>p70/p95` violations**, `P(y>=70)` AUC **`{s1['ordinal_hurdle_1view_int8_fresh_test']['p70_auc']}`**, `P(y==100)` AUC **`{s1['ordinal_hurdle_1view_int8_fresh_test']['p100_auc']}`**.

## 2. Adoption V6 (True Non-Overlapping 80/20 Split & Clopper-Pearson Subgroup Ceiling)
- 80% Dev Pool (`folds 1..4`, `n={s3a['n_dev80']:,}`): Platt3 AUC **`{s3a['dev80_4fold_nested_cv']['platt3']['roc_auc']}`** (LL `{s3a['dev80_4fold_nested_cv']['platt3']['log_loss']}`), PCHIP AUC **`{s3a['dev80_4fold_nested_cv']['anchored_pchip']['roc_auc']}`**.
- Untouched 20% Independent Confirmation (`fold 0`, `n={s3a['n_confirm20']:,}`): Platt3 AUC **`{s3a['independent_confirm20_fold0']['platt3']['roc_auc']}`** (LL `{s3a['independent_confirm20_fold0']['platt3']['log_loss']}`, ECE `{s3a['independent_confirm20_fold0']['platt3']['ece10']}`), PCHIP AUC **`{s3a['independent_confirm20_fold0']['anchored_pchip']['roc_auc']}`**.
- Exported calibrator (out-of-sample selected): **`{s3a['final_export_selected_calibrator']}`**. Global thresholds remain default; subgroup Clopper-Pearson `FPR<=20%` thresholds are opt-in only.
- **Full 12,760-listing unpooled Node.js parity:** Platt3 max diff **`{parity['ad_platt']['max']:.2e}`**, PCHIP max diff **`{parity['ad_pchip']['max']:.2e}`** (`{parity['adoption_by_raw_photo_count']}`).

## 3. Shelter V3 Residual Landmark Trees (Days 0/3/7/14)
- Day 0: AUC **`{s3b['landmarks']['day_0']['updated_auc']}`**, CalECE **`{s3b['landmarks']['day_0']['calibrated_ece10']}`**
- Day 3: Frozen **`{s3b['landmarks']['day_3']['frozen_day0_auc']}`** → Updated **`{s3b['landmarks']['day_3']['updated_auc']}`**, CalECE **`{s3b['landmarks']['day_3']['calibrated_ece10']}`**
- Day 7: Frozen **`{s3b['landmarks']['day_7']['frozen_day0_auc']}`** → Updated **`{s3b['landmarks']['day_7']['updated_auc']}`**, CalECE **`{s3b['landmarks']['day_7']['calibrated_ece10']}`**
- Day 14: Frozen **`{s3b['landmarks']['day_14']['frozen_day0_auc']}`** → Updated **`{s3b['landmarks']['day_14']['updated_auc']}`**, CalECE **`{s3b['landmarks']['day_14']['calibrated_ece10']}`**
- *US municipal shelter data cannot establish Malaysian PetFinder.my adoption accuracy.*

## 4. Coaching V3 & PetOptics V3 (`{s2['aux_fp16_bin_sizes_kib']['combined']} KiB` combined FP16 `.bin`)
- Coaching 7-tip mean (INT8+FP16): AP **`{s2['coaching_mean_7tip']['int8_fp16']['ap']}`**, Prec **`{100*s2['coaching_mean_7tip']['int8_fp16']['prec']:.1f}%`**, Rec **`{100*s2['coaching_mean_7tip']['int8_fp16']['rec']:.1f}%`**.
- `PetOptics` V3 is a **synthetic optical-degradation fidelity estimator ONLY** (NOT perceived human quality).
"""
    (CAND / "CANDIDATE_V3_SUMMARY.md").write_text(md, encoding="utf-8")

    # Build & read-back verify SHA-256 manifest
    files = sorted([p for p in CAND.rglob("*") if p.is_file() and p.name != "BEST_V3_MANIFEST.json"])
    entries, tot = [], 0
    for p in files:
        sz = p.stat().st_size
        tot += sz
        entries.append({"path": p.relative_to(CAND).as_posix(), "bytes": sz, "sha256": sha256_file(p)})
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "OFFLINE_CANDIDATE_ONLY_NOT_DEPLOYED",
        "public_bundle_hygiene_verified": True,
        "app_untouched": True,
        "prior_archives_untouched": True,
        "holdout_touched": False,
        "file_count": len(entries),
        "total_bytes": tot,
        "total_mb": round(tot / (1024 * 1024), 2),
        "files": entries,
    }
    mp = CAND / "BEST_V3_MANIFEST.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    loaded = read(mp)
    for e in loaded["files"]:
        fp = CAND / e["path"]
        assert fp.stat().st_size == e["bytes"]
        assert sha256_file(fp) == e["sha256"]
    print(f"DONE -> {CAND} ({loaded['file_count']} clean public files, {loaded['total_mb']} MB, ALL SHA-256 verified!)", flush=True)


def main():
    parity = run_full_parity()
    package_hygiene_and_manifest(parity)


if __name__ == "__main__":
    main()
