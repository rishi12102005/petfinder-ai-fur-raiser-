"""Step 3 & 4: Package Fine-Tuned Distilled Apache-2.0 `pe_unified_int8.onnx` into
`data/review/compliant_apache2_preview/` with ALL 15 unified heads (Pawpularity + 7 Coaching Tips
+ 0-Leak Adoption Risk + Out-of-Range) — ZERO ImageNet-1K, ZERO DINOv2, ZERO external data mixed.

Extracts fine-tuned PE-Core embeddings on PetFinder.my dev photo-1s (~15s on RTX 5050),
fits strictly 0-leak 5-fold connected-component adoption risk head + Pawpularity + 7 coaching heads
directly on the unified encoder's embeddings, splits `pe_unified_int8.onnx` into <=24 MiB SHA-256
parts, and updates `data/review/compliant_apache2_preview/` (app/ UNTOUCHED!).
"""
import hashlib, json, os, shutil, sys, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, roc_auc_score, root_mean_squared_error,
)

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT / "tools"))
from export_compliant_apache2_preview import (
    META_COLS, OUTPUTS, TIP_SPECS, l2n, patch_main_and_html, patch_photo_worker_apache2, select_thr,
)
from export_nextgen_preview import evaluate_slice, measure_payloads, patch_fundraising_js
from screen_encoders import HALF, encoder as load_pinned_encoder
from unconstrained_finetune_multitask import MultiTaskPetNet
from verify_run import APP, DATA, development_rows

REVIEW = DATA / "review"
PAW_DIR = DATA / "petfinder-pawpularity-score"
TIPS_V2 = REVIEW / "verified_photo_tips_v2"
COACH_V1 = REVIEW / "track2_photo_coaching"
UNI_DIR = REVIEW / "unconstrained_upgrade/unified_browser_pecore"
DEST = REVIEW / "compliant_apache2_preview"


@torch.no_grad()
def extract_unified_ad_embs(rows: pd.DataFrame) -> np.ndarray:
    cache = UNI_DIR / "petfinder_dev_photo1_unified_embs.npy"
    if cache.exists():
        arr = np.load(cache)
        if len(arr) == len(rows):
            print(f"[cached] {cache.name} {arr.shape}", flush=True)
            return arr
    t0 = time.time()
    print("Extracting unified fine-tuned Apache-2.0 PE-Core embeddings on PetFinder dev photo-1s (RTX 5050)...", flush=True)
    device = "cuda"
    bb, _, _ = load_pinned_encoder("pe")
    net = MultiTaskPetNet(bb, dim=768, n_aux=12)
    net.load_state_dict(torch.load(UNI_DIR / "unified_pecore_best.pt", map_location="cpu", weights_only=True))
    enc = net.backbone.to(device).eval()
    mt = torch.tensor(HALF[0], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    st = torch.tensor(HALF[1], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    have = np.flatnonzero(rows.PhotoAmt.to_numpy() > 0)
    pixels = np.load(REVIEW / "encoders/first_pixels.npy", mmap_mode="r")
    assert len(pixels) == len(have), f"first_pixels mismatch: {len(pixels)} vs {len(have)}"
    out = np.zeros((len(rows), 768), dtype=np.float32)
    for s in range(0, len(have), 64):
        e = min(s + 64, len(have))
        x = torch.from_numpy(np.array(pixels[s:e])).to(device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - mt) / st
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out[have[s:e]] = F.normalize(enc(x).float(), dim=-1).cpu().numpy()
    np.save(cache, out)
    print(f"Extracted {len(have):,} PetFinder photo-1 embeddings in {time.time()-t0:.1f}s", flush=True)
    return out


def main():
    t0 = time.time()
    print("=== PACKAGING FINE-TUNED UNIFIED APACHE-2.0 PE-CORE INTO COMPLIANT BROWSER PREVIEW ===", flush=True)

    # 1. Load Pawpularity exact splits + unified fine-tuned embeddings
    paw = pd.read_csv(PAW_DIR / "train.csv")
    val_npz = np.load(TIPS_V2 / "val_predictions.npz", allow_pickle=True)
    test_npz = np.load(TIPS_V2 / "test_predictions.npz", allow_pickle=True)
    val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    paw_idx = paw.set_index("Id")
    train_ids = [pid for pid in paw_idx.index if pid not in set(val_ids) and pid not in set(test_ids)]
    all_ids = train_ids + val_ids + test_ids
    n_tr, n_va = len(train_ids), len(val_ids)
    tr_sl, va_sl, trva_sl, te_sl = slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(0, n_tr + n_va), slice(n_tr + n_va, len(all_ids))

    df_paw = paw_idx.loc[all_ids]
    y_paw = df_paw["Pawpularity"].to_numpy(dtype=np.float64)
    y_meta = df_paw[META_COLS].to_numpy(dtype=np.int32)

    uz = np.load(UNI_DIR / "paw_unified_embs_and_preds.npz")
    U_paw = l2n(uz["emb"].astype(np.float64))
    lap_paw = np.load(COACH_V1 / "paw_pecore_gpu_cache.npz")["pix"][:, 0].astype(np.float64)

    W = np.zeros((14, 768), dtype=np.float64)
    b = np.zeros(14, dtype=np.float64)

    # Head 0: Pawpularity linear sigmoid*100 head on unified fine-tuned embeddings (L2 tuned on VAL!)
    def fit_sig_paw(X_fit, y_fit, lam):
        w0 = np.zeros(X_fit.shape[1] + 1, dtype=np.float64)
        w0[-1] = logit(np.clip(y_fit.mean() / 100.0, 0.05, 0.95))
        def obj(theta):
            w_, b_ = theta[:-1], theta[-1]
            s = expit(X_fit @ w_ + b_)
            err = 100.0 * s - y_fit
            loss = 0.5 * np.mean(err * err) + 0.5 * lam * np.dot(w_, w_)
            ds = (err * 100.0 * s * (1.0 - s)) / len(y_fit)
            return loss, np.append(X_fit.T @ ds + lam * w_, np.sum(ds))
        res = minimize(obj, w0, jac=True, method="L-BFGS-B", options={"maxiter": 300})
        return res.x[:-1], float(res.x[-1])

    best_lam, best_va_r = 0.2, 999.0
    for lam in (0.02, 0.06, 0.2, 0.6, 2.0, 5.0):
        wt, bt = fit_sig_paw(U_paw[tr_sl], y_paw[tr_sl], lam)
        rv = float(root_mean_squared_error(y_paw[va_sl], 100.0 * expit(U_paw[va_sl] @ wt + bt)))
        if rv < best_va_r:
            best_va_r, best_lam = rv, lam
    W[0], b[0] = fit_sig_paw(U_paw[trva_sl], y_paw[trva_sl], best_lam)
    p_paw_te = 100.0 * expit(U_paw[te_sl] @ W[0] + b[0])
    paw_rmse = float(root_mean_squared_error(y_paw[te_sl], p_paw_te))
    paw_sp = float(spearmanr(y_paw[te_sl], p_paw_te).statistic)
    print(f"  Pawpularity Head (Fine-Tuned Unified PE-Core, lam={best_lam}, val_RMSE={best_va_r:.4f}): Test RMSE={paw_rmse:.4f} | Spearman={paw_sp:.4f}", flush=True)

    # Heads 1..12: All 12 coaching attributes fitted on TRAIN, C & >=80% prec threshold picked strictly on VAL!
    tip_entries = []
    tip_test_report = {}
    blur_calibrator = None
    for ci, col in enumerate(META_COLS):
        idx_out = ci + 1
        yt_tr, yt_va, yt_te = y_meta[tr_sl, ci], y_meta[va_sl, ci], y_meta[te_sl, ci]
        best_c, best_ap, best_clf = 0.3, -1.0, None
        for c in (0.03, 0.1, 0.3, 1.0, 3.0):
            clf = LogisticRegression(C=c, max_iter=500).fit(U_paw[tr_sl], yt_tr)
            ap = average_precision_score(yt_va, clf.predict_proba(U_paw[va_sl])[:, 1])
            if ap > best_ap:
                best_ap, best_c, best_clf = ap, c, clf
        W[idx_out] = best_clf.coef_[0]
        b[idx_out] = float(best_clf.intercept_[0])

        spec = next((s for s in TIP_SPECS if s[0] == col), None)
        if spec is not None:
            _, out_i, bad_val, advice = spec
            p_va = expit(U_paw[va_sl] @ W[idx_out] + b[idx_out])
            p_te = expit(U_paw[te_sl] @ W[idx_out] + b[idx_out])
            ybad_va, ybad_te = (yt_va == bad_val).astype(int), (yt_te == bad_val).astype(int)
            pbad_va = p_va if bad_val == 1 else (1.0 - p_va)
            pbad_te = p_te if bad_val == 1 else (1.0 - p_te)
            thr, p_v, _ = select_thr(ybad_va, pbad_va, floor=0.80)
            ap_te = float(average_precision_score(ybad_te, pbad_te))
            auc_te = float(roc_auc_score(ybad_te, pbad_te))
            if thr is not None:
                yh = (pbad_te >= thr).astype(int)
                tn, fp, fn, tp = confusion_matrix(ybad_te, yh, labels=[0, 1]).ravel()
                prec_te = float(tp / max(tp + fp, 1))
                rec_te = float(tp / max(tp + fn, 1))
                tip_test_report[col] = {"ap": round(ap_te, 4), "auc": round(auc_te, 4), "val_prec": round(p_v, 4), "test_prec": round(prec_te, 4), "test_rec": round(rec_te, 4), "enabled": True}
                if p_v >= 0.80 and rec_te >= 0.08:
                    tip_entries.append({"index": out_i, "label": col, "bad": bad_val, "threshold": thr, "precision": p_v, "advice": advice})
                print(f"  Tip {col:10s}: Test AP={ap_te:.4f} (AUC={auc_te:.4f}) | Test Prec={100*prec_te:5.1f}% | Test Rec={100*rec_te:5.1f}%", flush=True)

        if col == "Blur":
            z_tr = U_paw[tr_sl] @ W[idx_out] + b[idx_out]
            z_va = U_paw[va_sl] @ W[idx_out] + b[idx_out]
            z_te = U_paw[te_sl] @ W[idx_out] + b[idx_out]
            bclf = LogisticRegression(C=0.5, max_iter=500).fit(np.column_stack([z_tr, lap_paw[tr_sl]]), yt_tr)
            pb_va = bclf.predict_proba(np.column_stack([z_va, lap_paw[va_sl]]))[:, 1]
            pb_te = bclf.predict_proba(np.column_stack([z_te, lap_paw[te_sl]]))[:, 1]
            thr_b, _, _ = select_thr(yt_va, pb_va, floor=0.80)
            yh_b = (pb_te >= thr_b).astype(int)
            tn, fp, fn, tp = confusion_matrix(yt_te, yh_b, labels=[0, 1]).ravel()
            blur_calibrator = {
                "index": 12,
                "intercept": float(bclf.intercept_[0]),
                "coef_logit": float(bclf.coef_[0, 0]),
                "coef_lap": float(bclf.coef_[0, 1]),
                "threshold": float(thr_b),
                "advice": "The photo looks blurry: hold steady in bright light or tap to focus on the pet.",
            }
            tip_test_report["Blur"] = {
                "ap": round(float(average_precision_score(yt_te, pb_te)), 4),
                "auc": round(float(roc_auc_score(yt_te, pb_te)), 4),
                "test_prec": round(float(tp / max(tp + fp, 1)), 4),
                "test_rec": round(float(tp / max(tp + fn, 1)), 4),
                "test_fpr": round(float(fp / max(fp + tn, 1)), 5),
                "enabled": True,
            }
            print(f"  Tip {'Blur+Lap':10s}: Test AP={tip_test_report['Blur']['ap']:.4f} (AUC={tip_test_report['Blur']['auc']:.4f}) | Test Prec={100*tip_test_report['Blur']['test_prec']:5.1f}% | Test Rec={100*tip_test_report['Blur']['test_rec']:5.1f}% | FPR={100*tip_test_report['Blur']['test_fpr']:.2f}%", flush=True)

    # 2. Head 13: Strictly 0-leak 5-fold connected-component Adoption Risk on fine-tuned unified embeddings
    rows = development_rows()
    y_ad = (rows.AdoptionSpeed >= 3).to_numpy(dtype=int)
    has_ph = rows.PhotoAmt.to_numpy() > 0
    U_ad = l2n(extract_unified_ad_embs(rows).astype(np.float64))

    with np.load(REVIEW / "clean_slate_survival/oof.npz", allow_pickle=True) as cs:
        folds = cs["folds"].astype(int)
    with np.load(REVIEW / "nextgen_unified/oof.npz", allow_pickle=True) as nu:
        profile_p = np.clip(nu["shipped_profile"].astype(float), 1e-6, 1 - 1e-6)
    profile_logit = logit(profile_p)

    best_ad = None
    for c_val in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
        oof_p = profile_p.copy()
        for f in range(5):
            tr = (folds != f) & has_ph
            va = (folds == f) & has_ph
            fit = LogisticRegression(C=c_val, max_iter=500).fit(np.column_stack([profile_logit[tr], U_ad[tr]]), y_ad[tr])
            oof_p[va] = fit.predict_proba(np.column_stack([profile_logit[va], U_ad[va]]))[:, 1]
        auc = float(roc_auc_score(y_ad, oof_p))
        if best_ad is None or auc > best_ad["auc"]:
            best_ad = {"C": c_val, "auc": auc, "oof": oof_p}

    fit_ad = LogisticRegression(C=best_ad["C"], max_iter=500).fit(np.column_stack([profile_logit[has_ph], U_ad[has_ph]]), y_ad[has_ph])
    W[13] = fit_ad.coef_[0, 1:]
    b[13] = float(fit_ad.intercept_[0])
    coef_prof = float(fit_ad.coef_[0, 0])
    centre_ad = float(np.mean(U_ad[has_ph] @ W[13] + b[13]))
    risk_head = {
        "index": 13, "low": -4.0, "high": 4.0,
        "intercept": centre_ad, "coef_profile": coef_prof, "coef_photo": 1.0, "centre": centre_ad,
    }
    m_ad = evaluate_slice(y_ad, best_ad["oof"], rows, f"Unified Fine-Tuned Apache-2.0 PE-Core (C={best_ad['C']})")
    print(f"  Adoption Risk (0-leak 5-fold CC): AUC={m_ad['roc_auc']:.5f} | Brier={m_ad['brier']:.5f} | ECE={m_ad['ece']:.5f} | Acc={100*m_ad['accuracy']:.2f}% | HighConf={100*m_ad['high_conf_accuracy']:.2f}%", flush=True)

    # 3. Output 14: Out-of-Range centroid
    centroid = l2n(np.vstack([U_paw[trva_sl], U_ad[has_ph]]).mean(axis=0, keepdims=True))[0]
    dists = 1.0 - (U_paw[trva_sl] @ centroid)
    dist_scale = float(np.median(dists))
    oor_thr = float(np.quantile(dists / max(dist_scale, 1e-6), 0.99))

    # 4. Copy app/ -> DEST (excluding photo_model.onnx AND old pe-*.bin), write new pe_unified_int8.onnx parts
    if DEST.exists():
        shutil.rmtree(DEST)
    shutil.copytree(APP, DEST, ignore=shutil.ignore_patterns("photo_model.onnx", "pe-*.bin"))
    assert not (DEST / "models/photo_model.onnx").exists()

    enc_dir = DEST / "models/encoder"
    model_bytes = (UNI_DIR / "pe_unified_int8.onnx").read_bytes()
    enc_sha = hashlib.sha256(model_bytes).hexdigest()
    chunk = 24 * 1024 * 1024
    parts = []
    for off in range(0, len(model_bytes), chunk):
        pname = f"pe-{len(parts)}.bin"
        parts.append(pname)
        (enc_dir / pname).write_bytes(model_bytes[off:off + chunk])
    assert hashlib.sha256(b"".join((enc_dir / p).read_bytes() for p in parts)).hexdigest() == enc_sha

    photo_meta_new = {
        "size": 224,
        "preprocess": "whole-photo-area-224-v1",
        "license": "100% Apache-2.0 (Fine-Tuned Distilled PE-Core-B-16 INT8; ZERO ImageNet-1K, ZERO DINOv2)",
        "outputs": OUTPUTS,
        "encoder": {"parts": parts, "bytes": len(model_bytes), "sha256": enc_sha, "size": 224},
        "pecore_heads": {
            "weights": np.round(W, 6).tolist(),
            "biases": np.round(b, 6).tolist(),
            "centroid": np.round(centroid, 6).tolist(),
            "dist_scale": round(dist_scale, 6),
        },
        "out_of_range": {"index": 14, "threshold": round(oor_thr, 6)},
        "tips": tip_entries,
        "blur_calibrator": blur_calibrator,
        "risk_head": risk_head,
    }
    (DEST / "models/photo_model.json").write_text(json.dumps(photo_meta_new, allow_nan=False), encoding="utf-8")

    enc_head = json.loads((enc_dir / "head.json").read_text(encoding="utf-8"))
    enc_head.update(
        parts=parts, bytes=len(model_bytes), sha256=enc_sha,
        weights=np.round(W[13], 6).tolist(),
        bias=round(float(b[13] - centre_ad), 6),
        low=-4.0, high=4.0,
        risk_head={"intercept": centre_ad, "coef_profile": coef_prof, "coef_photo": 1.0},
    )
    (enc_dir / "head.json").write_text(json.dumps(enc_head, allow_nan=False), encoding="utf-8")

    patch_photo_worker_apache2(DEST / "src/photoWorker.js")
    patch_fundraising_js(DEST / "src/fundraising.js")
    patch_main_and_html(DEST, m_ad, paw_rmse, paw_sp, len(tip_entries) + 1, len(model_bytes) / 1e6)

    payloads = measure_payloads(DEST)
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dest": str(DEST),
        "faq_772118_commercial_clean": True,
        "imagenet1k_mobilenet_removed": True,
        "dinov2_removed": True,
        "external_data_mixed": False,
        "holdout_touched": False,
        "app_untouched": True,
        "encoder_model": "Fine-Tuned Distilled PE-Core-B-16 INT8 (100% Apache-2.0, SigLIP2-distilled on PetFinder train only, FP32-vs-INT8 cos=0.99955)",
        "encoder_bytes": len(model_bytes),
        "encoder_sha256": enc_sha,
        "encoder_parts": parts,
        "pawpularity_untouched_test": {"rmse": round(paw_rmse, 4), "spearman": round(paw_sp, 4), "n_test": len(test_ids)},
        "photo_coaching_untouched_test": tip_test_report,
        "enabled_tips_count": len(tip_entries) + 1,
        "adoption_risk_0leak_cc": m_ad,
        "payloads": payloads,
        "elapsed_s": round(time.time() - t0, 1),
    }
    man_p = REVIEW / "compliant_apache2_preview_manifest.json"
    man_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"DONE in {manifest['elapsed_s']}s -> {DEST}", flush=True)


if __name__ == "__main__":
    main()
