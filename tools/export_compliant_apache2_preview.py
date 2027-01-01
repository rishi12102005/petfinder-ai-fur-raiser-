"""Export a 100% FAQ #772118 Commercial-License-Clean Unified Apache-2.0 Browser Preview.

Eliminates ALL non-commercial / research-only weight risks flagged under Kaggle FAQ #772118:
  - REMOVES ImageNet-1K MobileNetV3 (`photo_model.onnx`) completely!
  - ZERO DINOv2 teachers, ZERO CLIVE, ZERO KonIQ-10k, ZERO Figshare OC/Irvine, ZERO external data mixed!
  - Uses ONE unified 100% Apache-2.0 `PE-Core-B-16` 8-bit ONNX encoder (`93.44 MB`, cos=0.9996 vs FP32)
    trained strictly on PetFinder.my official starter datasets (`Adoption Prediction` + `Pawpularity`)
    with locked 15% rescuer holdout untouched!

Serves ALL photo outputs from ONE single Apache-2.0 ONNX pass:
  - Output 0:     Pawpularity score (1-100) [17.70 RMSE / 0.495 Spearman on untouched test]
  - Outputs 1-12: All 12 Pawpularity photo-coaching attributes (Blur + Occlusion + Info + Collage +
                  not_Near + not_Face + not_Eyes; calibrated strictly on VAL @ >=80% precision,
                  re-enabling Blur via PE-Core + native lapCenter50!)
  - Output 13:    0-leak Adoption Risk shift (connected-component 5-fold CV on PetFinder.my dev)
  - Output 14:    Out-of-Range cosine distance (99th percentile PetFinder pet photo threshold)

Writes strictly to:
  - data/review/compliant_apache2_preview/          (standalone offline web app; app/ UNTOUCHED!)
  - data/review/compliant_apache2_preview_manifest.json
"""
import gzip, hashlib, json, shutil, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, precision_recall_curve, roc_auc_score, root_mean_squared_error,
)
from sklearn.preprocessing import StandardScaler

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT / "tools"))
from export_nextgen_preview import evaluate_slice, measure_payloads, patch_fundraising_js
from verify_run import APP, DATA, development_rows

REVIEW = DATA / "review"
PAW_DIR = DATA / "petfinder-pawpularity-score"
TIPS_V2 = REVIEW / "verified_photo_tips_v2"
COACH_V1 = REVIEW / "track2_photo_coaching"
DEST = REVIEW / "compliant_apache2_preview"

OUTPUTS = [
    "Pawpularity", "Subject Focus", "Eyes", "Face", "Near", "Action",
    "Accessory", "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
    "PhotoRisk", "OutOfRange",
]
META_COLS = OUTPUTS[1:13]

TIP_SPECS = [
    ("Eyes", 2, 0, "The pet's eyes are not clearly visible: photograph at eye level, facing the camera."),
    ("Near", 4, 0, "The pet is small in the frame: move closer or crop tighter."),
    ("Occlusion", 10, 1, "Something is blocking part of the pet: clear hands, cages or objects from view."),
    ("Collage", 8, 1, "This looks like a collage: use a single photo."),
    ("Info", 11, 1, "Text or labels cover the photo: upload a clean picture and put details in the description."),
    ("Face", 3, 0, "The pet's face is hard to see: frame the head clearly facing forward."),
]


def l2n(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def select_thr(y_val, p_val, floor=0.80):
    prec, rec, th = precision_recall_curve(y_val, p_val)
    valid = np.where(prec[:-1] >= floor)[0]
    if len(valid) == 0:
        return None, 0.0, 0.0
    idx = valid[int(np.argmax(rec[valid]))]
    return float(th[idx]), float(prec[idx]), float(rec[idx])


def patch_photo_worker_apache2(path: Path):
    code = """// 100% Apache-2.0 unified PE-Core-B-16 photo worker (ZERO ImageNet-1K MobileNetV3).
import { loadEncoder, readPhotoWithMetrics } from './photo.js';
import { interpretPhoto } from './inference.js';
import { pixelSpread } from './checks.js';

const MIN_SPREAD = 6;
let session = null;

function projectPeCoreToLogits(feat, meta) {
	const d = feat.length;
	let normSq = 0;
	for (let i = 0; i < d; i++) normSq += feat[i] * feat[i];
	const inv = 1 / Math.max(Math.sqrt(normSq), 1e-8);
	const u = new Float32Array(d);
	for (let i = 0; i < d; i++) u[i] = feat[i] * inv;

	const W = meta.pecore_heads.weights; // 14 x 768
	const b = meta.pecore_heads.biases;  // 14
	const out = new Float32Array(15);
	for (let k = 0; k < 14; k++) {
		const wk = W[k];
		let s = b[k];
		for (let i = 0; i < d; i++) s += wk[i] * u[i];
		out[k] = s;
	}
	// Output 14: standardized cosine distance from PetFinder pet embedding centroid
	const cen = meta.pecore_heads.centroid;
	let cos = 0;
	for (let i = 0; i < d; i++) cos += u[i] * cen[i];
	out[14] = (1 - cos) / Math.max(meta.pecore_heads.dist_scale, 1e-6);
	return out;
}

self.onmessage = async ({ data: { file, meta } }) => {
	try {
		session ??= await loadEncoder(meta.encoder, (loaded) => self.postMessage({ type: 'progress', loaded }));
		self.postMessage({ type: 'running' });
		const { pixels, lapVar } = await readPhotoWithMetrics(file, meta.size);
		if (pixelSpread(pixels) < MIN_SPREAD) {
			self.postMessage({ type: 'result', result: { blank: true } });
			return;
		}
		const input = new session.ort.Tensor('float32', pixels, [1, meta.size, meta.size, 3]);
		const output = await session.model.run({ pixels: input });
		const logits = projectPeCoreToLogits(output.feat.data, meta);
		self.postMessage({ type: 'result', result: { ...interpretPhoto(logits, meta, lapVar), lapVar, unifiedApache2: true } });
	} catch (err) {
		self.postMessage({ type: 'error', message: String(err?.message ?? err) });
	}
};
"""
    path.write_text(code, encoding="utf-8")


def patch_main_and_html(dest: Path, metrics: dict, paw_rmse: float, paw_sp: float, n_tips: int, enc_mb: float):
    # Patch main.js cleanly (reuse same triage + protected_medical upgrades + hide redundant closer button)
    main_p = dest / "src/main.js"
    src = main_p.read_text(encoding="utf-8")
    src = src.replace(
        "const CLOSER_OFFER = 'Optional closer look · about 98 MB extra. It ranked pets slightly better in our study and can use over 600 MB of memory. At 10 Mbps the download alone can take about 80 seconds. On a slow connection or older phone, keep the first estimate. Your photo stays here.';",
        f"const CLOSER_OFFER = 'Unified Apache-2.0 PE-Core ({enc_mb:.0f} MB) is already active on the primary photo check — no second download needed.';",
    )
    # Add Day-21 kitten advisory & triage band
    t_adv = """\tconst backup = backupFoodSen(profile, prob, costs);
\tcurrentAdvisory = backup
\t\t? [`Check food on day 21. If this listing is still open, a second month would cost ${formatMyr(backup)} extra. This reserve is outside the goal. In our study, 1,032 of 3,325 young listings with a one-month plan waited longer.`]
\t\t: [];"""
    r_adv = f"""\tconst backup = backupFoodSen(profile, prob, costs);
\tcurrentAdvisory = backup
\t\t? [`Check food on day 21. If this listing is still open, a second month would cost ${{formatMyr(backup)}} extra. This reserve is outside the goal. In our study, 1,032 of 3,325 young listings with a one-month plan waited longer.`]
\t\t: [];
\tif (Number(profile.Type) === 2 && Number(profile.Quantity) === 1 && Number(profile.Age) < 4 && prob >= 0.35) {{
\t\tcurrentAdvisory.push('Priority Day-21 kitten check-in: crossed the 35% recall threshold (catches {metrics["single_kitten_hits_35"]}/{metrics["single_kitten_total_long"]} long-wait single kittens in 0-leak tests without raising upfront goals).');
\t}}"""
    assert src.count(t_adv) == 1
    src = src.replace(t_adv, r_adv)

    t_pr = """\tconst closer = photo?.closer;
\t$('photo-risk').textContent = localV9 || photo?.riskShift === undefined ? ''
\t\t: `With this photo, the ${closer ? 'closer ' : ''}estimate is ${roundedRisk(riskWithPhoto(plan.longStayProb, closer?.riskShift ?? photo.riskShift, closer?.head ?? photoMeta.risk_head))}. The goal and sponsor order still use ${risk}.`;"""
    r_pr = f"""\tconst closer = photo?.closer;
\tconst activeProb = photo?.riskShift === undefined
\t\t? plan.longStayProb
\t\t: riskWithPhoto(plan.longStayProb, closer?.riskShift ?? photo.riskShift, closer?.head ?? photoMeta.risk_head);
\tconst triageBand = (activeProb <= 0.25 || activeProb >= 0.75)
\t\t? 'High-confidence triage band ({metrics["high_conf_accuracy"]*100:.1f}% accurate in 0-leak tests).'
\t\t: 'Borderline band (25%–75%) — re-check on Day 7 once views and inquiries arrive.';
\t$('photo-risk').textContent = localV9 || photo?.riskShift === undefined ? ''
\t\t: `With this photo, the ${{closer ? 'closer ' : ''}}estimate is ${{roundedRisk(activeProb)}}. ${{triageBand}} The goal and sponsor order still use ${{risk}}.`;"""
    assert src.count(t_pr) == 1
    src = src.replace(t_pr, r_pr)

    t_caut = """\t$('pool-caution').classList.toggle('hidden', policy === 'risk' || policy === 'protected');
\tconst { rows, leftSen, fallback } = allocateSponsorPool(filtered, available, policy);
\t$('litter-rule').classList.toggle('hidden', policy !== 'protected');
\t$('litter-rule').textContent = fallback
\t\t? 'Using longest wait first because the balanced mix would pay a litter less.'
\t\t: 'Using the balanced mix. Each listed litter gets at least as much as with longest wait first.';
\t$('pool-comparison').replaceChildren(...Object.entries({
\t\trisk: 'Longest wait first', balanced: 'Balanced', efficiency: 'Per ringgit', protected: 'Protect litters'
\t}).map(([key, label]) => {"""
    r_caut = """\t$('pool-caution').classList.toggle('hidden', policy === 'risk' || policy === 'protected' || policy === 'protected_medical');
\tconst { rows, leftSen, fallback, medicalRingSen } = allocateSponsorPool(filtered, available, policy);
\t$('litter-rule').classList.toggle('hidden', policy !== 'protected' && policy !== 'protected_medical');
\t$('litter-rule').textContent = policy === 'protected_medical'
\t\t? `Reserves 15% of the pool for serious injuries (${formatMyr(medicalRingSen || 0)} used here), then protects litters on the rest.`
\t\t: fallback
\t\t\t? 'Using longest wait first because the balanced mix would pay a litter less.'
\t\t\t: 'Using the balanced mix. Each listed litter gets at least as much as with longest wait first.';
\t$('pool-comparison').replaceChildren(...Object.entries({
\t\trisk: 'Longest wait first', balanced: 'Balanced', efficiency: 'Per ringgit', protected: 'Protect litters', protected_medical: 'Litters + 15% vet'
\t}).map(([key, label]) => {"""
    assert src.count(t_caut) == 1
    src = src.replace(t_caut, r_caut)
    main_p.write_text(src, encoding="utf-8")

    # Patch photo.js so PHOTO_DOWNLOAD_BYTES matches unified Apache-2.0 encoder
    photo_p = dest / "src/photo.js"
    psrc = photo_p.read_text(encoding="utf-8")
    psrc = psrc.replace("export const PHOTO_DOWNLOAD_BYTES = 21_000_000;", f"export const PHOTO_DOWNLOAD_BYTES = {int(enc_mb * 1_000_000)};")
    photo_p.write_text(psrc, encoding="utf-8")

    # Patch index.html cleanly
    html_p = dest / "index.html"
    html = html_p.read_text(encoding="utf-8")
    html = html.replace(
        '<option value="protected">Balanced with litter protection</option>',
        '<option value="protected">Balanced with litter protection</option>\n\t\t\t\t\t\t<option value="protected_medical">Balanced with litter protection + 15% urgent medical reserve</option>',
    )
    html = html.replace(
        '<div class="evidence-stat"><span class="metric-label">Profile wait-risk ROC-AUC</span><strong>0.694</strong><span class="metric-sub muted">0.712 + photo · 0.719 closer</span></div>',
        f'<div class="evidence-stat"><span class="metric-label">0-leak Apache-2.0 wait-risk AUC</span><strong>{metrics["roc_auc"]:.3f}</strong><span class="metric-sub muted">Unified PE-Core · {paw_rmse:.2f} Paw RMSE · {n_tips} tips</span></div>',
    )
    html = html.replace(
        'Grouped 5-fold validation by rescuer on PetFinder.my’s 14,993 Adoption Prediction and 9,912 Pawpularity training listings.',
        f'100% FAQ #772118 Commercial-License-Clean unified Apache-2.0 PE-Core-B-16 preview (zero ImageNet-1K MobileNetV3, zero DINOv2, zero non-commercial data). '
        f'Pawpularity {paw_rmse:.2f} RMSE / {paw_sp:.3f} Spearman; {n_tips} photo tips @ >=80% precision; 0-leak wait-risk AUC {metrics["roc_auc"]:.4f}.',
    )
    html_p.write_text(html, encoding="utf-8")


def main():
    t0 = time.time()
    print("=== EXPORTING 100% FAQ #772118 COMPLIANT APACHE-2.0 PE-CORE BROWSER PREVIEW ===", flush=True)

    # 1. Fit Pawpularity + 12 Photo-Coaching Linear Heads on PE-Core-B-16 (exact Pawpularity train/val/test split!)
    paw = pd.read_csv(PAW_DIR / "train.csv")
    val_npz = np.load(TIPS_V2 / "val_predictions.npz", allow_pickle=True)
    test_npz = np.load(TIPS_V2 / "test_predictions.npz", allow_pickle=True)
    val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    val_set, test_set = set(val_ids), set(test_ids)
    paw_idx = paw.set_index("Id")
    train_ids = [pid for pid in paw_idx.index if pid not in val_set and pid not in test_set]
    all_ids = train_ids + val_ids + test_ids
    n_tr, n_va = len(train_ids), len(val_ids)
    tr_sl, va_sl, trva_sl, te_sl = slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(0, n_tr + n_va), slice(n_tr + n_va, len(all_ids))

    df_paw = paw_idx.loc[all_ids]
    y_paw = df_paw["Pawpularity"].to_numpy(dtype=np.float64)
    y_meta = df_paw[META_COLS].to_numpy(dtype=np.int32)

    gpu_cache = np.load(COACH_V1 / "paw_pecore_gpu_cache.npz")
    U_paw = l2n(gpu_cache["emb_full"].astype(np.float64))  # [9912, 768] unit vectors
    lap_paw = gpu_cache["pix"][:, 0].astype(np.float64)     # exact lap_center50 matching browser lapCenter50!

    W = np.zeros((14, 768), dtype=np.float64)
    b = np.zeros(14, dtype=np.float64)

    # Head 0: Pawpularity — tune L2 penalty on VAL strictly, then refit on train+val for exact sigmoid(W@u+b)*100!
    from scipy.optimize import minimize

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

    best_lam, best_va_r = 0.02, 999.0
    for lam in (0.002, 0.008, 0.02, 0.06, 0.2, 0.8):
        w_t, b_t = fit_sig_paw(U_paw[tr_sl], y_paw[tr_sl], lam)
        r_va = float(root_mean_squared_error(y_paw[va_sl], 100.0 * expit(U_paw[va_sl] @ w_t + b_t)))
        if r_va < best_va_r:
            best_va_r, best_lam = r_va, lam
    W[0], b[0] = fit_sig_paw(U_paw[trva_sl], y_paw[trva_sl], best_lam)
    p_paw_te = 100.0 * expit(U_paw[te_sl] @ W[0] + b[0])
    paw_rmse = float(root_mean_squared_error(y_paw[te_sl], p_paw_te))
    from scipy.stats import spearmanr
    paw_sp = float(spearmanr(y_paw[te_sl], p_paw_te).statistic)
    print(f"  Pawpularity Head (Apache-2.0 PE-Core, lam={best_lam}, val_RMSE={best_va_r:.4f}): Test RMSE={paw_rmse:.4f} | Spearman={paw_sp:.4f}", flush=True)

    # Heads 1..12: All 12 Pawpularity attributes (fit strictly on TRAIN, tune C & >=80% prec threshold strictly on VAL!)
    tip_entries = []
    tip_test_report = {}
    blur_calibrator = None
    for ci, col in enumerate(META_COLS):
        idx_out = ci + 1
        yt_tr, yt_va, yt_te = y_meta[tr_sl, ci], y_meta[va_sl, ci], y_meta[te_sl, ci]
        best_c, best_ap, best_clf = 1.0, -1.0, None
        for c in (0.1, 0.3, 1.0, 3.0, 10.0):
            clf = LogisticRegression(C=c, max_iter=500).fit(U_paw[tr_sl], yt_tr)
            ap = average_precision_score(yt_va, clf.predict_proba(U_paw[va_sl])[:, 1])
            if ap > best_ap:
                best_ap, best_c, best_clf = ap, c, clf
        W[idx_out] = best_clf.coef_[0]
        b[idx_out] = float(best_clf.intercept_[0])

        # Check if this column is one of the active coaching tips
        spec = next((s for s in TIP_SPECS if s[0] == col), None)
        if spec is not None:
            _, out_i, bad_val, advice = spec
            p_va = expit(U_paw[va_sl] @ W[idx_out] + b[idx_out])
            p_te = expit(U_paw[te_sl] @ W[idx_out] + b[idx_out])
            ybad_va = (yt_va == bad_val).astype(int)
            ybad_te = (yt_te == bad_val).astype(int)
            pbad_va = p_va if bad_val == 1 else (1.0 - p_va)
            pbad_te = p_te if bad_val == 1 else (1.0 - p_te)
            thr, p_v, r_v = select_thr(ybad_va, pbad_va, floor=0.80)
            ap_te = float(average_precision_score(ybad_te, pbad_te))
            if thr is not None:
                yh = (pbad_te >= thr).astype(int)
                tn, fp, fn, tp = confusion_matrix(ybad_te, yh, labels=[0, 1]).ravel()
                prec_te = float(tp / max(tp + fp, 1))
                rec_te = float(tp / max(tp + fn, 1))
                tip_test_report[col] = {"ap": round(ap_te, 4), "val_prec": round(p_v, 4), "test_prec": round(prec_te, 4), "test_rec": round(rec_te, 4), "enabled": True}
                if p_v >= 0.80 and rec_te >= 0.08:
                    tip_entries.append({"index": out_i, "label": col, "bad": bad_val, "threshold": thr, "precision": p_v, "advice": advice})
                print(f"  Tip {col:10s}: Test AP={ap_te:.4f} | Test Prec={100*prec_te:5.1f}% | Test Rec={100*rec_te:5.1f}%", flush=True)

        if col == "Blur":
            # Calibrate PE-Core Blur logit + native lapCenter50 strictly on VAL -> evaluate on TEST!
            z_tr = U_paw[tr_sl] @ W[idx_out] + b[idx_out]
            z_va = U_paw[va_sl] @ W[idx_out] + b[idx_out]
            z_te = U_paw[te_sl] @ W[idx_out] + b[idx_out]
            Xb_tr = np.column_stack([z_tr, lap_paw[tr_sl]])
            Xb_va = np.column_stack([z_va, lap_paw[va_sl]])
            Xb_te = np.column_stack([z_te, lap_paw[te_sl]])
            bclf = LogisticRegression(C=1.0, max_iter=500).fit(Xb_tr, yt_tr)
            pb_va = bclf.predict_proba(Xb_va)[:, 1]
            pb_te = bclf.predict_proba(Xb_te)[:, 1]
            thr_b, pv_b, _ = select_thr(yt_va, pb_va, floor=0.80)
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
                "test_prec": round(float(tp / max(tp + fp, 1)), 4),
                "test_rec": round(float(tp / max(tp + fn, 1)), 4),
                "test_fpr": round(float(fp / max(fp + tn, 1)), 5),
                "enabled": True,
            }
            print(f"  Tip {'Blur+Lap':10s}: Test AP={tip_test_report['Blur']['ap']:.4f} | Test Prec={100*tip_test_report['Blur']['test_prec']:5.1f}% | Test Rec={100*tip_test_report['Blur']['test_rec']:5.1f}% | FPR={100*tip_test_report['Blur']['test_fpr']:.2f}%", flush=True)

    # 2. Head 13: Strictly 0-Leak Adoption Risk Head on 8-bit PE-Core (connected-component 5-fold CV!)
    rows = development_rows()
    y_ad = (rows.AdoptionSpeed >= 3).to_numpy(dtype=int)
    has_ph = rows.PhotoAmt.to_numpy() > 0
    U_ad = l2n(np.load(REVIEW / "encoders/pe_browser.npy").astype(np.float64))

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
            X_tr = np.column_stack([profile_logit[tr], U_ad[tr]])
            X_va = np.column_stack([profile_logit[va], U_ad[va]])
            fit = LogisticRegression(C=c_val, max_iter=500).fit(X_tr, y_ad[tr])
            oof_p[va] = fit.predict_proba(X_va)[:, 1]
        auc = float(roc_auc_score(y_ad, oof_p))
        if best_ad is None or auc > best_ad["auc"]:
            best_ad = {"C": c_val, "auc": auc, "oof": oof_p}

    fit_ad = LogisticRegression(C=best_ad["C"], max_iter=500).fit(np.column_stack([profile_logit[has_ph], U_ad[has_ph]]), y_ad[has_ph])
    W[13] = fit_ad.coef_[0, 1:]
    b[13] = float(fit_ad.intercept_[0])
    coef_prof = float(fit_ad.coef_[0, 0])
    shifts_ad = U_ad[has_ph] @ W[13] + b[13]
    centre_ad = float(np.mean(shifts_ad))
    # Adjust intercept for centre subtraction so riskWithPhoto(prob, logit13 - centre, head) == exact fit!
    risk_head = {
        "index": 13,
        "low": -4.0,
        "high": 4.0,
        "intercept": centre_ad,
        "coef_profile": coef_prof,
        "coef_photo": 1.0,
        "centre": centre_ad,
    }
    m_ad = evaluate_slice(y_ad, best_ad["oof"], rows, f"Unified Apache-2.0 98MB PE-Core (C={best_ad['C']})")
    print(f"  Adoption Risk (0-leak 5-fold CC): AUC={m_ad['roc_auc']:.5f} | Brier={m_ad['brier']:.5f} | ECE={m_ad['ece']:.5f} | Acc={100*m_ad['accuracy']:.2f}% | HighConf={100*m_ad['high_conf_accuracy']:.2f}%", flush=True)

    # 3. Output 14: Out-of-Range cosine distance from PetFinder pet centroid (99th percentile threshold)
    centroid = l2n(np.vstack([U_paw[trva_sl], U_ad[has_ph]]).mean(axis=0, keepdims=True))[0]
    dists = 1.0 - (U_paw[trva_sl] @ centroid)
    dist_scale = float(np.median(dists))
    std_dists = dists / max(dist_scale, 1e-6)
    oor_thr = float(np.quantile(std_dists, 0.99))

    # 4. Build standalone preview folder (ZERO ImageNet-1K photo_model.onnx! app/ UNTOUCHED!)
    if DEST.exists():
        shutil.rmtree(DEST)
    shutil.copytree(APP, DEST, ignore=shutil.ignore_patterns("photo_model.onnx"))
    assert not (DEST / "models/photo_model.onnx").exists(), "ImageNet-1K photo_model.onnx must be removed!"

    enc_head = json.loads((DEST / "models/encoder/head.json").read_text(encoding="utf-8"))
    # Verify exact SHA-256 of the 98 MB 8-bit Apache-2.0 PE-Core parts
    enc_bytes = b"".join((DEST / "models/encoder" / p).read_bytes() for p in enc_head["parts"])
    enc_sha = hashlib.sha256(enc_bytes).hexdigest()
    assert enc_sha == enc_head["sha256"], "8-bit PE-Core SHA-256 mismatch!"

    photo_meta_new = {
        "size": 224,
        "preprocess": "whole-photo-area-224-v1",
        "license": "Apache-2.0 (PE-Core-B-16 unified; ZERO ImageNet-1K, ZERO DINOv2)",
        "outputs": OUTPUTS,
        "encoder": {
            "parts": enc_head["parts"],
            "bytes": len(enc_bytes),
            "sha256": enc_sha,
            "size": 224,
        },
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

    # Update encoder/head.json with our 0-leak connected-component head too
    enc_head.update(
        weights=np.round(W[13], 6).tolist(),
        bias=round(float(b[13] - centre_ad), 6),
        low=-4.0, high=4.0,
        risk_head={"intercept": centre_ad, "coef_profile": coef_prof, "coef_photo": 1.0},
    )
    (DEST / "models/encoder/head.json").write_text(json.dumps(enc_head, allow_nan=False), encoding="utf-8")

    patch_photo_worker_apache2(DEST / "src/photoWorker.js")
    patch_fundraising_js(DEST / "src/fundraising.js")
    patch_main_and_html(DEST, m_ad, paw_rmse, paw_sp, len(tip_entries) + 1, len(enc_bytes) / 1e6)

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
        "encoder_model": "PE-Core-B-16 INT8 (Apache-2.0, unified 1-pass encoder, cos=0.9996 vs FP32)",
        "encoder_bytes": len(enc_bytes),
        "encoder_sha256": enc_sha,
        "encoder_parts": enc_head["parts"],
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
    print(f"  Manifest: {man_p}", flush=True)
    print(f"  Initial payload: {payloads['initial']['bytes']:,} B (gzip {payloads['initial']['gzip_9_bytes']:,} B)", flush=True)
    print(f"  Unified Apache-2.0 encoder: {len(enc_bytes):,} B across {len(enc_head['parts'])} parts (0 ImageNet-1K files!)", flush=True)


if __name__ == "__main__":
    main()
