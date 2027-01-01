"""ALL123-V3 STEP 3: Adoption V6 (True Non-Overlapping 80/20 Confirmation Split,
Out-of-Sample Calibrator Selection with Platt3 Default, One-Sided Clopper-Pearson FPR<=20% Ceiling,
Per-Photo Unpooled Embeddings P1/P2/P3) + Shelter V3 (Residual Landmark Trees Fixing Day-3,
Site x Period Calibration Recheck, and 3-Way Missing-Outcome Sensitivity Bounds).

Strict public/private separation:
  - Public distributable models ONLY -> data/review/all123_v3_offline_candidate/models/
  - Private evaluation audits ONLY  -> data/review/all123_v3_private_audits/
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from lightgbm import LGBMClassifier
from PIL import Image, ImageOps
from scipy.special import expit, logit
from scipy.stats import beta as beta_dist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, log_loss, roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from all123_features import build_rich_tabular
from all123_v2_step1_verify_int8_and_licenses import browser_photo_input_py
from all123_v2_step3_adoption_and_shelter import (
    calibration_slope_intercept, count_tree_splits, ece_10,
    eval_anchored_pchip, eval_trees_raw, export_tree_exact,
    export_trees, fit_anchored_pchip, fit_tfidf_text_pair,
    full_binary_metrics, lin_dict,
)
from all123_v3_step1_grouped_backbone_and_paw import V3StudentNet
from all4_shelter_ablation import corrected_matrix
from screen_encoders import encoder as load_pinned_encoder
from verify_run import DATA, development_rows

REVIEW = DATA / "review"
IMG_DIR = DATA / "petfinder-adoption-prediction/train_images"
CAND = REVIEW / "all123_v3_offline_candidate"
MODELS = CAND / "models"
PRIV = REVIEW / "all123_v3_private_audits"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def cp_upper_fpr(fp: int, n_neg: int, alpha: float = 0.05) -> float:
    if n_neg <= 0:
        return 1.0
    if fp >= n_neg:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, fp + 1, n_neg - fp))


def select_cp_fpr_threshold(y_cal: np.ndarray, p_cal: np.ndarray, target_fpr: float = 0.20, alpha: float = 0.05) -> float:
    neg = np.sort(p_cal[y_cal == 0])
    n_neg = len(neg)
    # Find largest fp count whose one-sided Clopper-Pearson upper bound <= target_fpr
    max_fp = 0
    for k in range(n_neg):
        if cp_upper_fpr(k, n_neg, alpha=alpha) <= target_fpr:
            max_fp = k
        else:
            break
    if max_fp <= 0:
        return float(np.nextafter(neg[-1], np.inf))
    thr_idx = max(0, n_neg - 1 - max_fp)
    return float(np.nextafter(neg[thr_idx], np.inf))


def op_stats(y: np.ndarray, hit: np.ndarray) -> dict:
    yt = y.astype(bool)
    ht = hit.astype(bool)
    tp = int((ht & yt).sum())
    fp = int((ht & ~yt).sum())
    n_pos = int(yt.sum())
    n_neg = int((~yt).sum())
    return {
        "n": int(len(yt)), "pos": n_pos, "neg": n_neg,
        "tp": tp, "fp": fp,
        "recall": round(tp / max(n_pos, 1), 4),
        "fpr": round(fp / max(n_neg, 1), 4),
        "fpr_cp95_upper": round(cp_upper_fpr(fp, n_neg, alpha=0.05), 4),
        "precision": round(tp / max(tp + fp, 1), 4),
    }


def extract_v3_adoption_photos_123(rows: pd.DataFrame):
    cache = PRIV / "v3_ad_photos_123.npz"
    if cache.exists():
        from tools.v4_repairs import checked_photos
        z = checked_photos(rows["PetID"], PRIV, IMG_DIR)
        print(f"  [cached] {cache.name}", flush=True)
        return z["U1"], z["U2"], z["U3"], z["has1"], z["has2"], z["has3"]

    t0 = time.time()
    print("  Extracting V3 backbone embeddings on PetFinder dev Photos 1, 2, 3 (browser area-224)...", flush=True)
    bb, mv, sv = load_pinned_encoder("pe")
    mt = torch.tensor(mv, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
    st = torch.tensor(sv, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
    ckpt = torch.load(PRIV / "v3_student_best.pt", map_location="cpu", weights_only=True)
    net = V3StudentNet(bb, dim=768, n_aux=12, d_sig=1152, d_pel=1024).to(DEVICE)
    net.load_state_dict({k: v.to(DEVICE) for k, v in ckpt.items()})
    net.backbone.eval()

    n = len(rows)
    pet_ids = rows["PetID"].astype(str).tolist()
    out_U, out_H = {}, {}

    def dec_area(fp: Path):
        with Image.open(fp) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        return browser_photo_input_py(rgb, 224).astype(np.uint8)

    with torch.no_grad():
        for pnum in (1, 2, 3):
            paths, idxs = [], []
            for i, pid in enumerate(pet_ids):
                fp = IMG_DIR / f"{pid}-{pnum}.jpg"
                if fp.exists():
                    paths.append(fp)
                    idxs.append(i)
            U = np.zeros((n, 768), dtype=np.float32)
            H = np.zeros(n, dtype=bool)
            H[idxs] = True
            tp0 = time.time()
            with ThreadPoolExecutor(max_workers=8) as pool:
                for s in range(0, len(paths), 64):
                    e = min(s + 64, len(paths))
                    arr = np.stack(list(pool.map(dec_area, paths[s:e])), axis=0)
                    x = torch.from_numpy(arr).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        fe = net.backbone((x - mt) / st)
                    U[idxs[s:e]] = F.normalize(fe.float(), dim=-1).cpu().numpy()
            print(f"    Photo-{pnum}: {len(paths):,} imgs ({time.time()-tp0:.1f}s)", flush=True)
            out_U[pnum], out_H[pnum] = U, H

    del net
    torch.cuda.empty_cache()
    np.savez_compressed(cache, pet=rows["PetID"].to_numpy(str), U1=out_U[1], U2=out_U[2], U3=out_U[3], has1=out_H[1], has2=out_H[2], has3=out_H[3])
    print(f"  Saved {cache.name} in {time.time()-t0:.1f}s", flush=True)
    return out_U[1], out_U[2], out_U[3], out_H[1], out_H[2], out_H[3]


def fit_v6_pipeline(
    X_tab, texts, U_p1, U_p13, cos12, aux13, has_ph, y, folds_arr, train_mask,
    inner_fold_ids, inter_idx, return_model=False, rank_feature=None, _raw_only=False,
):
    from tools.v4_repairs import validate_partition, crossfit_profile
    validate_partition(folds_arr, train_mask, inner_fold_ids, _raw_only)
    n_tot = len(y)
    tr_idx = np.flatnonzero(train_mask)
    age_i, cat_i, care_i = inter_idx

    # Stage 1: Inner cross-fitted (profile_gbdt, profile_tfidf, visual_pooled)
    prof_tf_oof = np.zeros(n_tot, dtype=np.float64)
    prof_lg_oof = np.zeros(n_tot, dtype=np.float64)
    vis_lg_oof = np.zeros(n_tot, dtype=np.float64)
    for fi in inner_fold_ids:
        itr = np.flatnonzero(train_mask & (folds_arr != fi))
        iva = np.flatnonzero(train_mask & (folds_arr == fi))
        itr_ph = itr[has_ph[itr]]
        lg_tf, _ = fit_tfidf_text_pair([texts[i] for i in itr], y[itr], [texts[i] for i in iva])
        prof_tf_oof[iva] = lg_tf
        tab_m = LGBMClassifier(n_estimators=120, learning_rate=0.04, num_leaves=13, min_child_samples=70, reg_lambda=6.0, colsample_bytree=0.8, random_state=42, n_jobs=4, verbose=-1).fit(X_tab[itr], y[itr])
        prof_lg_oof[iva] = tab_m.predict(X_tab[iva], raw_score=True)
        vis_m = LogisticRegression(C=0.5, max_iter=500).fit(U_p13[itr_ph], y[itr_ph])
        np_def = float(logit(np.clip((y[itr[~has_ph[itr]]].sum() + 5.0 * y[itr].mean()) / ((~has_ph[itr]).sum() + 5.0), 0.02, 0.98))) if (~has_ph[itr]).sum() >= 10 else 0.0
        vis_lg_oof[iva] = np.where(has_ph[iva], vis_m.decision_function(U_p13[iva]), np_def)

    prof_comb_clf = LogisticRegression(C=0.5, max_iter=400).fit(np.column_stack([prof_lg_oof[tr_idx], prof_tf_oof[tr_idx]]), y[tr_idx])
    prof_comb_oof = np.zeros(n_tot, dtype=np.float64)
    prof_comb_oof[tr_idx] = crossfit_profile(
        np.column_stack([prof_lg_oof[tr_idx], prof_tf_oof[tr_idx]]), y[tr_idx], folds_arr[tr_idx])

    # Stage 1 final on ALL train_mask
    tr_ph = tr_idx[has_ph[tr_idx]]
    tr_noph = tr_idx[~has_ph[tr_idx]]
    tf_all, tf_export = fit_tfidf_text_pair([texts[i] for i in tr_idx], y[tr_idx], texts)
    tab_full = LGBMClassifier(n_estimators=120, learning_rate=0.04, num_leaves=13, min_child_samples=70, reg_lambda=6.0, colsample_bytree=0.8, random_state=42, n_jobs=4, verbose=-1).fit(X_tab[tr_idx], y[tr_idx])
    prof_comb_all = prof_comb_clf.decision_function(np.column_stack([tab_full.predict(X_tab, raw_score=True), tf_all]))
    vis_full = LogisticRegression(C=0.5, max_iter=500).fit(U_p13[tr_ph], y[tr_ph])
    no_photo_vis = float(logit(np.clip((y[tr_noph].sum() + 5.0 * y[tr_idx].mean()) / (len(tr_noph) + 5.0), 0.02, 0.98))) if len(tr_noph) >= 10 else 0.0
    vis_full_all = np.where(has_ph, vis_full.decision_function(U_p13), no_photo_vis)

    def make_fx(ids, pl, vl):
        return np.column_stack([X_tab[ids], pl, vl, cos12[ids], aux13[ids], X_tab[ids, age_i] * vl, X_tab[ids, cat_i] * vl, X_tab[ids, care_i] * vl, pl * vl])

    # Fit final Stage-2 & calibrators on ALL train_mask
    j1_full = LogisticRegression(C=0.5, max_iter=500).fit(np.column_stack([prof_comb_oof[tr_ph], U_p1[tr_ph]]), y[tr_ph])
    jp_full = LogisticRegression(C=0.5, max_iter=500).fit(np.column_stack([prof_comb_oof[tr_ph], U_p13[tr_ph]]), y[tr_ph])
    gb_full = LGBMClassifier(n_estimators=120, learning_rate=0.04, num_leaves=13, min_child_samples=70, reg_lambda=6.0, colsample_bytree=0.8, random_state=42, n_jobs=4, verbose=-1).fit(make_fx(tr_idx, prof_comb_oof[tr_idx], vis_lg_oof[tr_idx]), y[tr_idx])

    def raw_scores(ids):
        j1_e = np.where(has_ph[ids], j1_full.decision_function(np.column_stack([prof_comb_all[ids], U_p1[ids]])), prof_comb_all[ids])
        jp_e = np.where(has_ph[ids], jp_full.decision_function(np.column_stack([prof_comb_all[ids], U_p13[ids]])), prof_comb_all[ids])
        gb_e = gb_full.predict(make_fx(ids, prof_comb_all[ids], vis_full_all[ids]), raw_score=True)
        M = np.column_stack([j1_e, jp_e, gb_e])
        return M

    if _raw_only:
        return raw_scores

    # Refit both levels without the calibration fold, including the text vocabulary.
    st2_oof = np.full((n_tot, 3), np.nan)
    for fi in inner_fold_ids:
        iva = np.flatnonzero(train_mask & (folds_arr == fi))
        raw = fit_v6_pipeline(
            X_tab, texts, U_p1, U_p13, cos12, aux13, has_ph, y, folds_arr,
            train_mask & (folds_arr != fi), [k for k in inner_fold_ids if k != fi],
            inter_idx, _raw_only=True)
        st2_oof[iva] = raw(iva)
    if not np.isfinite(st2_oof[tr_idx]).all():
        raise ValueError("Incomplete calibration scores")
    if rank_feature is not None:
        if return_model:
            raise ValueError("Experimental rank feature has no browser export")
        st2_oof = np.column_stack([st2_oof, rank_feature])

    # Internal calibration diagnostics only. Compare on the untouched outer fold.
    cal_oof_pl = np.zeros(len(tr_idx), dtype=np.float64)
    cal_oof_pc = np.zeros(len(tr_idx), dtype=np.float64)
    f_local = folds_arr[tr_idx]
    for fi in inner_fold_ids:
        ctr, cva = f_local != fi, f_local == fi
        pl_c = LogisticRegression(C=0.5, max_iter=400).fit(st2_oof[tr_idx[ctr]], y[tr_idx[ctr]])
        p_ctr = pl_c.predict_proba(st2_oof[tr_idx[ctr]])[:, 1]
        p_cva = pl_c.predict_proba(st2_oof[tr_idx[cva]])[:, 1]
        px_c, py_c = fit_anchored_pchip(p_ctr, y[tr_idx[ctr]])
        cal_oof_pl[cva] = p_cva
        cal_oof_pc[cva] = eval_anchored_pchip(px_c, py_c, p_cva)

    oos_ll_pl = float(log_loss(y[tr_idx], cal_oof_pl))
    oos_ll_pc = float(log_loss(y[tr_idx], cal_oof_pc))
    oos_br_pl = float(brier_score_loss(y[tr_idx], cal_oof_pl))
    oos_br_pc = float(brier_score_loss(y[tr_idx], cal_oof_pc))
    # Keep simpler Platt3 as default unless Anchored-PCHIP strictly beats it on BOTH out-of-sample LL AND Brier!
    sel_cal = "anchored_pchip" if (oos_ll_pc < oos_ll_pl and oos_br_pc < oos_br_pl) else "platt3"

    platt = LogisticRegression(C=0.5, max_iter=400).fit(st2_oof[tr_idx], y[tr_idx])
    p_raw_cal = platt.predict_proba(st2_oof[tr_idx])[:, 1]
    px, py = fit_anchored_pchip(p_raw_cal, y[tr_idx])

    def eval_ids(ids):
        M = raw_scores(ids)
        if rank_feature is not None:
            if train_mask[ids].any():
                raise ValueError("Rank evaluation must use held-out rows")
            M = np.column_stack([M, rank_feature[ids]])
        p_pl = platt.predict_proba(M)[:, 1]
        p_pc = eval_anchored_pchip(px, py, p_pl)
        return p_pl, p_pc

    cal_info = {
        "selected": sel_cal,
        "oos_platt3_ll": round(oos_ll_pl, 6), "oos_pchip_ll": round(oos_ll_pc, 6),
        "oos_platt3_brier": round(oos_br_pl, 6), "oos_pchip_brier": round(oos_br_pc, 6),
    }
    model_dict = None
    if return_model:
        model_dict = {
            "version": 6,
            "selected_calibration": sel_cal,
            "default_policy": "global_thresholds (subgroup equal-FPR thresholds are opt-in only)",
            "no_photo_visual_logit": round(no_photo_vis, 10),
            "profile_trees": export_trees(tab_full),
            "profile_tfidf": tf_export,
            "profile_combine": lin_dict(prof_comb_clf),
            "visual_pooled": lin_dict(vis_full),
            "joint_first": lin_dict(j1_full),
            "joint_pooled": lin_dict(jp_full),
            "fusion_trees": export_trees(gb_full),
            "platt3": lin_dict(platt),
            "anchored_pchip": {"knots_x": [round(float(x), 10) for x in px], "knots_y": [round(float(x), 10) for x in py]},
            "nominal_tiers": [0.25, 0.75],
            "alert_tiers_diagnostic": [0.245, 0.80],
        }
    return eval_ids, cal_info, model_dict


def run_adoption_v6():
    t0 = time.time()
    print("\n=== ALL123-V3 STEP 3A: ADOPTION V6 (STRICT 80/20 SPLIT, OOS CAL SELECT, CLOPPER-PEARSON FPR<=20%) ===", flush=True)
    rows = development_rows()
    y = (rows["AdoptionSpeed"].to_numpy() >= 3).astype(int)
    texts = rows["Description"].fillna("").astype(str).tolist()
    U1, U2, U3, h1, h2, h3 = extract_v3_adoption_photos_123(rows)
    has_ph = h1.copy()
    U_p1 = normalize(U1.astype(np.float64))
    U_p13_raw = U1.astype(np.float64) * h1[:, None] + U2.astype(np.float64) * h2[:, None] + U3.astype(np.float64) * h3[:, None]
    U_p13 = normalize(U_p13_raw)
    cos12 = np.where(h1 & h2, np.sum(U_p1 * normalize(U2.astype(np.float64)), axis=1), 1.0)

    photo_h = json.loads((MODELS / "photo_model.json").read_text(encoding="utf-8"))["pecore_heads"]
    aux13 = expit(U_p1 @ np.asarray(photo_h["weights"][:13]).T + np.asarray(photo_h["biases"][:13]))
    aux13[:, 0] *= 100.0
    aux13[~has_ph] = 0.0

    tab_df = build_rich_tabular(rows)
    prof_names = list(tab_df.columns)
    inter_idx = (prof_names.index("age_log"), prof_names.index("is_cat"), prof_names.index("care_done"))
    X_tab = np.round(tab_df.to_numpy(dtype=np.float64), 4)

    # Strict connected components (RescuerID + V3 Photo-1 cos>=0.95)
    n = len(rows)
    parent = np.arange(n, dtype=np.int32)
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a
    def union(a, b):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    first_r = {}
    for i, rid in enumerate(rows["RescuerID"].astype(str).tolist()):
        if rid in first_r:
            union(i, first_r[rid])
        else:
            first_r[rid] = i
    ph_i = np.flatnonzero(has_ph)
    ad_sig_p1 = normalize(np.load(REVIEW / "all4_breakthrough/lever4_adoption/vis_siglip2_so400m_384_p1.npz")["emb_1"][has_ph].astype(np.float32))
    ad_pel_p1 = normalize(np.load(REVIEW / "all4_breakthrough/lever4_adoption/vis_pecore_l14_336_p12.npz")["emb_1"][has_ph].astype(np.float32))
    for mat in (ad_sig_p1, ad_pel_p1):
        for s in range(0, len(ph_i), 1024):
            sims = mat[s:s + 1024] @ mat.T
            rr, cc_ = np.where(sims >= 0.95)
            mask = cc_ > (s + rr)
            for r, c in zip(rr[mask].tolist(), cc_[mask].tolist()):
                union(ph_i[s + r], ph_i[c])
    _, cc = np.unique(np.array([find(i) for i in range(n)], dtype=np.int32), return_inverse=True)

    sgkf = StratifiedGroupKFold(n_splits=5)
    folds_cc = np.zeros(n, dtype=int)
    for f, (_, va) in enumerate(sgkf.split(X_tab, y, cc)):
        folds_cc[va] = f
    assert pd.Series(folds_cc).groupby(cc).nunique().max() == 1
    assert pd.Series(folds_cc).groupby(rows["RescuerID"].to_numpy()).nunique().max() == 1

    # TRUE NON-OVERLAPPING 80% DEV POOL (folds 1..4) vs 20% INDEPENDENT CONFIRMATION (fold 0)!
    dev_mask = folds_cc != 0
    conf_mask = folds_cc == 0
    dev_idx = np.flatnonzero(dev_mask)
    conf_idx = np.flatnonzero(conf_mask)
    assert 2200 <= len(conf_idx) <= 2900 and len(dev_idx) >= 9800, f"Unbalanced split: dev={len(dev_idx)}, conf={len(conf_idx)}"

    oof_pl_dev = np.zeros(n, dtype=np.float64)
    oof_pc_dev = np.zeros(n, dtype=np.float64)
    dev_cal_infos = []
    for f in (1, 2, 3, 4):
        tr_m = dev_mask & (folds_cc != f)
        va_i = np.flatnonzero(folds_cc == f)
        in_ids = [k for k in (1, 2, 3, 4) if k != f]
        eval_fn, cinfo, _ = fit_v6_pipeline(X_tab, texts, U_p1, U_p13, cos12, aux13, has_ph, y, folds_cc, tr_m, in_ids, inter_idx)
        p_pl, p_pc = eval_fn(va_i)
        oof_pl_dev[va_i] = p_pl
        oof_pc_dev[va_i] = p_pc
        dev_cal_infos.append(cinfo)
        print(f"  80% Dev Fold {f} (n={len(va_i):,}): Platt3 AUC={roc_auc_score(y[va_i], p_pl):.5f} | PCHIP={roc_auc_score(y[va_i], p_pc):.5f} | OOS_sel={cinfo['selected']} (LL {cinfo['oos_platt3_ll']:.5f} vs {cinfo['oos_pchip_ll']:.5f})", flush=True)

    # Fit ONCE on ALL 80% Dev Pool (folds 1..4) -> evaluate ONCE on untouched 20% Independent Confirmation (fold 0)!
    eval_dev80, conf_cal_info, _ = fit_v6_pipeline(X_tab, texts, U_p1, U_p13, cos12, aux13, has_ph, y, folds_cc, dev_mask, [1, 2, 3, 4], inter_idx)
    p_pl_conf, p_pc_conf = eval_dev80(conf_idx)
    print(f"  >>> 20% INDEPENDENT CONFIRM (fold 0, n={len(conf_idx):,}): Platt3 AUC={roc_auc_score(y[conf_idx], p_pl_conf):.5f} LL={log_loss(y[conf_idx], p_pl_conf):.5f} | PCHIP AUC={roc_auc_score(y[conf_idx], p_pc_conf):.5f} | sel={conf_cal_info['selected']}", flush=True)

    # Clopper-Pearson one-sided FPR <= 20% ceiling check (both 3-way CC cross-fit inside 80% dev AND untouched 20% confirm!)
    sub_report = {}
    sel_key = conf_cal_info["selected"]
    p_dev_sel = oof_pc_dev if sel_key == "anchored_pchip" else oof_pl_dev
    p_conf_sel = p_pc_conf if sel_key == "anchored_pchip" else p_pl_conf
    p_conf_full = np.zeros(n, dtype=np.float64)
    p_conf_full[conf_idx] = p_conf_sel
    opt_in_thrs = {}
    for sp_code, sp_name in [(2, "single_kitten_le4m"), (1, "single_puppy_le4m")]:
        sm = ((rows["Type"] == sp_code) & (rows["Age"] <= 4) & (rows["Quantity"] == 1)).to_numpy()
        dm = sm & dev_mask
        cm = sm & conf_mask
        # Conditional score distributions inside dev pool
        p_d = p_dev_sel[dm]
        y_d = y[dm]
        score_dist = {
            "y0_mean": round(float(p_d[y_d == 0].mean()), 4), "y0_median": round(float(np.median(p_d[y_d == 0])), 4), "y0_iqr": [round(float(np.quantile(p_d[y_d == 0], q)), 4) for q in (0.25, 0.75)],
            "y1_mean": round(float(p_d[y_d == 1].mean()), 4), "y1_median": round(float(np.median(p_d[y_d == 1])), 4), "y1_iqr": [round(float(np.quantile(p_d[y_d == 1], q)), 4) for q in (0.25, 0.75)],
        }
        # 3-way CC cross-fit inside 80% dev pool using one-sided Clopper-Pearson (alpha=0.10 & alpha=0.05)
        t_cp90 = np.full(n, np.nan)
        t_cp95 = np.full(n, np.nan)
        for f in (1, 2, 3, 4):
            fi_idx = np.flatnonzero(sm & (folds_cc == f))
            for ctr, cva in GroupKFold(3).split(fi_idx, groups=cc[fi_idx]):
                t_cp90[fi_idx[cva]] = select_cp_fpr_threshold(y[fi_idx[ctr]], p_dev_sel[fi_idx[ctr]], 0.20, alpha=0.10)
                t_cp95[fi_idx[cva]] = select_cp_fpr_threshold(y[fi_idx[ctr]], p_dev_sel[fi_idx[ctr]], 0.20, alpha=0.05)
        # Apply frozen dev80 threshold -> untouched 20% confirm!
        thr90_frozen = select_cp_fpr_threshold(y_d, p_d, 0.20, alpha=0.10)
        thr95_frozen = select_cp_fpr_threshold(y_d, p_d, 0.20, alpha=0.05)
        opt_in_thrs[sp_name] = {"cp90": round(thr90_frozen, 5), "cp95": round(thr95_frozen, 5)}
        sub_report[sp_name] = {
            "score_distributions_dev80": score_dist,
            "dev80_auc": round(float(roc_auc_score(y_d, p_d)), 4),
            "dev80_at_050": op_stats(y_d, p_d >= 0.50),
            "dev80_crossfit_cp90": op_stats(y_d, p_d >= t_cp90[dm]),
            "dev80_crossfit_cp95": op_stats(y_d, p_d >= t_cp95[dm]),
            "confirm20_auc": round(float(roc_auc_score(y[cm], p_conf_full[cm])), 4),
            "confirm20_at_050": op_stats(y[cm], p_conf_full[cm] >= 0.50),
            "confirm20_frozen_cp90": {"thr": round(thr90_frozen, 5), **op_stats(y[cm], p_conf_full[cm] >= thr90_frozen)},
            "confirm20_frozen_cp95": {"thr": round(thr95_frozen, 5), **op_stats(y[cm], p_conf_full[cm] >= thr95_frozen)},
        }
        print(f"    [{sp_name}] confirm20@0.50 FPR={100*sub_report[sp_name]['confirm20_at_050']['fpr']:.1f}% | CP95 thr={thr95_frozen:.4f} -> FPR={100*sub_report[sp_name]['confirm20_frozen_cp95']['fpr']:.1f}% (Rec={100*sub_report[sp_name]['confirm20_frozen_cp95']['recall']:.1f}%)", flush=True)

    # Fit FINAL clean distributable V6 export on ALL 12,760 development rows (using 5-fold inner CC CV)
    eval_full, full_cal_info, model_dict = fit_v6_pipeline(X_tab, texts, U_p1, U_p13, cos12, aux13, has_ph, y, folds_cc, np.ones(n, dtype=bool), [0, 1, 2, 3, 4], inter_idx, return_model=True)
    fit_pl, fit_pc = eval_full(np.arange(n))
    model_dict["profile_names"] = prof_names
    model_dict["feature_names"] = prof_names + ["profile_logit", "visual_logit", "gal_cos_12", "student_paw1"] + [f"student_aux_{i}" for i in range(12)] + ["int_age_x_vis", "int_cat_x_vis", "int_care_x_vis", "int_prof_x_vis"]
    model_dict["opt_in_subgroup_cp_thresholds_fpr20"] = opt_in_thrs
    (MODELS / "adoption_fusion_v6.json").write_text(json.dumps(model_dict, separators=(",", ":"), allow_nan=False), encoding="utf-8")

    # Save private OOF array ONLY in PRIV (NEVER in public package!)
    np.savez_compressed(
        PRIV / "adoption_v6_private_oof.npz",
        pet=rows["PetID"].to_numpy(str), y=y, fold_cc=folds_cc, cc=cc,
        oof_pl_dev=oof_pl_dev, oof_pc_dev=oof_pc_dev,
        p_pl_conf=p_pl_conf, p_pc_conf=p_pc_conf,
        fitted_platt=fit_pl, fitted_pchip=fit_pc,
    )

    rep = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "split_design": "Strict non-overlapping 80% dev pool (folds 1..4) vs 20% independent confirmation (fold 0). Fold 0 is EXCLUDED from the 80% dev CV metrics!",
        "n_dev80": int(dev_mask.sum()), "n_confirm20": int(conf_mask.sum()),
        "n_connected_components": int(len(np.unique(cc))),
        "dev80_4fold_nested_cv": {
            "platt3": full_binary_metrics(y[dev_idx], oof_pl_dev[dev_idx]),
            "anchored_pchip": full_binary_metrics(y[dev_idx], oof_pc_dev[dev_idx]),
            "per_fold_oos_calibrator_selection": dev_cal_infos,
        },
        "independent_confirm20_fold0": {
            "platt3": full_binary_metrics(y[conf_idx], p_pl_conf),
            "anchored_pchip": full_binary_metrics(y[conf_idx], p_pc_conf),
            "oos_calibrator_selection": conf_cal_info,
        },
        "clopper_pearson_fpr20_subgroups": sub_report,
        "final_export_kb": round((MODELS / "adoption_fusion_v6.json").stat().st_size / 1024.0, 1),
        "final_export_selected_calibrator": full_cal_info["selected"],
        "final_export_oos_calibrator_info": full_cal_info,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (PRIV / "adoption_v6_audit.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"  >>> V6 JSON: {rep['final_export_kb']} KB | selected={rep['final_export_selected_calibrator']} | DONE in {rep['elapsed_s']}s", flush=True)


def run_shelters_v3():
    t0 = time.time()
    print("\n=== ALL123-V3 STEP 3B: SHELTER V3 (RESIDUAL TREES, SITE x PERIOD CAL, MISSING-OUTCOME BOUNDS) ===", flush=True)
    df = pd.read_parquet(REVIEW / "track2_loso_shelter/unified_8_shelters.parquet")
    years = json.loads((REVIEW / "best_model_2026-12-29_all4_apache2/offline_teachers/lever1_survival_report.json").read_text(encoding="utf-8"))["test_years"]
    df = df[df["shelter"].isin(years)].reset_index(drop=True)

    X, names = corrected_matrix(df)
    cat_active = {names[i]: int(X[:, i].sum()) for i in range(15)}
    y = df["not_adopted_30d"].to_numpy(dtype=int)
    days = df["days"].to_numpy(dtype=np.float64)
    in_dt = pd.to_datetime(df["intake_date"], utc=True, errors="coerce")
    out_dt = pd.to_datetime(df["outcome_date"], utc=True, errors="coerce")
    boundary = df["shelter"].map(years).to_numpy()
    max_out_site = out_dt.groupby(df["shelter"]).transform("max")

    mat_tr = ((in_dt + pd.Timedelta(days=30)).dt.year.to_numpy() < boundary) & out_dt.notna().to_numpy()
    mat_cal = (df["year"].to_numpy() == (boundary - 1)) & ((in_dt + pd.Timedelta(days=30)).dt.year.to_numpy() < boundary) & out_dt.notna().to_numpy()
    tr_precal = mat_tr & (~mat_cal)
    te_full = df["year"].to_numpy() == boundary
    te_mat_max = te_full & ((in_dt + pd.Timedelta(days=30)) <= max_out_site).to_numpy() & out_dt.notna().to_numpy()
    te_mat_45 = te_full & ((in_dt + pd.Timedelta(days=45)) <= max_out_site).to_numpy() & out_dt.notna().to_numpy()
    half_yr = np.where(in_dt.dt.month.to_numpy() <= 6, "H1", "H2")

    # 1. Fit Day-0 base model (75 trees) -> exact residual init_score for Days 3, 7, 14 (guarantees smooth landmark delta!)
    m0_pre = LGBMClassifier(n_estimators=75, learning_rate=0.06, num_leaves=15, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.85, random_state=42, n_jobs=4, verbose=-1).fit(X[tr_precal], y[tr_precal])
    m0_fin = LGBMClassifier(n_estimators=75, learning_rate=0.06, num_leaves=15, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.85, random_state=42, n_jobs=4, verbose=-1).fit(X[mat_tr], y[mat_tr])
    t0_trees = [export_tree_exact(t["tree_structure"]) for t in m0_fin.booster_.dump_model()["tree_info"]]
    lg0_all_pre = m0_pre.predict(X, raw_score=True)
    lg0_all_fin = m0_fin.predict(X, raw_score=True)

    bundle = {
        "version": 3,
        "license": "6 US Municipal Public-Domain Shelters (does NOT establish Malaysian adoption accuracy).",
        "feature_names": names,
        "categorical_active_counts": cat_active,
        "defaults": {n: round(float(np.median(X[mat_tr, i])), 4) for i, n in enumerate(names)},
        "landmarks": {},
    }
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "disclaimer": "US municipal shelter data cannot establish Malaysian PetFinder.my adoption accuracy.",
        "missing_outcome_rows_by_site": df[out_dt.isna()].groupby("shelter", observed=True).size().to_dict(),
        "landmarks": {},
    }

    for day in (0, 3, 7, 14):
        active = days >= day
        if day == 0:
            trees = t0_trees
            cal_lg = lg0_all_pre[mat_cal & active]
            raw_te_max = lg0_all_fin[te_mat_max & active]
            raw_te_45 = lg0_all_fin[te_mat_45 & active]
            raw_te_full = lg0_all_fin[te_full & active]
        else:
            # Residual LightGBM added directly to Day-0 logit (exported flat as [...t0_trees, ...delta_trees]!)
            d_pre = LGBMClassifier(n_estimators=35, learning_rate=0.04, num_leaves=11, min_child_samples=150, reg_lambda=8.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.85, random_state=42 + day, n_jobs=4, verbose=-1)
            d_pre.fit(X[tr_precal & active], y[tr_precal & active], init_score=lg0_all_pre[tr_precal & active])
            cal_lg = lg0_all_pre[mat_cal & active] + d_pre.predict(X[mat_cal & active], raw_score=True)

            d_fin = LGBMClassifier(n_estimators=35, learning_rate=0.04, num_leaves=11, min_child_samples=150, reg_lambda=8.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.85, random_state=42 + day, n_jobs=4, verbose=-1)
            d_fin.fit(X[mat_tr & active], y[mat_tr & active], init_score=lg0_all_fin[mat_tr & active])
            dt_trees = [export_tree_exact(t["tree_structure"]) for t in d_fin.booster_.dump_model()["tree_info"]]
            trees = t0_trees + dt_trees
            raw_te_max = lg0_all_fin[te_mat_max & active] + d_fin.predict(X[te_mat_max & active], raw_score=True)
            raw_te_45 = lg0_all_fin[te_mat_45 & active] + d_fin.predict(X[te_mat_45 & active], raw_score=True)
            raw_te_full = lg0_all_fin[te_full & active] + d_fin.predict(X[te_full & active], raw_score=True)

        cal_lr = LogisticRegression(C=10.0, max_iter=300).fit(cal_lg[:, None], y[mat_cal & active])
        p_raw = expit(raw_te_max)
        p_cal = cal_lr.predict_proba(raw_te_max[:, None])[:, 1]
        p_frz = expit(lg0_all_fin[te_mat_max & active])
        y_m = y[te_mat_max & active]

        # Parity check on exported flat trees
        chk_n = min(500, len(y_m))
        p_chk = expit(eval_trees_raw(trees, X[te_mat_max & active][:chk_n]))
        max_diff = float(np.max(np.abs(p_chk - p_raw[:chk_n])))
        assert max_diff < 1e-6, f"Shelter v3 day {day} parity error: {max_diff}"

        # Site x Half-Year calibration table
        sites_m = df.loc[te_mat_max & active, "shelter"].to_numpy()
        hy_m = half_yr[te_mat_max & active]
        site_period = {}
        for sh in sorted(years.keys()):
            sm = sites_m == sh
            if sm.sum() < 50 or y_m[sm].min() == y_m[sm].max():
                continue
            sp_entry = {"n": int(sm.sum()), "auc": round(float(roc_auc_score(y_m[sm], p_raw[sm])), 4), "cal_ece10": round(ece_10(y_m[sm], p_cal[sm]), 4), "brier": round(float(brier_score_loss(y_m[sm], p_cal[sm])), 4), "mean_pred": round(float(p_cal[sm].mean()), 4), "obs_rate": round(float(y_m[sm].mean()), 4)}
            for h in ("H1", "H2"):
                hm = sm & (hy_m == h)
                if hm.sum() >= 30 and y_m[hm].min() != y_m[hm].max():
                    sp_entry[h] = {"n": int(hm.sum()), "cal_ece10": round(ece_10(y_m[hm], p_cal[hm]), 4), "mean_pred": round(float(p_cal[hm].mean()), 4), "obs_rate": round(float(y_m[hm].mean()), 4)}
            site_period[sh] = sp_entry

        # 3-way missing-outcome / maturity completeness sensitivity bounds
        miss_in_te = te_full & active & out_dt.isna().to_numpy()
        sens = {
            "max_event_mature_auc": round(float(roc_auc_score(y_m, p_raw)), 5),
            "buffer_45d_mature_n": int((te_mat_45 & active).sum()),
            "buffer_45d_mature_auc": round(float(roc_auc_score(y[te_mat_45 & active], expit(raw_te_45))), 5),
            "full_year_missing_outcomes_n": int(miss_in_te.sum()),
            "full_year_all0_manski_auc": round(float(roc_auc_score(np.where(out_dt.isna().to_numpy()[te_full & active], 0, y[te_full & active]), expit(raw_te_full))), 5),
            "full_year_all1_manski_auc": round(float(roc_auc_score(np.where(out_dt.isna().to_numpy()[te_full & active], 1, y[te_full & active]), expit(raw_te_full))), 5),
        }

        bundle["landmarks"][f"day_{day}"] = {"day": day, "trees": trees, "platt_calibration": {"w": round(float(cal_lr.coef_[0, 0]), 8), "b": round(float(cal_lr.intercept_[0]), 8)}}
        report["landmarks"][f"day_{day}"] = {
            "max_tree_json_diff": round(max_diff, 8),
            "frozen_day0_auc": round(float(roc_auc_score(y_m, p_frz)), 5),
            "updated_auc": round(float(roc_auc_score(y_m, p_raw)), 5),
            "raw_ece10": round(ece_10(y_m, p_raw), 5),
            "calibrated_ece10": round(ece_10(y_m, p_cal), 5),
            "brier_calibrated": round(float(brier_score_loss(y_m, p_cal)), 5),
            "log_loss_calibrated": round(float(log_loss(y_m, p_cal)), 5),
            "site_period_calibration": site_period,
            "missing_outcome_sensitivity": sens,
        }
        print(f"  Day {day:2d} (mature n={len(y_m):,}) | Frozen={roc_auc_score(y_m, p_frz):.5f} -> Updated={roc_auc_score(y_m, p_raw):.5f} | CalECE={ece_10(y_m, p_cal):.5f} | 45d_AUC={sens['buffer_45d_mature_auc']:.5f}", flush=True)

    out_sh = MODELS / "shelter_survival_v3_day0_14.json"
    out_sh.write_text(json.dumps(bundle, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    report["json_kb"] = round(out_sh.stat().st_size / 1024.0, 1)
    report["elapsed_s"] = round(time.time() - t0, 1)
    (PRIV / "shelter_v3_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  >>> Shelter v3 JSON: {report['json_kb']} KB | DONE in {report['elapsed_s']}s", flush=True)


def main():
    with threadpool_limits(limits=4):
        run_adoption_v6()
        run_shelters_v3()


if __name__ == "__main__":
    main()
