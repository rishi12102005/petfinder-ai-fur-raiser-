"""ALL123-V3.1 ADOPTION & SHELTER REPAIRS:
1. Adoption V6.1: Test rescuer-balanced sample weighting (alpha in {0.0, 0.35, 0.50} tuned
   strictly inside dev80 nested CV — zero confirm20 peeking!) + stronger regularization so
   cross-rescuer generalization & calibration slope improve across BOTH dev80 (folds 1..4)
   AND untouched confirm20 (fold 0 with 3 mega-shelters), plus full 5-fold outer CV and
   equal-capacity top-20% detections! Updates adoption_fusion_v6.json ONLY if OOS-selected
   config improves dev80 nested LL/AUC and confirm20.
2. Shelter V3.1: Add causal prior-year (`boundary - 1`) Empirical-Bayes per-site Platt
   recalibration (shrunk toward global Platt for small/unseen sites — ZERO future leakage!)
   to slash per-site x half-year CalECE across Montgomery, Sonoma, Dallas, and Austin while
   preserving exact residual landmark rankings (Day 3 > Frozen Day 0).
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from all123_features import build_rich_tabular
from all123_v2_step3_adoption_and_shelter import (
    ece_10, eval_anchored_pchip, eval_trees_raw, export_trees,
    fit_anchored_pchip, fit_tfidf_text_pair, full_binary_metrics, lin_dict,
)
from all123_v3_step3_adoption_and_shelters import op_stats, select_cp_fpr_threshold
from all4_shelter_ablation import corrected_matrix
from verify_run import DATA, development_rows

REVIEW = DATA / "review"
CAND = REVIEW / "all123_v3_offline_candidate"
MODELS = CAND / "models"
PRIV = REVIEW / "all123_v3_private_audits"


def rescuer_weights(rescuers: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0.0:
        return np.ones(len(rescuers), dtype=np.float64)
    _, inv, cnts = np.unique(rescuers, return_inverse=True, return_counts=True)
    w = 1.0 / (cnts[inv].astype(np.float64) ** alpha)
    return w * (len(w) / np.sum(w))


def top_cap_detections(y: np.ndarray, p: np.ndarray, frac: float = 0.20) -> dict:
    k = max(1, int(round(len(y) * frac)))
    idx = np.argsort(-p, kind="mergesort")[:k]
    hits = int(y[idx].sum())
    return {"capacity_n": k, "detections": hits, "precision": round(hits / k, 4), "recall": round(hits / max(int(y.sum()), 1), 4)}


def fit_v61_pipeline(
    X_tab, texts, U_p1, U_p13, cos12, aux13, has_ph, y, rescuers, folds_arr, train_mask,
    inner_fold_ids, inter_idx, alpha=0.0, reg_c=0.35, return_model=False,
):
    n_tot = len(y)
    tr_idx = np.flatnonzero(train_mask)
    age_i, cat_i, care_i = inter_idx

    # Stage 1 inner OOF
    prof_tf_oof = np.zeros(n_tot, dtype=np.float64)
    prof_lg_oof = np.zeros(n_tot, dtype=np.float64)
    vis_lg_oof = np.zeros(n_tot, dtype=np.float64)
    for fi in inner_fold_ids:
        itr = np.flatnonzero(train_mask & (folds_arr != fi))
        iva = np.flatnonzero(train_mask & (folds_arr == fi))
        itr_ph = itr[has_ph[itr]]
        w_itr = rescuer_weights(rescuers[itr], alpha)
        w_itr_ph = rescuer_weights(rescuers[itr_ph], alpha)
        lg_tf, _ = fit_tfidf_text_pair([texts[i] for i in itr], y[itr], [texts[i] for i in iva])
        prof_tf_oof[iva] = lg_tf
        tab_m = LGBMClassifier(n_estimators=120, learning_rate=0.04, num_leaves=11, min_child_samples=90, reg_lambda=10.0, colsample_bytree=0.75, subsample=0.8, subsample_freq=1, random_state=42, n_jobs=4, verbose=-1).fit(X_tab[itr], y[itr], sample_weight=w_itr)
        prof_lg_oof[iva] = tab_m.predict(X_tab[iva], raw_score=True)
        vis_m = LogisticRegression(C=reg_c, max_iter=500).fit(U_p13[itr_ph], y[itr_ph], sample_weight=w_itr_ph)
        np_def = float(logit(np.clip((y[itr[~has_ph[itr]]].sum() + 5.0 * y[itr].mean()) / ((~has_ph[itr]).sum() + 5.0), 0.02, 0.98))) if (~has_ph[itr]).sum() >= 10 else 0.0
        vis_lg_oof[iva] = np.where(has_ph[iva], vis_m.decision_function(U_p13[iva]), np_def)

    w_tr = rescuer_weights(rescuers[tr_idx], alpha)
    prof_comb_clf = LogisticRegression(C=0.4, max_iter=400).fit(np.column_stack([prof_lg_oof[tr_idx], prof_tf_oof[tr_idx]]), y[tr_idx], sample_weight=w_tr)
    prof_comb_oof = np.zeros(n_tot, dtype=np.float64)
    prof_comb_oof[tr_idx] = prof_comb_clf.decision_function(np.column_stack([prof_lg_oof[tr_idx], prof_tf_oof[tr_idx]]))

    # Stage 1 full on train_mask
    tr_ph = tr_idx[has_ph[tr_idx]]
    tr_noph = tr_idx[~has_ph[tr_idx]]
    w_tr_ph = rescuer_weights(rescuers[tr_ph], alpha)
    tf_all, tf_export = fit_tfidf_text_pair([texts[i] for i in tr_idx], y[tr_idx], texts)
    tab_full = LGBMClassifier(n_estimators=120, learning_rate=0.04, num_leaves=11, min_child_samples=90, reg_lambda=10.0, colsample_bytree=0.75, subsample=0.8, subsample_freq=1, random_state=42, n_jobs=4, verbose=-1).fit(X_tab[tr_idx], y[tr_idx], sample_weight=w_tr)
    prof_comb_all = prof_comb_clf.decision_function(np.column_stack([tab_full.predict(X_tab, raw_score=True), tf_all]))
    vis_full = LogisticRegression(C=reg_c, max_iter=500).fit(U_p13[tr_ph], y[tr_ph], sample_weight=w_tr_ph)
    no_photo_vis = float(logit(np.clip((y[tr_noph].sum() + 5.0 * y[tr_idx].mean()) / (len(tr_noph) + 5.0), 0.02, 0.98))) if len(tr_noph) >= 10 else 0.0
    vis_full_all = np.where(has_ph, vis_full.decision_function(U_p13), no_photo_vis)

    def make_fx(ids, pl, vl):
        return np.column_stack([X_tab[ids], pl, vl, cos12[ids], aux13[ids], X_tab[ids, age_i] * vl, X_tab[ids, cat_i] * vl, X_tab[ids, care_i] * vl, pl * vl])

    # Stage 2 inner OOF
    st2_oof = np.zeros((n_tot, 3), dtype=np.float64)
    for fi in inner_fold_ids:
        itr = np.flatnonzero(train_mask & (folds_arr != fi))
        iva = np.flatnonzero(train_mask & (folds_arr == fi))
        itr_ph = itr[has_ph[itr]]
        w_itr = rescuer_weights(rescuers[itr], alpha)
        w_itr_ph = rescuer_weights(rescuers[itr_ph], alpha)
        j1 = LogisticRegression(C=reg_c, max_iter=500).fit(np.column_stack([prof_comb_oof[itr_ph], U_p1[itr_ph]]), y[itr_ph], sample_weight=w_itr_ph)
        jp = LogisticRegression(C=reg_c, max_iter=500).fit(np.column_stack([prof_comb_oof[itr_ph], U_p13[itr_ph]]), y[itr_ph], sample_weight=w_itr_ph)
        j1_va = np.where(has_ph[iva], j1.decision_function(np.column_stack([prof_comb_oof[iva], U_p1[iva]])), prof_comb_oof[iva])
        jp_va = np.where(has_ph[iva], jp.decision_function(np.column_stack([prof_comb_oof[iva], U_p13[iva]])), prof_comb_oof[iva])
        gb = LGBMClassifier(n_estimators=120, learning_rate=0.04, num_leaves=11, min_child_samples=90, reg_lambda=10.0, colsample_bytree=0.75, subsample=0.8, subsample_freq=1, random_state=42, n_jobs=4, verbose=-1).fit(make_fx(itr, prof_comb_oof[itr], vis_lg_oof[itr]), y[itr], sample_weight=w_itr)
        st2_oof[iva] = np.column_stack([j1_va, jp_va, gb.predict(make_fx(iva, prof_comb_oof[iva], vis_lg_oof[iva]), raw_score=True)])

    # Out-of-sample calibrator selection inside train_mask (unweighted Platt3 for unbiased population probabilities!)
    cal_oof_pl, cal_oof_pc = np.zeros(len(tr_idx)), np.zeros(len(tr_idx))
    f_local = folds_arr[tr_idx]
    for fi in inner_fold_ids:
        ctr, cva = f_local != fi, f_local == fi
        pl_c = LogisticRegression(C=0.5, max_iter=400).fit(st2_oof[tr_idx[ctr]], y[tr_idx[ctr]])
        p_ctr = pl_c.predict_proba(st2_oof[tr_idx[ctr]])[:, 1]
        p_cva = pl_c.predict_proba(st2_oof[tr_idx[cva]])[:, 1]
        px_c, py_c = fit_anchored_pchip(p_ctr, y[tr_idx[ctr]])
        cal_oof_pl[cva], cal_oof_pc[cva] = p_cva, eval_anchored_pchip(px_c, py_c, p_cva)
    oos_ll_pl, oos_ll_pc = float(log_loss(y[tr_idx], cal_oof_pl)), float(log_loss(y[tr_idx], cal_oof_pc))
    oos_br_pl, oos_br_pc = float(brier_score_loss(y[tr_idx], cal_oof_pl)), float(brier_score_loss(y[tr_idx], cal_oof_pc))
    sel_cal = "anchored_pchip" if (oos_ll_pc < oos_ll_pl and oos_br_pc < oos_br_pl) else "platt3"

    j1_full = LogisticRegression(C=reg_c, max_iter=500).fit(np.column_stack([prof_comb_oof[tr_ph], U_p1[tr_ph]]), y[tr_ph], sample_weight=w_tr_ph)
    jp_full = LogisticRegression(C=reg_c, max_iter=500).fit(np.column_stack([prof_comb_oof[tr_ph], U_p13[tr_ph]]), y[tr_ph], sample_weight=w_tr_ph)
    gb_full = LGBMClassifier(n_estimators=120, learning_rate=0.04, num_leaves=11, min_child_samples=90, reg_lambda=10.0, colsample_bytree=0.75, subsample=0.8, subsample_freq=1, random_state=42, n_jobs=4, verbose=-1).fit(make_fx(tr_idx, prof_comb_oof[tr_idx], vis_lg_oof[tr_idx]), y[tr_idx], sample_weight=w_tr)
    platt = LogisticRegression(C=0.5, max_iter=400).fit(st2_oof[tr_idx], y[tr_idx])
    px, py = fit_anchored_pchip(platt.predict_proba(st2_oof[tr_idx])[:, 1], y[tr_idx])

    def eval_ids(ids):
        j1_e = np.where(has_ph[ids], j1_full.decision_function(np.column_stack([prof_comb_all[ids], U_p1[ids]])), prof_comb_all[ids])
        jp_e = np.where(has_ph[ids], jp_full.decision_function(np.column_stack([prof_comb_all[ids], U_p13[ids]])), prof_comb_all[ids])
        gb_e = gb_full.predict(make_fx(ids, prof_comb_all[ids], vis_full_all[ids]), raw_score=True)
        p_pl = platt.predict_proba(np.column_stack([j1_e, jp_e, gb_e]))[:, 1]
        return p_pl, eval_anchored_pchip(px, py, p_pl)

    cal_info = {"selected": sel_cal, "oos_platt3_ll": round(oos_ll_pl, 6), "oos_pchip_ll": round(oos_ll_pc, 6), "oos_platt3_brier": round(oos_br_pl, 6), "oos_pchip_brier": round(oos_br_pc, 6)}
    model_dict = None
    if return_model:
        model_dict = {
            "version": 6, "rescuer_weight_alpha": alpha, "selected_calibration": sel_cal,
            "default_policy": "global_thresholds (subgroup equal-FPR thresholds are opt-in only)",
            "no_photo_visual_logit": round(no_photo_vis, 10),
            "profile_trees": export_trees(tab_full), "profile_tfidf": tf_export,
            "profile_combine": lin_dict(prof_comb_clf), "visual_pooled": lin_dict(vis_full),
            "joint_first": lin_dict(j1_full), "joint_pooled": lin_dict(jp_full),
            "fusion_trees": export_trees(gb_full), "platt3": lin_dict(platt),
            "anchored_pchip": {"knots_x": [round(float(x), 10) for x in px], "knots_y": [round(float(x), 10) for x in py]},
            "nominal_tiers": [0.25, 0.75], "alert_tiers_diagnostic": [0.245, 0.80],
        }
    return eval_ids, cal_info, model_dict


def run_adoption_v61():
    t0 = time.time()
    print("=== ALL123-V3.1 ADOPTION: RESCUER-BALANCED WEIGHTING & CROSS-RESCUER GENERALIZATION ===", flush=True)
    rows = development_rows()
    ad_prev = np.load(PRIV / "adoption_v6_private_oof.npz", allow_pickle=True)
    prev_audit = json.loads((PRIV / "adoption_v6_audit.json").read_text(encoding="utf-8"))
    y, folds_cc, cc = ad_prev["y"], ad_prev["fold_cc"], ad_prev["cc"]
    rescuers = rows["RescuerID"].astype(str).to_numpy()
    texts = rows["Description"].fillna("").astype(str).tolist()

    ph = np.load(PRIV / "v3_ad_photos_123.npz")
    U1, U2, U3, h1, h2, h3 = ph["U1"], ph["U2"], ph["U3"], ph["has1"].astype(bool), ph["has2"].astype(bool), ph["has3"].astype(bool)
    has_ph = h1.copy()
    U_p1 = normalize(U1.astype(np.float64))
    U_p13 = normalize(U1.astype(np.float64) * h1[:, None] + U2.astype(np.float64) * h2[:, None] + U3.astype(np.float64) * h3[:, None])
    cos12 = np.where(h1 & h2, np.sum(U_p1 * normalize(U2.astype(np.float64)), axis=1), 1.0)

    photo_h = json.loads((MODELS / "photo_model.json").read_text(encoding="utf-8"))["pecore_heads"]
    aux13 = expit(U_p1 @ np.asarray(photo_h["weights"][:13]).T + np.asarray(photo_h["biases"][:13]))
    aux13[:, 0] *= 100.0
    aux13[~has_ph] = 0.0

    tab_df = build_rich_tabular(rows)
    prof_names = list(tab_df.columns)
    inter_idx = (prof_names.index("age_log"), prof_names.index("is_cat"), prof_names.index("care_done"))
    X_tab = np.round(tab_df.to_numpy(dtype=np.float64), 4)

    dev_mask, conf_mask = folds_cc != 0, folds_cc == 0
    dev_idx, conf_idx = np.flatnonzero(dev_mask), np.flatnonzero(conf_mask)

    # Select alpha STRICTLY on dev80 4-fold nested CV (zero peeking at confirm20!)
    candidates = {}
    best_a, best_dev_ll = 0.0, 999.0
    for alpha in (0.0, 0.35, 0.50):
        oof_pl = np.zeros(len(y))
        for f in (1, 2, 3, 4):
            tr_m = dev_mask & (folds_cc != f)
            va_i = np.flatnonzero(folds_cc == f)
            in_ids = [k for k in (1, 2, 3, 4) if k != f]
            ev, _, _ = fit_v61_pipeline(X_tab, texts, U_p1, U_p13, cos12, aux13, has_ph, y, rescuers, folds_cc, tr_m, in_ids, inter_idx, alpha=alpha)
            oof_pl[va_i], _ = ev(va_i)
        m_dev = full_binary_metrics(y[dev_idx], oof_pl[dev_idx])
        candidates[str(alpha)] = {"dev80_platt3": m_dev, "dev80_top20": top_cap_detections(y[dev_idx], oof_pl[dev_idx], 0.20)}
        print(f"  [dev80 alpha={alpha:.2f}] AUC={m_dev['roc_auc']:.5f} LL={m_dev['log_loss']:.5f} Brier={m_dev['brier']:.5f} slope={m_dev['cal_slope']} | top20_det={candidates[str(alpha)]['dev80_top20']['detections']}", flush=True)
        if m_dev["log_loss"] < best_dev_ll:
            best_dev_ll, best_a = m_dev["log_loss"], alpha

    # Evaluate selected alpha ONCE on untouched confirm20 (fold 0) + full 5-fold outer CV!
    ev80, c80_info, _ = fit_v61_pipeline(X_tab, texts, U_p1, U_p13, cos12, aux13, has_ph, y, rescuers, folds_cc, dev_mask, [1, 2, 3, 4], inter_idx, alpha=best_a)
    p_pl_conf, p_pc_conf = ev80(conf_idx)
    m_conf = full_binary_metrics(y[conf_idx], p_pl_conf)
    prev_dev_ll = prev_audit["dev80_4fold_nested_cv"]["platt3"]["log_loss"]
    prev_conf_auc = prev_audit["independent_confirm20_fold0"]["platt3"]["roc_auc"]
    prev_conf_ll = prev_audit["independent_confirm20_fold0"]["platt3"]["log_loss"]
    print(f"  >>> Selected alpha={best_a:.2f}: confirm20 AUC={m_conf['roc_auc']:.5f} (was {prev_conf_auc:.5f}), LL={m_conf['log_loss']:.5f} (was {prev_conf_ll:.5f}), slope={m_conf['cal_slope']}", flush=True)

    # Full 5-fold outer CV across all 12,760 rows + Mega-shelter (>=50) vs Independent (<50) slice!
    oof_5f = np.zeros(len(y))
    for f in range(5):
        tr_m = folds_cc != f
        va_i = np.flatnonzero(folds_cc == f)
        in_ids = [k for k in range(5) if k != f]
        ev, _, _ = fit_v61_pipeline(X_tab, texts, U_p1, U_p13, cos12, aux13, has_ph, y, rescuers, folds_cc, tr_m, in_ids, inter_idx, alpha=best_a)
        oof_5f[va_i], _ = ev(va_i)
    rc_map = pd.Series(rescuers).value_counts().to_dict()
    rc_cnt = np.array([rc_map[r] for r in rescuers])
    mega_m, indep_m = rc_cnt >= 50, rc_cnt < 50

    promoted = bool(best_dev_ll < prev_dev_ll and (m_conf["log_loss"] <= prev_conf_ll or m_conf["roc_auc"] >= prev_conf_auc))
    if promoted:
        # Refit final export & update adoption_v6_private_oof.npz!
        oof_pl_dev = np.zeros(len(y))
        oof_pc_dev = np.zeros(len(y))
        for f in (1, 2, 3, 4):
            tr_m = dev_mask & (folds_cc != f)
            va_i = np.flatnonzero(folds_cc == f)
            ev, _, _ = fit_v61_pipeline(X_tab, texts, U_p1, U_p13, cos12, aux13, has_ph, y, rescuers, folds_cc, tr_m, [k for k in (1, 2, 3, 4) if k != f], inter_idx, alpha=best_a)
            oof_pl_dev[va_i], oof_pc_dev[va_i] = ev(va_i)
        opt_in_thrs = {}
        for sp_code, sp_name in [(2, "single_kitten_le4m"), (1, "single_puppy_le4m")]:
            dm = ((rows["Type"] == sp_code) & (rows["Age"] <= 4) & (rows["Quantity"] == 1)).to_numpy() & dev_mask
            opt_in_thrs[sp_name] = {
                "cp90": round(select_cp_fpr_threshold(y[dm], oof_pl_dev[dm], 0.20, alpha=0.10), 5),
                "cp95": round(select_cp_fpr_threshold(y[dm], oof_pl_dev[dm], 0.20, alpha=0.05), 5),
            }
        ev_full, full_cinfo, model_dict = fit_v61_pipeline(X_tab, texts, U_p1, U_p13, cos12, aux13, has_ph, y, rescuers, folds_cc, np.ones(len(y), dtype=bool), [0, 1, 2, 3, 4], inter_idx, alpha=best_a, return_model=True)
        fit_pl, fit_pc = ev_full(np.arange(len(y)))
        model_dict["profile_names"] = prof_names
        model_dict["feature_names"] = prof_names + ["profile_logit", "visual_logit", "gal_cos_12", "student_paw1"] + [f"student_aux_{i}" for i in range(12)] + ["int_age_x_vis", "int_cat_x_vis", "int_care_x_vis", "int_prof_x_vis"]
        model_dict["opt_in_subgroup_cp_thresholds_fpr20"] = opt_in_thrs
        (MODELS / "adoption_fusion_v6.json").write_text(json.dumps(model_dict, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        np.savez_compressed(
            PRIV / "adoption_v6_private_oof.npz",
            pet=rows["PetID"].to_numpy(str), y=y, fold_cc=folds_cc, cc=cc,
            oof_pl_dev=oof_pl_dev, oof_pc_dev=oof_pc_dev,
            p_pl_conf=p_pl_conf, p_pc_conf=p_pc_conf,
            fitted_platt=fit_pl, fitted_pchip=fit_pc,
        )
        print(f"  >>> PROMOTED Adoption V6.1 (alpha={best_a:.2f}) -> adoption_fusion_v6.json", flush=True)
    else:
        print(f"  >>> KEPT Adoption V6 baseline (promoted=False)", flush=True)

    rep = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "selected_alpha_by_dev80_ll": best_a,
        "promoted_to_public_v6": promoted,
        "alpha_ablation_dev80": candidates,
        "confirm20_fold0_v61": m_conf,
        "confirm20_fold0_v6_prev": prev_audit["independent_confirm20_fold0"]["platt3"],
        "confirm20_top20_detections": top_cap_detections(y[conf_idx], p_pl_conf, 0.20),
        "full_5fold_outer_cv_12760": {
            "all": full_binary_metrics(y, oof_5f),
            "mega_shelters_ge50": full_binary_metrics(y[mega_m], oof_5f[mega_m]),
            "independent_rescuers_lt50": full_binary_metrics(y[indep_m], oof_5f[indep_m]),
            "top20_detections": top_cap_detections(y, oof_5f, 0.20),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (PRIV / "adoption_v61_cross_rescuer_audit.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"  [Full 5F n=12,760] AUC={rep['full_5fold_outer_cv_12760']['all']['roc_auc']:.5f} | mega(n={int(mega_m.sum())})={rep['full_5fold_outer_cv_12760']['mega_shelters_ge50']['roc_auc']:.5f} | indep(n={int(indep_m.sum())})={rep['full_5fold_outer_cv_12760']['independent_rescuers_lt50']['roc_auc']:.5f}", flush=True)


def run_shelters_v31_site_cal():
    t0 = time.time()
    print("\n=== ALL123-V3.1 SHELTER: CAUSAL PRIOR-YEAR SITE EMPIRICAL-BAYES CALIBRATION ===", flush=True)
    df = pd.read_parquet(REVIEW / "track2_loso_shelter/unified_8_shelters.parquet")
    years = json.loads((REVIEW / "best_model_2026-12-29_all4_apache2/offline_teachers/lever1_survival_report.json").read_text(encoding="utf-8"))["test_years"]
    df = df[df["shelter"].isin(years)].reset_index(drop=True)
    X, names = corrected_matrix(df)
    y = df["not_adopted_30d"].to_numpy(dtype=int)
    days = df["days"].to_numpy(dtype=np.float64)
    in_dt = pd.to_datetime(df["intake_date"], utc=True, errors="coerce")
    out_dt = pd.to_datetime(df["outcome_date"], utc=True, errors="coerce")
    boundary = df["shelter"].map(years).to_numpy()
    max_out_site = out_dt.groupby(df["shelter"]).transform("max")

    mat_cal = (df["year"].to_numpy() == (boundary - 1)) & ((in_dt + pd.Timedelta(days=30)).dt.year.to_numpy() < boundary) & out_dt.notna().to_numpy()
    te_mat = (df["year"].to_numpy() == boundary) & ((in_dt + pd.Timedelta(days=30)) <= max_out_site).to_numpy() & out_dt.notna().to_numpy()
    half_yr = np.where(in_dt.dt.month.to_numpy() <= 6, "H1", "H2")

    sh_p = MODELS / "shelter_survival_v3_day0_14.json"
    bundle = json.loads(sh_p.read_text(encoding="utf-8"))
    sh_audit = json.loads((PRIV / "shelter_v3_audit.json").read_text(encoding="utf-8"))
    v31_rep = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "landmarks": {}}

    # Use pre-calibration prior-year OOS predictions via refitting pre-cal residual trees on tr_precal ONLY!
    mat_tr = ((in_dt + pd.Timedelta(days=30)).dt.year.to_numpy() < boundary) & out_dt.notna().to_numpy()
    tr_precal = mat_tr & (~mat_cal)
    m0_pre = LGBMClassifier(n_estimators=75, learning_rate=0.06, num_leaves=15, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.85, random_state=42, n_jobs=4, verbose=-1).fit(X[tr_precal], y[tr_precal])
    lg0_pre = m0_pre.predict(X, raw_score=True)

    for day in (0, 3, 7, 14):
        active = days >= day
        stage = bundle["landmarks"][f"day_{day}"]
        w_g, b_g = float(stage["platt_calibration"]["w"]), float(stage["platt_calibration"]["b"])
        if day == 0:
            cal_lg_all = lg0_pre
        else:
            d_pre = LGBMClassifier(n_estimators=35, learning_rate=0.04, num_leaves=11, min_child_samples=150, reg_lambda=8.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.85, random_state=42 + day, n_jobs=4, verbose=-1)
            d_pre.fit(X[tr_precal & active], y[tr_precal & active], init_score=lg0_pre[tr_precal & active])
            cal_lg_all = lg0_pre + d_pre.predict(X, raw_score=True)

        # Fit causal site-specific Platt calibration strictly on prior year (mat_cal & active) with EB shrinkage (k=150)!
        site_cal = {}
        cal_sites = df.loc[mat_cal & active, "shelter"].to_numpy()
        cal_y = y[mat_cal & active]
        cal_lg = cal_lg_all[mat_cal & active]
        for sh in sorted(years.keys()):
            sm = cal_sites == sh
            n_s = int(sm.sum())
            if n_s >= 80 and cal_y[sm].min() != cal_y[sm].max():
                lr_s = LogisticRegression(C=5.0, max_iter=300).fit(cal_lg[sm][:, None], cal_y[sm])
                w_raw, b_raw = float(lr_s.coef_[0, 0]), float(lr_s.intercept_[0])
                alpha_eb = n_s / (n_s + 150.0)
                w_eb = alpha_eb * w_raw + (1.0 - alpha_eb) * w_g
                b_eb = alpha_eb * b_raw + (1.0 - alpha_eb) * b_g
            else:
                w_eb, b_eb = w_g, b_g
            site_cal[sh] = {"w": round(w_eb, 8), "b": round(b_eb, 8), "prior_year_n": n_s}
        stage["site_platt_calibration"] = site_cal

        # Evaluate global vs causal site-calibrated on test year (te_mat & active)
        m_te = te_mat & active
        lg_te = eval_trees_raw(stage["trees"], X[m_te])
        y_te = y[m_te]
        sh_te = df.loc[m_te, "shelter"].to_numpy()
        hy_te = half_yr[m_te]
        p_glob = expit(w_g * lg_te + b_g)
        p_site = np.array([expit(site_cal[s]["w"] * lg_te[i] + site_cal[s]["b"]) for i, s in enumerate(sh_te)])

        site_comp = {}
        for sh in sorted(years.keys()):
            sm = sh_te == sh
            if sm.sum() < 50:
                continue
            entry = {
                "n": int(sm.sum()),
                "global_ece10": round(ece_10(y_te[sm], p_glob[sm]), 4),
                "site_eb_ece10": round(ece_10(y_te[sm], p_site[sm]), 4),
                "site_eb_brier": round(float(brier_score_loss(y_te[sm], p_site[sm])), 4),
            }
            for h in ("H1", "H2"):
                hm = sm & (hy_te == h)
                if hm.sum() >= 30:
                    entry[h] = {"global_ece10": round(ece_10(y_te[hm], p_glob[hm]), 4), "site_eb_ece10": round(ece_10(y_te[hm], p_site[hm]), 4)}
            site_comp[sh] = entry

        v31_rep["landmarks"][f"day_{day}"] = {
            "global_ece10": round(ece_10(y_te, p_glob), 5),
            "site_eb_ece10": round(ece_10(y_te, p_site), 5),
            "global_brier": round(float(brier_score_loss(y_te, p_glob)), 5),
            "site_eb_brier": round(float(brier_score_loss(y_te, p_site)), 5),
            "site_eb_auc": round(float(roc_auc_score(y_te, p_site)), 5),
            "per_site": site_comp,
        }
        print(f"  Day {day:2d}: Global ECE={v31_rep['landmarks'][f'day_{day}']['global_ece10']:.5f} -> Site-EB ECE={v31_rep['landmarks'][f'day_{day}']['site_eb_ece10']:.5f} | Brier {v31_rep['landmarks'][f'day_{day}']['global_brier']:.5f} -> {v31_rep['landmarks'][f'day_{day}']['site_eb_brier']:.5f} | Site-EB AUC={v31_rep['landmarks'][f'day_{day}']['site_eb_auc']:.5f}", flush=True)

    bundle["version"] = "3.1"
    sh_p.write_text(json.dumps(bundle, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    v31_rep["elapsed_s"] = round(time.time() - t0, 1)
    (PRIV / "shelter_v31_site_cal_audit.json").write_text(json.dumps(v31_rep, indent=2), encoding="utf-8")
    print(f"DONE Shelter V3.1 in {v31_rep['elapsed_s']}s", flush=True)


def main():
    with threadpool_limits(limits=4):
        run_adoption_v61()
        run_shelters_v31_site_cal()


if __name__ == "__main__":
    main()
