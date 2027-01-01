"""ALL123-V2 STEP 3: Complete Raw-Input Adoption Export (`adoption_fusion_v5.json`),
Strictly Nested Connected-Component CV + Reserved Confirmation Cohort, Unclipped Boundary-Anchored
PCHIP Calibration, Separate Kitten/Puppy Audits, AND Rebuilt Shelter Landmarks (`shelter_survival_v2_day0_14.json`)
with Fixed 15 Categoricals & True 30-Day Label Maturity.

Outputs strictly under data/review/all123_v2_offline_candidate/ (browser & prior archives untouched).
"""
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.interpolate import PchipInterpolator
from scipy.sparse import hstack
from scipy.special import expit, logit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

import sys
ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from all123_features import build_rich_tabular
from all4_shelter_ablation import corrected_matrix
from verify_run import DATA, development_rows

REVIEW = DATA / "review"
PREV_D = REVIEW / "all123_ethical_push"
PREV_B = REVIEW / "best_model_2026-12-30_all123_apache2/browser_ready_models_all123_apache2_98mb"
CAND = REVIEW / "all123_v2_offline_candidate"
MODELS = CAND / "models"
AUDITS = CAND / "audits"
MODELS.mkdir(parents=True, exist_ok=True)
AUDITS.mkdir(parents=True, exist_ok=True)

WORD_TOK_RE = re.compile(r"[a-z0-9_]{2,}")


def js_normalize_text(text: str) -> str:
    return str(text if text is not None else "").replace("\r\n", "\n")


def js_word_analyzer(text: str) -> list[str]:
    uni = WORD_TOK_RE.findall(js_normalize_text(text).lower())
    return uni + [f"{uni[i]} {uni[i + 1]}" for i in range(len(uni) - 1)]


def js_char_wb_analyzer(text: str) -> list[str]:
    collapsed = re.sub(r"\s\s+", " ", js_normalize_text(text).lower()).strip()
    if not collapsed:
        return []
    out = []
    for word in collapsed.split():
        chars = f" {word} "
        L = len(chars)
        for n in (3, 4, 5):
            if L < n:
                continue
            for i in range(L - n + 1):
                out.append(chars[i:i + n])
    return out


def export_tree(node):
    if "leaf_value" in node:
        return round(float(node["leaf_value"]), 8)
    assert node["decision_type"] == "<="
    return {
        "f": int(node["split_feature"]),
        "t": float(node["threshold"]) + 1e-9,
        "d": 1 if node.get("default_left", True) else 0,
        "l": export_tree(node["left_child"]),
        "r": export_tree(node["right_child"]),
    }


def export_trees(clf: LGBMClassifier) -> list:
    return [export_tree(t["tree_structure"]) for t in clf.booster_.dump_model()["tree_info"]]


def export_tree_exact(node):
    if "leaf_value" in node:
        return round(float(node["leaf_value"]), 8)
    assert node["decision_type"] == "<="
    return {
        "f": int(node["split_feature"]),
        "t": float(node["threshold"]),
        "d": 1 if node.get("default_left", True) else 0,
        "l": export_tree_exact(node["left_child"]),
        "r": export_tree_exact(node["right_child"]),
    }


def eval_trees_raw(trees: list, X: np.ndarray) -> np.ndarray:
    logits = np.zeros(len(X), dtype=np.float64)
    def walk(node, ids):
        if not isinstance(node, dict):
            logits[ids] += node
            return
        v = X[ids, node["f"]].astype(np.float64, copy=False)
        left = np.where(np.isnan(v), bool(node["d"]), v <= node["t"])
        walk(node["l"], ids[left])
        walk(node["r"], ids[~left])
    idx = np.arange(len(X))
    for tr in trees:
        walk(tr, idx)
    return logits


def count_tree_splits(trees: list, names: list[str]) -> dict:
    cnt = {n: 0 for n in names}
    def walk(node):
        if isinstance(node, dict):
            cnt[names[node["f"]]] += 1
            walk(node["l"])
            walk(node["r"])
    for tr in trees:
        walk(tr)
    return cnt


def lin_dict(clf: LogisticRegression) -> dict:
    return {"w": [round(float(x), 10) for x in clf.coef_[0]], "b": round(float(clf.intercept_[0]), 10)}


def fit_anchored_pchip(p_tr: np.ndarray, y_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Monotone boundary-anchored PCHIP on [0, 1] -> [0, 1] (NEVER clips to [0.206, 0.850]!).

    Anchors (0.0, 0.0) and (1.0, 1.0) plus 9 interior smoothed quantile knots, strictly increasing,
    so low-risk p <= 0.20 and high-risk p >= 0.80 remain fully reachable and ranking is preserved!
    """
    p = np.clip(np.asarray(p_tr, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_tr, dtype=np.float64)
    q_edges = np.array([0.0, 0.04, 0.12, 0.22, 0.35, 0.50, 0.65, 0.78, 0.88, 0.96, 1.0])
    edges = np.quantile(p, q_edges)
    xs, ys = [0.0], [0.0]
    prior = float(y.mean())
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == len(edges) - 2 else p < hi)
        if m.sum() < 15:
            continue
        xm = float(p[m].mean())
        ym = float((y[m].sum() + 4.0 * prior) / (m.sum() + 4.0))
        if xm > xs[-1] + 1e-4:
            xs.append(xm)
            ys.append(ym)
    xs.append(1.0)
    ys.append(1.0)
    xs = np.array(xs, dtype=np.float64)
    ys = np.array(ys, dtype=np.float64)
    # Enforce strict monotonicity so PchipInterpolator is strictly increasing everywhere on [0, 1]
    for i in range(1, len(ys) - 1):
        ys[i] = max(ys[i], ys[i - 1] + 1e-4)
    for i in range(len(ys) - 2, 0, -1):
        ys[i] = min(ys[i], ys[i + 1] - 1e-4)
    return xs, ys


def eval_anchored_pchip(xs: np.ndarray, ys: np.ndarray, p_in: np.ndarray) -> np.ndarray:
    interp = PchipInterpolator(xs, ys, extrapolate=False)
    out = interp(np.clip(np.asarray(p_in, dtype=np.float64), 0.0, 1.0))
    return np.clip(out, 1e-6, 1.0 - 1e-6)


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    lp = logit(np.clip(p, 1e-6, 1.0 - 1e-6))
    clf = LogisticRegression(C=1e6, max_iter=500).fit(lp[:, None], y)
    return round(float(clf.coef_[0, 0]), 4), round(float(clf.intercept_[0]), 4)


def ece_10(y: np.ndarray, p: np.ndarray) -> float:
    bins = np.minimum((np.clip(p, 0.0, 1.0) * 10).astype(int), 9)
    return float(np.abs(np.bincount(bins, weights=y - p, minlength=10)).sum() / len(y))


def reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        m = (p >= edges[i]) & (p <= edges[i + 1] if i == n_bins - 1 else p < edges[i + 1])
        if m.any():
            rows.append({
                "bin": f"[{edges[i]:.1f},{edges[i+1]:.1f}]",
                "n": int(m.sum()),
                "mean_pred": round(float(p[m].mean()), 4),
                "mean_obs": round(float(y[m].mean()), 4),
            })
    return rows


def full_binary_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y, dtype=int)
    h = (p >= 0.5).astype(int)
    slope, intercept = calibration_slope_intercept(y, p) if y.min() != y.max() else (None, None)
    return {
        "n": int(len(y)),
        "pos_rate": round(float(y.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 5) if y.min() != y.max() else None,
        "pr_auc": round(float(average_precision_score(y, p)), 5) if y.min() != y.max() else None,
        "brier": round(float(brier_score_loss(y, p)), 5),
        "log_loss": round(float(log_loss(y, p, labels=[0, 1])), 5),
        "ece10": round(ece_10(y, p), 5),
        "cal_slope": slope,
        "cal_intercept": intercept,
        "accuracy": round(float(accuracy_score(y, h)), 5),
        "precision": round(float(precision_score(y, h, zero_division=0)), 5),
        "recall": round(float(recall_score(y, h, zero_division=0)), 5),
        "f1": round(float(f1_score(y, h, zero_division=0)), 5),
        "min_pred": round(float(p.min()), 5),
        "max_pred": round(float(p.max()), 5),
        "n_le_020": int((p <= 0.20).sum()),
        "n_ge_080": int((p >= 0.80).sum()),
        "reliability_10": reliability_bins(y, p, 10),
    }


def equal_coverage_comparison(y: np.ndarray, p_platt: np.ndarray, p_pchip: np.ndarray, covs=(0.10, 0.15, 0.25, 0.35)):
    out = {}
    for c in covs:
        half = c / 2.0
        entry = {}
        for nm, p in [("platt3", p_platt), ("anchored_pchip", p_pchip)]:
            lo = float(np.quantile(p, half))
            hi = float(np.quantile(p, 1.0 - half))
            sel = (p <= lo) | (p >= hi)
            low_m, high_m = p <= lo, p >= hi
            entry[nm] = {
                "thr_low": round(lo, 4),
                "thr_high": round(hi, 4),
                "n": int(sel.sum()),
                "coverage": round(float(sel.mean()), 4),
                "accuracy": round(float(accuracy_score(y[sel], p[sel] >= 0.5)), 4),
                "high_risk_prec": round(float(y[high_m].mean()), 4) if high_m.any() else None,
                "low_risk_miss_rate": round(float(y[low_m].mean()), 4) if low_m.any() else None,
            }
        out[f"cov_{int(round(c*100))}pct"] = entry
    return out


def select_alert_budget_thresholds(y_cal: np.ndarray, p_cal: np.ndarray, max_low_miss=0.20, max_high_fa=0.15):
    # Highest thr_low with P(y=1 | p <= thr_low) <= max_low_miss (min 50 rows)
    thr_low = 0.0
    for t in np.linspace(0.05, 0.50, 91):
        m = p_cal <= t
        if m.sum() >= 50 and float(y_cal[m].mean()) <= max_low_miss:
            thr_low = float(t)
    # Lowest thr_high with P(y=0 | p >= thr_high) <= max_high_fa (min 50 rows)
    thr_high = 1.0
    for t in np.linspace(0.95, 0.50, 91):
        m = p_cal >= t
        if m.sum() >= 50 and float(1.0 - y_cal[m].mean()) <= max_high_fa:
            thr_high = float(t)
    return thr_low, thr_high


def build_connected_components(rows: pd.DataFrame, U_p1: np.ndarray, has_ph: np.ndarray) -> np.ndarray:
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

    # 1. RescuerID equivalence
    first_by_res = {}
    for i, rid in enumerate(rows["RescuerID"].astype(str).tolist()):
        if rid in first_by_res:
            union(i, first_by_res[rid])
        else:
            first_by_res[rid] = i

    # 2. Visual near-duplicates on Photo-1 (cos >= 0.95)
    p_idx = np.flatnonzero(has_ph)
    Up = U_p1[p_idx].astype(np.float32)
    dup_pairs = 0
    for s in range(0, len(p_idx), 512):
        sims = Up[s:s + 512] @ Up.T
        rr, cc = np.where(sims >= 0.95)
        for r, c in zip(rr, cc):
            a, b = s + int(r), int(c)
            if b > a:
                union(p_idx[a], p_idx[b])
                dup_pairs += 1

    roots = np.array([find(i) for i in range(n)], dtype=np.int32)
    _, cc = np.unique(roots, return_inverse=True)
    print(f"  [CC Grouping] n={n:,} | rescuers={len(first_by_res):,} | visual_dup_pairs(cos>=0.95)={dup_pairs:,} | connected_components={len(np.unique(cc)):,}", flush=True)
    return cc


def fit_tfidf_text_pair(texts_tr: list[str], y_tr: np.ndarray, texts_all: list[str]):
    wv = TfidfVectorizer(analyzer=js_word_analyzer, max_features=1200, sublinear_tf=True, min_df=5)
    cv = TfidfVectorizer(analyzer=js_char_wb_analyzer, max_features=1000, sublinear_tf=True, min_df=5)
    Xw_tr = wv.fit_transform(texts_tr)
    Xc_tr = cv.fit_transform(texts_tr)
    clf = LogisticRegression(C=0.25, max_iter=500).fit(hstack([Xw_tr, Xc_tr]).tocsr(), y_tr)
    Xw_all = wv.transform(texts_all)
    Xc_all = cv.transform(texts_all)
    lg_all = clf.decision_function(hstack([Xw_all, Xc_all]).tocsr())
    nw = len(wv.vocabulary_)
    export = {
        "intercept": round(float(clf.intercept_[0]), 10),
        "word": {
            "vocab": {k: int(v) for k, v in sorted(wv.vocabulary_.items(), key=lambda kv: kv[1])},
            "idf": [round(float(x), 10) for x in wv.idf_],
            "coef": [round(float(x), 10) for x in clf.coef_[0, :nw]],
        },
        "char": {
            "vocab": {k: int(v) for k, v in sorted(cv.vocabulary_.items(), key=lambda kv: kv[1])},
            "idf": [round(float(x), 10) for x in cv.idf_],
            "coef": [round(float(x), 10) for x in clf.coef_[0, nw:]],
        },
    }
    return lg_all, export


def fit_inner_pipeline(
    X_tab, texts, U_p1, U_p13, cos12, aux13, has_ph, y, folds_arr, train_mask,
    inner_fold_ids, inter_idx, return_model=False,
):
    """Strictly fits EVERY supervised stage inside `train_mask` ONLY using inner folds `inner_fold_ids`.

    Returns:
      - cal_logits_tr: (sum(train_mask), 3) strictly inner-OOF [joint_first, joint_pooled, fusion_gbdt]
      - cal_y_tr:      (sum(train_mask),)
      - eval_fn(idx):  evaluates outer indices using full `train_mask`-fitted estimators
      - model_dict:    complete self-contained export JSON dict (when return_model=True)
    """
    n_tot = len(y)
    tr_idx = np.flatnonzero(train_mask)
    f_tr = folds_arr[tr_idx]

    # Stage 1: Inner cross-fitted (profile_tfidf_logit, profile_gbdt_logit, visual_pooled_logit)
    prof_tf_oof = np.zeros(n_tot, dtype=np.float64)
    prof_lg_oof = np.zeros(n_tot, dtype=np.float64)
    vis_lg_oof = np.zeros(n_tot, dtype=np.float64)

    for fi in inner_fold_ids:
        itr = np.flatnonzero(train_mask & (folds_arr != fi))
        iva = np.flatnonzero(train_mask & (folds_arr == fi))
        itr_ph = itr[has_ph[itr]]
        # Text TF-IDF strictly inside itr
        lg_all_tf, _ = fit_tfidf_text_pair([texts[i] for i in itr], y[itr], [texts[i] for i in iva])
        prof_tf_oof[iva] = lg_all_tf
        # Profile GBDT strictly inside itr (using tabular + training-only TF-IDF fold? Even cleaner: pure tabular + inside-itr TF-IDF!)
        tab_m = LGBMClassifier(
            n_estimators=120, learning_rate=0.04, num_leaves=13, min_child_samples=70,
            reg_lambda=6.0, colsample_bytree=0.8, random_state=42, n_jobs=4, verbose=-1,
        ).fit(X_tab[itr], y[itr])
        prof_lg_oof[iva] = tab_m.predict(X_tab[iva], raw_score=True)
        # Visual pooled classifier strictly inside itr_ph
        vis_m = LogisticRegression(C=0.5, max_iter=500).fit(U_p13[itr_ph], y[itr_ph])
        # Training-only no-photo visual fallback!
        if (has_ph[itr] == False).sum() >= 10:
            np_vis_def = float(logit(np.clip((y[itr[~has_ph[itr]]].sum() + 5.0 * y[itr].mean()) / ((~has_ph[itr]).sum() + 5.0), 0.02, 0.98)))
        else:
            np_vis_def = 0.0
        vis_lg_oof[iva] = np.where(has_ph[iva], vis_m.decision_function(U_p13[iva]), np_vis_def)

    # Blend profile tabular GBDT + TF-IDF text strictly inside train_mask
    prof_meta_tr = np.column_stack([prof_lg_oof[tr_idx], prof_tf_oof[tr_idx]])
    prof_comb_clf = LogisticRegression(C=0.5, max_iter=400).fit(prof_meta_tr, y[tr_idx])
    prof_comb_oof = np.zeros(n_tot, dtype=np.float64)
    prof_comb_oof[tr_idx] = prof_comb_clf.decision_function(prof_meta_tr)

    # Fit Stage-1 final models on ALL train_mask
    tr_ph = tr_idx[has_ph[tr_idx]]
    tr_noph = tr_idx[~has_ph[tr_idx]]
    tf_full_tr, tf_export = fit_tfidf_text_pair([texts[i] for i in tr_idx], y[tr_idx], texts)
    tab_full = LGBMClassifier(
        n_estimators=120, learning_rate=0.04, num_leaves=13, min_child_samples=70,
        reg_lambda=6.0, colsample_bytree=0.8, random_state=42, n_jobs=4, verbose=-1,
    ).fit(X_tab[tr_idx], y[tr_idx])
    tab_full_all = tab_full.predict(X_tab, raw_score=True)
    prof_comb_all = prof_comb_clf.decision_function(np.column_stack([tab_full_all, tf_full_tr]))

    vis_full = LogisticRegression(C=0.5, max_iter=500).fit(U_p13[tr_ph], y[tr_ph])
    if len(tr_noph) >= 10:
        no_photo_vis = float(logit(np.clip((y[tr_noph].sum() + 5.0 * y[tr_idx].mean()) / (len(tr_noph) + 5.0), 0.02, 0.98)))
    else:
        no_photo_vis = 0.0
    vis_full_all = np.where(has_ph, vis_full.decision_function(U_p13), no_photo_vis)

    age_i, cat_i, care_i = inter_idx

    def make_fusion_X(ids, pl, vl):
        age_x = X_tab[ids, age_i] * vl   # age_log
        cat_x = X_tab[ids, cat_i] * vl   # is_cat
        care_x = X_tab[ids, care_i] * vl  # care_done
        return np.column_stack([X_tab[ids], pl, vl, cos12[ids], aux13[ids], age_x, cat_x, care_x, pl * vl])

    # Stage 2: Inner cross-fitted [joint_first, joint_pooled, fusion_gbdt]
    st2_oof = np.zeros((n_tot, 3), dtype=np.float64)
    for fi in inner_fold_ids:
        itr = np.flatnonzero(train_mask & (folds_arr != fi))
        iva = np.flatnonzero(train_mask & (folds_arr == fi))
        itr_ph = itr[has_ph[itr]]
        j1 = LogisticRegression(C=0.5, max_iter=500).fit(np.column_stack([prof_comb_oof[itr_ph], U_p1[itr_ph]]), y[itr_ph])
        jp = LogisticRegression(C=0.5, max_iter=500).fit(np.column_stack([prof_comb_oof[itr_ph], U_p13[itr_ph]]), y[itr_ph])
        j1_va = np.where(has_ph[iva], j1.decision_function(np.column_stack([prof_comb_oof[iva], U_p1[iva]])), prof_comb_oof[iva])
        jp_va = np.where(has_ph[iva], jp.decision_function(np.column_stack([prof_comb_oof[iva], U_p13[iva]])), prof_comb_oof[iva])
        gb = LGBMClassifier(
            n_estimators=120, learning_rate=0.04, num_leaves=13, min_child_samples=70,
            reg_lambda=6.0, colsample_bytree=0.8, random_state=42, n_jobs=4, verbose=-1,
        ).fit(make_fusion_X(itr, prof_comb_oof[itr], vis_lg_oof[itr]), y[itr])
        gb_va = gb.predict(make_fusion_X(iva, prof_comb_oof[iva], vis_lg_oof[iva]), raw_score=True)
        st2_oof[iva] = np.column_stack([j1_va, jp_va, gb_va])

    # Fit Stage-2 final models on ALL train_mask
    j1_full = LogisticRegression(C=0.5, max_iter=500).fit(np.column_stack([prof_comb_oof[tr_ph], U_p1[tr_ph]]), y[tr_ph])
    jp_full = LogisticRegression(C=0.5, max_iter=500).fit(np.column_stack([prof_comb_oof[tr_ph], U_p13[tr_ph]]), y[tr_ph])
    gb_full = LGBMClassifier(
        n_estimators=120, learning_rate=0.04, num_leaves=13, min_child_samples=70,
        reg_lambda=6.0, colsample_bytree=0.8, random_state=42, n_jobs=4, verbose=-1,
    ).fit(make_fusion_X(tr_idx, prof_comb_oof[tr_idx], vis_lg_oof[tr_idx]), y[tr_idx])

    # Calibrators fitted strictly on inner-OOF `st2_oof[tr_idx]`
    platt = LogisticRegression(C=0.5, max_iter=400).fit(st2_oof[tr_idx], y[tr_idx])
    p_raw_cal = platt.predict_proba(st2_oof[tr_idx])[:, 1]
    px, py = fit_anchored_pchip(p_raw_cal, y[tr_idx])
    p_pchip_cal = eval_anchored_pchip(px, py, p_raw_cal)

    # Select calibrator strictly inside train_mask by inner-OOF log_loss + Brier
    ll_pl = log_loss(y[tr_idx], p_raw_cal) + brier_score_loss(y[tr_idx], p_raw_cal)
    ll_pc = log_loss(y[tr_idx], p_pchip_cal) + brier_score_loss(y[tr_idx], p_pchip_cal)
    sel_cal = "anchored_pchip" if ll_pc < ll_pl else "platt3"

    # Compute false-alert budget thresholds on inner-OOF calibration predictions
    p_sel_cal = p_pchip_cal if sel_cal == "anchored_pchip" else p_raw_cal
    thr_lo, thr_hi = select_alert_budget_thresholds(y[tr_idx], p_sel_cal, max_low_miss=0.20, max_high_fa=0.15)

    def eval_indices(ids):
        j1_e = np.where(has_ph[ids], j1_full.decision_function(np.column_stack([prof_comb_all[ids], U_p1[ids]])), prof_comb_all[ids])
        jp_e = np.where(has_ph[ids], jp_full.decision_function(np.column_stack([prof_comb_all[ids], U_p13[ids]])), prof_comb_all[ids])
        gb_e = gb_full.predict(make_fusion_X(ids, prof_comb_all[ids], vis_full_all[ids]), raw_score=True)
        M = np.column_stack([j1_e, jp_e, gb_e])
        p_pl = platt.predict_proba(M)[:, 1]
        p_pc = eval_anchored_pchip(px, py, p_pl)
        return p_pl, p_pc, M

    model_dict = None
    if return_model:
        model_dict = {
            "version": 5,
            "selected_calibration": sel_cal,
            "no_photo_visual_logit": round(no_photo_vis, 10),
            "profile_trees": export_trees(tab_full),
            "profile_tfidf": tf_export,
            "profile_combine": lin_dict(prof_comb_clf),
            "visual_pooled": lin_dict(vis_full),
            "joint_first": lin_dict(j1_full),
            "joint_pooled": lin_dict(jp_full),
            "fusion_trees": export_trees(gb_full),
            "platt3": lin_dict(platt),
            "anchored_pchip": {
                "knots_x": [round(float(x), 10) for x in px],
                "knots_y": [round(float(x), 10) for x in py],
            },
            "alert_budget_thresholds": {"thr_low_miss_le_20pct": round(thr_lo, 4), "thr_high_fa_le_15pct": round(thr_hi, 4)},
            "nominal_tiers": [0.25, 0.75],
        }
    return eval_indices, sel_cal, (thr_lo, thr_hi), model_dict


def subgroup_audit(rows: pd.DataFrame, y: np.ndarray, p: np.ndarray, cal_y=None, cal_p=None):
    cohorts = {
        "single_kitten_le4m": ((rows["Type"] == 2) & (rows["Age"] <= 4) & (rows["Quantity"] == 1)).to_numpy(),
        "litter_kitten_le4m": ((rows["Type"] == 2) & (rows["Age"] <= 4) & (rows["Quantity"] > 1)).to_numpy(),
        "single_puppy_le4m": ((rows["Type"] == 1) & (rows["Age"] <= 4) & (rows["Quantity"] == 1)).to_numpy(),
        "litter_puppy_le4m": ((rows["Type"] == 1) & (rows["Age"] <= 4) & (rows["Quantity"] > 1)).to_numpy(),
        "adult_cat_gt4m": ((rows["Type"] == 2) & (rows["Age"] > 4)).to_numpy(),
        "adult_dog_gt4m": ((rows["Type"] == 1) & (rows["Age"] > 4)).to_numpy(),
    }
    out = {}
    for nm, m in cohorts.items():
        if m.sum() < 20 or y[m].min() == y[m].max():
            continue
        yt, pt = y[m], p[m]
        h = (pt >= 0.5).astype(int)
        # Also compute recall under equal FPR <= 0.20 (using independent calibration slice if provided, else ROC quantile)
        if cal_y is not None and cal_p is not None:
            neg_scores = cal_p[cal_y == 0]
            thr_fpr20 = float(np.quantile(neg_scores, 0.80)) if len(neg_scores) >= 20 else 0.5
        else:
            thr_fpr20 = float(np.quantile(pt[yt == 0], 0.80))
        h20 = (pt >= thr_fpr20).astype(int)
        slope, intercept = calibration_slope_intercept(yt, pt)
        out[nm] = {
            "n": int(m.sum()),
            "pos": int(yt.sum()),
            "base_rate": round(float(yt.mean()), 4),
            "roc_auc": round(float(roc_auc_score(yt, pt)), 4),
            "pr_auc": round(float(average_precision_score(yt, pt)), 4),
            "brier": round(float(brier_score_loss(yt, pt)), 4),
            "log_loss": round(float(log_loss(yt, pt, labels=[0, 1])), 4),
            "cal_slope": slope,
            "recall_at_050": f"{int((h & (yt == 1)).sum())}/{int(yt.sum())}",
            "recall_rate_050": round(float(recall_score(yt, h, zero_division=0)), 4),
            "prec_at_050": round(float(precision_score(yt, h, zero_division=0)), 4),
            "thr_at_fpr20": round(thr_fpr20, 4),
            "recall_at_fpr20": round(float(recall_score(yt, h20, zero_division=0)), 4),
            "actual_fpr_at_fpr20": round(float((h20[yt == 0] == 1).mean()), 4),
        }
    return out


def run_adoption():
    t0 = time.time()
    print("\n=== ALL123-V2 STEP 3A: COMPLETE SELF-CONTAINED ADOPTION + NESTED CC CV ===", flush=True)
    rows = development_rows()
    y = (rows["AdoptionSpeed"].to_numpy() >= 3).astype(int)
    has_ph = rows["PhotoAmt"].to_numpy() > 0
    texts = (rows["Description"].fillna("").astype(str)).tolist()

    with np.load(PREV_D / "student_ns_caches.npz") as z:
        U_p1 = normalize(z["U_ad_p1"].astype(np.float64))
        U_p13 = normalize(z["U_ad_p13"].astype(np.float64))
        cos12 = z["gal_cos_12"].astype(np.float64)
    for mat in (U_p1, U_p13):
        np.testing.assert_array_equal(has_ph, np.linalg.norm(mat, axis=1) > 0)

    tab_df = build_rich_tabular(rows)
    prof_names = list(tab_df.columns)
    inter_idx = (prof_names.index("age_log"), prof_names.index("is_cat"), prof_names.index("care_done"))
    print(f"  [Tabular] d={len(prof_names)} | interaction indices age_log={inter_idx[0]}, is_cat={inter_idx[1]}, care_done={inter_idx[2]}", flush=True)
    X_tab = np.round(tab_df.to_numpy(dtype=np.float64), 4)

    photo_h = json.loads((PREV_B / "photo_model.json").read_text(encoding="utf-8"))["pecore_heads"]
    aux13 = expit(U_p1 @ np.asarray(photo_h["weights"][:13]).T + np.asarray(photo_h["biases"][:13]))
    aux13[:, 0] *= 100.0
    aux13[~has_ph] = 0.0

    # Strict connected components (RescuerID + visual duplicate photos cos>=0.95)
    cc = build_connected_components(rows, U_p1, has_ph)
    sgkf = StratifiedGroupKFold(n_splits=5)
    folds_cc = np.zeros(len(rows), dtype=int)
    for f, (_, va) in enumerate(sgkf.split(X_tab, y, cc)):
        folds_cc[va] = f
    assert rows.assign(f=folds_cc).groupby("RescuerID").f.nunique().max() == 1
    assert pd.Series(folds_cc).groupby(cc).nunique().max() == 1

    # Full strictly-nested 5-fold outer CV across all 12,760 rows!
    oof_platt = np.zeros(len(y), dtype=np.float64)
    oof_pchip = np.zeros(len(y), dtype=np.float64)
    fold_choices = []
    fold_thrs = []
    for f in range(5):
        tr_m = folds_cc != f
        va_idx = np.flatnonzero(folds_cc == f)
        inner_ids = [k for k in range(5) if k != f]
        eval_fn, sel_cal, thrs, _ = fit_inner_pipeline(
            X_tab, texts, U_p1, U_p13, cos12, aux13, has_ph, y, folds_cc, tr_m, inner_ids, inter_idx, return_model=False
        )
        p_pl, p_pc, _ = eval_fn(va_idx)
        oof_platt[va_idx] = p_pl
        oof_pchip[va_idx] = p_pc
        fold_choices.append(sel_cal)
        fold_thrs.append([round(thrs[0], 4), round(thrs[1], 4)])
        print(f"  Outer CC Fold {f} (n={len(va_idx):,}): Platt AUC={roc_auc_score(y[va_idx], p_pl):.5f} LL={log_loss(y[va_idx], p_pl):.5f} | PCHIP AUC={roc_auc_score(y[va_idx], p_pc):.5f} LL={log_loss(y[va_idx], p_pc):.5f} | sel={sel_cal} thr={fold_thrs[-1]}", flush=True)

    # Protocol 1: Reserved Confirmation Cohort (fold_cc == 0)
    conf_idx = np.flatnonzero(folds_cc == 0)
    dev_m = folds_cc != 0
    m_conf_pl = full_binary_metrics(y[conf_idx], oof_platt[conf_idx])
    m_conf_pc = full_binary_metrics(y[conf_idx], oof_pchip[conf_idx])

    # Protocol 2: Full 5-fold strictly nested metrics (12,760)
    m_oof_pl = full_binary_metrics(y, oof_platt)
    m_oof_pc = full_binary_metrics(y, oof_pchip)
    eq_cov = equal_coverage_comparison(y, oof_platt, oof_pchip)
    sub_pl = subgroup_audit(rows, y, oof_platt)
    sub_pc = subgroup_audit(rows, y, oof_pchip)

    # Fit final self-contained raw-input export on ALL 12,760 rows (using 5-fold inner cross-fitting!)
    eval_full_fn, final_cal, final_thrs, model_dict = fit_inner_pipeline(
        X_tab, texts, U_p1, U_p13, cos12, aux13, has_ph, y, folds_cc, np.ones(len(y), dtype=bool), [0, 1, 2, 3, 4], inter_idx, return_model=True
    )
    fit_pl, fit_pc, _ = eval_full_fn(np.arange(len(y)))
    extra_names = ["profile_logit", "visual_logit", "gal_cos_12", "student_paw1"] + [f"student_aux_{i}" for i in range(12)] + ["int_age_x_vis", "int_cat_x_vis", "int_care_x_vis", "int_prof_x_vis"]
    model_dict["profile_names"] = prof_names
    model_dict["feature_names"] = prof_names + extra_names
    fusion_splits = count_tree_splits(model_dict["fusion_trees"], model_dict["feature_names"])
    model_dict["missing_estimators_verified"] = {
        "has_profile_trees": True,
        "has_profile_tfidf": True,
        "has_visual_pooled": True,
        "has_joint_first": True,
        "has_joint_pooled": True,
        "has_no_photo_visual_logit": True,
        "visual_tree_splits": {k: v for k, v in fusion_splits.items() if "vis" in k},
    }
    (MODELS / "adoption_fusion_v5.json").write_text(json.dumps(model_dict, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    np.savez_compressed(
        AUDITS / "adoption_v5_private_oof.npz",
        pet=rows["PetID"].to_numpy(str), y=y, fold_cc=folds_cc, cc=cc,
        oof_platt=oof_platt, oof_pchip=oof_pchip,
        fitted_platt=fit_pl, fitted_pchip=fit_pc,
    )

    rep = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_dev": int(len(y)),
        "n_connected_components": int(len(np.unique(cc))),
        "n_rescuers": int(rows["RescuerID"].nunique()),
        "fully_nested_5fold_cc": {
            "platt3": m_oof_pl,
            "anchored_pchip": m_oof_pc,
            "fold_selected_calibration": fold_choices,
            "fold_alert_budget_thresholds": fold_thrs,
            "equal_coverage_comparison": eq_cov,
            "subgroups_platt3": sub_pl,
            "subgroups_anchored_pchip": sub_pc,
        },
        "reserved_confirmation_fold0": {
            "n_confirm": int(len(conf_idx)),
            "n_train": int(dev_m.sum()),
            "zero_rescuer_overlap": True,
            "zero_photo_dup_overlap": True,
            "platt3": m_conf_pl,
            "anchored_pchip": m_conf_pc,
        },
        "final_export": {
            "file": "models/adoption_fusion_v5.json",
            "kb": round((MODELS / "adoption_fusion_v5.json").stat().st_size / 1024.0, 1),
            "selected_calibration": final_cal,
            "alert_budget_thresholds": [round(final_thrs[0], 4), round(final_thrs[1], 4)],
            "fitted_platt_range": [round(float(fit_pl.min()), 5), round(float(fit_pl.max()), 5)],
            "fitted_pchip_range": [round(float(fit_pc.min()), 5), round(float(fit_pc.max()), 5)],
            "missing_estimators_verified": model_dict["missing_estimators_verified"],
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (AUDITS / "adoption_nested_audit.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"  >>> Nested 5F CC Platt3: AUC={m_oof_pl['roc_auc']:.5f} | LL={m_oof_pl['log_loss']:.5f} | Brier={m_oof_pl['brier']:.5f} | ECE={m_oof_pl['ece10']:.5f} | Slope={m_oof_pl['cal_slope']} | range=[{m_oof_pl['min_pred']},{m_oof_pl['max_pred']}] | <=0.20: {m_oof_pl['n_le_020']}", flush=True)
    print(f"  >>> Nested 5F CC PCHIP : AUC={m_oof_pc['roc_auc']:.5f} | LL={m_oof_pc['log_loss']:.5f} | Brier={m_oof_pc['brier']:.5f} | ECE={m_oof_pc['ece10']:.5f} | Slope={m_oof_pc['cal_slope']} | range=[{m_oof_pc['min_pred']},{m_oof_pc['max_pred']}] | <=0.20: {m_oof_pc['n_le_020']}", flush=True)
    print(f"  >>> Kittens@0.50 (Platt3): {sub_pl['single_kitten_le4m']['recall_at_050']} | Puppies@0.50: {sub_pl['single_puppy_le4m']['recall_at_050']}", flush=True)
    print(f"  >>> Export size: {rep['final_export']['kb']} KB | DONE in {rep['elapsed_s']}s", flush=True)


def run_shelters():
    t0 = time.time()
    print("\n=== ALL123-V2 STEP 3B: REBUILT SHELTER LANDMARKS (FIXED 15 CATEGORICALS + TRUE 30-DAY MATURITY) ===", flush=True)
    df = pd.read_parquet(REVIEW / "track2_loso_shelter/unified_8_shelters.parquet")
    years = json.loads((REVIEW / "best_model_2026-12-29_all4_apache2/offline_teachers/lever1_survival_report.json").read_text(encoding="utf-8"))["test_years"]
    df = df[df["shelter"].isin(years)].reset_index(drop=True)

    X, names = corrected_matrix(df)
    cat_active = {names[i]: int(X[:, i].sum()) for i in range(15)}
    # Note: unified_8_shelters.parquet folds 'public_assist' into 'confiscate_assist', so 14/15 schema cols are active.
    assert all(v > 0 for k, v in cat_active.items() if k != "intake_type_Public Assist"), f"Inactive categorical column found: {cat_active}"

    y = df["not_adopted_30d"].to_numpy(dtype=int)
    days = df["days"].to_numpy(dtype=np.float64)
    in_dt = pd.to_datetime(df["intake_date"], utc=True, errors="coerce")
    out_dt = pd.to_datetime(df["outcome_date"], utc=True, errors="coerce")
    boundary = df["shelter"].map(years).to_numpy()
    max_out_by_site = out_dt.groupby(df["shelter"]).transform("max")

    # True 30-day maturity:
    # - Training: intake_date + 30d strictly before Jan 1 of test_year AND observed outcome
    # - Mature test: year == test_year AND intake_date + 30d <= shelter_max_outcome_date AND observed outcome
    # - Calibration window: year == (test_year - 1) strictly mature (for causal Platt/temperature calibration!)
    mat_tr = ((in_dt + pd.Timedelta(days=30)).dt.year.to_numpy() < boundary) & out_dt.notna().to_numpy()
    mat_cal = (df["year"].to_numpy() == (boundary - 1)) & ((in_dt + pd.Timedelta(days=30)).dt.year.to_numpy() < boundary) & out_dt.notna().to_numpy()
    tr_precal = mat_tr & (~mat_cal)
    te_full = (df["year"].to_numpy() == boundary)
    te_mat = te_full & ((in_dt + pd.Timedelta(days=30)) <= max_out_by_site).to_numpy() & out_dt.notna().to_numpy()

    bundle = {
        "version": 2,
        "license": "6 US Municipal Public-Domain Shelters (Austin, Dallas, San Jose, Long Beach, Montgomery, Sonoma). US shelter models do NOT establish Malaysian PetFinder adoption accuracy.",
        "feature_names": names,
        "categorical_active_counts": cat_active,
        "defaults": {n: round(float(np.median(X[mat_tr, i])), 4) for i, n in enumerate(names)},
        "landmarks": {},
    }
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "disclaimer": "US municipal shelter data cannot establish Malaysian PetFinder.my adoption accuracy.",
        "categorical_active_counts": cat_active,
        "train_mature_rows": int(mat_tr.sum()),
        "test_year_full_rows": int(te_full.sum()),
        "test_year_30d_mature_rows": int(te_mat.sum()),
        "dropped_immature_test_rows": int((te_full & ~te_mat).sum()),
        "landmarks": {},
    }

    frozen_full = None
    frozen_mat = None
    for day in (0, 3, 7, 14):
        active = days >= day
        # 1. Fit causal pre-calibration model to tune Platt calibration strictly on mature test_year - 1
        m_pre = LGBMClassifier(
            n_estimators=85, learning_rate=0.06, num_leaves=15, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.85, random_state=42 + day, n_jobs=4, verbose=-1,
        ).fit(X[tr_precal & active], y[tr_precal & active])
        cal_mask = mat_cal & active
        cal_lg = m_pre.predict(X[cal_mask], raw_score=True)
        cal_lr = LogisticRegression(C=10.0, max_iter=300).fit(cal_lg[:, None], y[cal_mask])

        # 2. Fit final model on ALL mature training rows (strictly < Jan 1 of test_year)
        m_fin = LGBMClassifier(
            n_estimators=85, learning_rate=0.06, num_leaves=15, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.85, random_state=42 + day, n_jobs=4, verbose=-1,
        ).fit(X[mat_tr & active], y[mat_tr & active])
        trees = [export_tree_exact(t["tree_structure"]) for t in m_fin.booster_.dump_model()["tree_info"]]

        def score_idx(mask):
            raw_lg = m_fin.predict(X[mask], raw_score=True)
            p_raw = expit(raw_lg)
            p_cal = cal_lr.predict_proba(raw_lg[:, None])[:, 1]
            return p_raw, p_cal

        va_full_m = te_full & active
        va_mat_m = te_mat & active
        p_raw_f, p_cal_f = score_idx(va_full_m)
        p_raw_m, p_cal_m = score_idx(va_mat_m)
        # Verify exact parity on 500 mature rows
        chk_n = min(500, int(va_mat_m.sum()))
        p_chk_js = expit(eval_trees_raw(trees, X[va_mat_m][:chk_n]))
        max_diff = float(np.max(np.abs(p_chk_js - p_raw_m[:chk_n])))
        assert max_diff < 1e-6, f"Shelter day {day} parity error: {max_diff}"

        if day == 0:
            frozen_full_all = m_fin.predict_proba(X[te_full])[:, 1]
            frozen_mat_all = m_fin.predict_proba(X[te_mat])[:, 1]
        fr_m_act = frozen_mat_all[days[te_mat] >= day]
        fr_f_act = frozen_full_all[days[te_full] >= day]

        # Per-site AUC on strictly 30-day-mature active stays
        sites_m = df.loc[va_mat_m, "shelter"].to_numpy()
        y_m = y[va_mat_m]
        by_site = {}
        for sh in sorted(years.keys()):
            sm = sites_m == sh
            if sm.sum() >= 50 and y_m[sm].min() != y_m[sm].max():
                by_site[sh] = {
                    "n": int(sm.sum()),
                    "auc_updated": round(float(roc_auc_score(y_m[sm], p_raw_m[sm])), 4),
                    "auc_frozen_day0": round(float(roc_auc_score(y_m[sm], fr_m_act[sm])), 4),
                }

        splits = count_tree_splits(trees, names)
        bundle["landmarks"][f"day_{day}"] = {
            "day": day,
            "trees": trees,
            "platt_calibration": {"w": round(float(cal_lr.coef_[0, 0]), 6), "b": round(float(cal_lr.intercept_[0]), 6)},
        }
        report["landmarks"][f"day_{day}"] = {
            "max_tree_json_diff": round(max_diff, 8),
            "categorical_split_counts": {k: splits[k] for k in names[:15]},
            "mature_active_matched": {
                "frozen_day0": full_binary_metrics(y_m, fr_m_act),
                "updated_raw": full_binary_metrics(y_m, p_raw_m),
                "updated_calibrated": full_binary_metrics(y_m, p_cal_m),
                "by_site": by_site,
            },
            "full_test_year_active_comparison": {
                "frozen_day0_auc": round(float(roc_auc_score(y[va_full_m], fr_f_act)), 4),
                "updated_raw_auc": round(float(roc_auc_score(y[va_full_m], p_raw_f)), 4),
                "updated_raw_brier": round(float(brier_score_loss(y[va_full_m], p_raw_f)), 4),
                "updated_cal_ece10": round(ece_10(y[va_full_m], p_cal_f), 4),
                "n": int(va_full_m.sum()),
            },
        }
        print(
            f"  Day {day:2d} (mature n={len(y_m):,}) | Frozen AUC={roc_auc_score(y_m, fr_m_act):.4f} -> Updated AUC={roc_auc_score(y_m, p_raw_m):.4f} "
            f"| Brier={brier_score_loss(y_m, p_raw_m):.4f} | RawECE={ece_10(y_m, p_raw_m):.4f} -> CalECE={ece_10(y_m, p_cal_m):.4f} "
            f"| Dallas={by_site.get('Dallas Animal Services (TX)', {}).get('auc_updated')}",
            flush=True,
        )

    out_sh = MODELS / "shelter_survival_v2_day0_14.json"
    out_sh.write_text(json.dumps(bundle, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    report["json_kb"] = round(out_sh.stat().st_size / 1024.0, 1)
    report["elapsed_s"] = round(time.time() - t0, 1)
    (AUDITS / "shelter_landmarks_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  >>> Shelter v2 JSON: {report['json_kb']} KB | DONE in {report['elapsed_s']}s", flush=True)


def main():
    with threadpool_limits(limits=4):
        run_adoption()
        run_shelters()


if __name__ == "__main__":
    main()
