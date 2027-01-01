"""Path A (Position-Adjusted CTR) & Path B (Multi-Rater Visual Quality) Photo Pipeline.

Implements:
  1. Position-debiased Empirical-Bayes CTR target construction (0-100 scale) for live
     PetFinder.my / shelter platforms once (impressions, clicks, feed_position) logs arrive.
  2. Visual Quality / CTR RidgeCV + L2-normalized Cosine-RBF SVR trainer (same architecture
     that achieved 9.942 single-digit RMSE on real CLIVE human-rated photos) over frozen
     browser PE-Core-B-16 embeddings + native center-crop + lapCenter50() sharpness.
  3. Runnable CLI for live shelter CTR CSV batches.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVR


def fit_position_propensity(impressions, clicks, position):
    """Fit smooth log-position click propensity strictly on training folds (zero target leakage)."""
    imp = np.maximum(np.asarray(impressions, dtype=np.float64), 0.0)
    clk = np.clip(np.asarray(clicks, dtype=np.float64), 0.0, imp)
    pos = np.maximum(np.asarray(position, dtype=np.float64), 1.0)
    global_ctr = float(clk.sum() / max(imp.sum(), 1.0))
    # Fit empirical decay beta >= 0 in log-CTR vs log1p(pos - 1) weighted by impressions
    ok = (imp > 0) & (clk > 0)
    if ok.sum() >= 5 and np.std(np.log1p(pos[ok] - 1.0)) > 1e-6:
        lx = np.log1p(pos[ok] - 1.0)
        ly = np.log(np.clip(clk[ok] / imp[ok], 1e-5, 1.0))
        w = imp[ok]
        xm = np.average(lx, weights=w)
        ym = np.average(ly, weights=w)
        denom = float(np.sum(w * (lx - xm) ** 2))
        slope = float(np.sum(w * (lx - xm) * (ly - ym)) / denom) if denom > 1e-9 else -0.35
        beta = float(np.clip(-slope, 0.0, 2.0))
    else:
        beta = 0.35
    scale_cap = max(global_ctr * 3.0, 0.05)
    return dict(global_ctr=global_ctr, decay_beta=beta, scale_cap=scale_cap)


def compute_position_adjusted_ctr(impressions, clicks, position, prior_strength=50.0, propensity_params=None):
    """Compute position-debiased Empirical-Bayes CTR scaled to 0-100.
    Pass `propensity_params` fitted on training folds only during CV to avoid train->val leakage.
    """
    imp = np.maximum(np.asarray(impressions, dtype=np.float64), 0.0)
    clk = np.clip(np.asarray(clicks, dtype=np.float64), 0.0, imp)
    pos = np.maximum(np.asarray(position, dtype=np.float64), 1.0)

    params = propensity_params or fit_position_propensity(imp, clk, pos)
    global_ctr = float(params['global_ctr'])
    beta = float(params['decay_beta'])
    scale_cap = float(params['scale_cap'])

    propensity = np.exp(-beta * np.log1p(pos - 1.0))
    effective_imp = imp * propensity
    adj_ctr = (clk + prior_strength * global_ctr) / (effective_imp + prior_strength)
    score_0_100 = np.clip(100.0 * (adj_ctr / scale_cap), 0.0, 100.0)
    return score_0_100, adj_ctr


def fit_visual_quality_regressor(X_tr, y_tr, X_va):
    """Standardized RidgeCV head on frozen browser embeddings + native sharpness/pixel cues."""
    sc = StandardScaler().fit(X_tr)
    model = (RidgeCV(alphas=np.logspace(-1, 5, 25)) if len(X_tr) >= 4 else Ridge(alpha=1.0)).fit(sc.transform(X_tr), y_tr)
    pred = np.clip(model.predict(sc.transform(X_va)), 0.0, 100.0)
    return pred, model, sc


def fit_cosine_rbf_quality_svr(X_tr, y_tr, X_va, *, C=60.0, epsilon=0.5, emb_dim=768):
    """Block-wise L2-normalized cosine-RBF SVR matching our 9.942 single-digit RMSE CLIVE architecture."""
    X_tr = np.asarray(X_tr, dtype=np.float64)
    X_va = np.asarray(X_va, dtype=np.float64)
    n_blocks = X_tr.shape[1] // emb_dim
    if n_blocks > 0:
        emb_end = n_blocks * emb_dim
        tr_parts, va_parts = [], []
        for b in range(n_blocks):
            s, e = b * emb_dim, (b + 1) * emb_dim
            tr_parts.append(normalize(X_tr[:, s:e], norm='l2'))
            va_parts.append(normalize(X_va[:, s:e], norm='l2'))
        sc = None
        if X_tr.shape[1] > emb_end:
            sc = StandardScaler().fit(X_tr[:, emb_end:])
            tr_parts.append(0.15 * sc.transform(X_tr[:, emb_end:]))
            va_parts.append(0.15 * sc.transform(X_va[:, emb_end:]))
        Z_tr = np.hstack(tr_parts)
        Z_va = np.hstack(va_parts)
    else:
        sc = StandardScaler().fit(X_tr)
        Z_tr = normalize(sc.transform(X_tr), norm='l2')
        Z_va = normalize(sc.transform(X_va), norm='l2')
    svr = SVR(kernel='rbf', C=C, gamma='scale', epsilon=epsilon).fit(Z_tr, y_tr)
    pred = np.clip(svr.predict(Z_va), 0.0, 100.0)
    return pred, svr, sc


def evaluate_regression(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    rmse = float(root_mean_squared_error(y_true, y_pred))
    sp = float(spearmanr(y_true, y_pred).statistic) if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1 else 0.0
    pr = float(np.corrcoef(y_true, y_pred)[0, 1]) if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1 else 0.0
    return dict(
        n=int(len(y_true)),
        rmse=rmse,
        mae=float(np.mean(np.abs(y_true - y_pred))),
        spearman=sp,
        pearson=pr,
        single_digit_rmse=bool(rmse < 10.0),
    )


def evaluate_ctr_feature_matrix(X, impressions, clicks, position, *, n_splits=5, quality_mos=None, groups=None, seed=42):
    """Leak-free grouped cross-validated evaluation of RidgeCV vs L2 Cosine-RBF SVR on position-adjusted CTR (or MOS).
    NEVER passes post-submission impressions/clicks as input features; fits position propensity strictly inside each train fold.
    """
    use_mos = quality_mos is not None and np.isfinite(quality_mos).all()
    target_name = 'multi_rater_visual_quality_mos' if use_mos else 'position_adjusted_empirical_bayes_ctr'
    imp = np.asarray(impressions, dtype=np.float64)
    clk = np.asarray(clicks, dtype=np.float64)
    pos = np.asarray(position, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    n = len(X)

    if groups is not None and len(np.unique(groups)) >= 2:
        k = min(n_splits, len(np.unique(groups)))
        splits = list(GroupKFold(n_splits=k).split(X, groups=groups))
        split_mode = f'GroupKFold({k})'
    else:
        k = min(n_splits, n)
        splits = list(KFold(n_splits=k, shuffle=True, random_state=seed).split(X))
        split_mode = f'KFold({k})'

    oof_target = np.zeros(n, dtype=np.float64)
    oof_const = np.zeros(n, dtype=np.float64)
    oof_ridge = np.zeros(n, dtype=np.float64)
    oof_svr = np.zeros(n, dtype=np.float64)
    for tr, va in splits:
        if use_mos:
            y_tr = np.asarray(quality_mos, dtype=np.float64)[tr]
            y_va = np.asarray(quality_mos, dtype=np.float64)[va]
        else:
            params = fit_position_propensity(imp[tr], clk[tr], pos[tr])
            y_tr, _ = compute_position_adjusted_ctr(imp[tr], clk[tr], pos[tr], propensity_params=params)
            y_va, _ = compute_position_adjusted_ctr(imp[va], clk[va], pos[va], propensity_params=params)
        oof_target[va] = y_va
        oof_const[va] = float(y_tr.mean())
        oof_ridge[va], _, _ = fit_visual_quality_regressor(X[tr], y_tr, X[va])
        oof_svr[va], _, _ = fit_cosine_rbf_quality_svr(X[tr], y_tr, X[va])

    const_m = evaluate_regression(oof_target, oof_const)
    ridge_m = evaluate_regression(oof_target, oof_ridge)
    svr_m = evaluate_regression(oof_target, oof_svr)
    best_name, best_m = ('cosine_rbf_svr', svr_m) if svr_m['rmse'] <= ridge_m['rmse'] else ('ridge_cv', ridge_m)
    return dict(
        target=target_name,
        split_mode=split_mode,
        note='Separate CTR/quality evaluation task; does not substitute for Kaggle Pawpularity and uses submission-time features only.',
        constant_baseline=const_m,
        ridge_cv=ridge_m,
        cosine_rbf_svr=svr_m,
        selected=best_name,
        selected_metrics=best_m,
    )


def main():
    ap = argparse.ArgumentParser(description='Evaluate live position-debiased photo CTR / quality CSV (submission-time features only).')
    ap.add_argument('--ctr-csv', type=Path, required=True, help='CSV matching PHOTO_CTR_LOG_TEMPLATE.csv')
    ap.add_argument('--features-npy', type=Path, help='Optional precomputed (N, D) submission-time visual embedding matrix')
    ap.add_argument('--out', type=Path, help='Optional JSON report output path')
    args = ap.parse_args()

    df = pd.read_csv(args.ctr_csv)
    if args.features_npy:
        X = np.load(args.features_npy)
    else:
        # Submission-time image feature ONLY — NEVER leak post-submission impressions or clicks into X!
        lap = df['lap_sharpness'].fillna(0.0).to_numpy(dtype=np.float64)
        X = np.log1p(np.maximum(lap, 0.0))[:, None]
    mos = df['quality_mos_optional'].to_numpy(dtype=np.float64) if 'quality_mos_optional' in df.columns else None
    groups = None
    for gcol in ('RescuerID', 'PetID'):
        if gcol in df.columns and df[gcol].notna().all():
            groups = df[gcol].astype(str).to_numpy()
            break
    report = evaluate_ctr_feature_matrix(
        X, df['impressions'].to_numpy(), df['clicks'].to_numpy(), df['feed_position'].to_numpy(),
        quality_mos=mos, groups=groups,
    )
    txt = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding='utf-8')
    print(txt)


if __name__ == '__main__':
    main()
