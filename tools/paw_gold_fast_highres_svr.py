"""Fast BLAS-Precomputed 5-Fold RBF-SVR + RBF/Laplacian KernelRidge + Ridge Benchmark
on the cached 4-view TTA Apache-2.0 High-Res embeddings:
  - google/siglip2-so400m-patch14-384 (384x384, 1152d, 4-view TTA)
  - timm/PE-Core-L-14-336 (336x336, 1024d, 4-view TTA)
  - PE-Core-B-16 (224x224, 768d) + SigLIP2-base (224x224, 768d) + 3x3 native sharpness

Precomputing D2 = ||a||^2 + ||b||^2 - 2 A @ B.T via multi-core BLAS makes
SVR(kernel='precomputed') 100% mathematically identical to SVR(kernel='rbf')
while running ~40x faster on high-dimensional embeddings, AND lets us also fit
exact MSE-optimizing RBF KernelRidge directly!

Strictly zero-leak protocol:
  - Untouched test set: exact n=1,466 test_ids from verified_photo_tips_v2
  - CV pool: n=8,446 stratified into shared folds_5_8446.npy
  - Every scaler, hyperparameter, and SLSQP weight is fitted strictly on 5-fold OOF.
"""
import json, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT = Path("D:/petfinder-ai-fur-good")
PAW_DIR = ROOT / "data/petfinder-pawpularity-score"
TIPS_V2 = ROOT / "data/review/verified_photo_tips_v2"
COACH_V1 = ROOT / "data/review/track2_photo_coaching"
UP = ROOT / "data/review/unconstrained_upgrade"
DEST = ROOT / "data/review/paw_gold_push"


def l2n(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def eval_paw(yt, yp):
    yp = np.clip(yp, 1.0, 100.0)
    return {
        "rmse": round(float(root_mean_squared_error(yt, yp)), 4),
        "mae": round(float(mean_absolute_error(yt, yp)), 4),
        "r2": round(float(r2_score(yt, yp)), 4),
        "spearman": round(float(spearmanr(yt, yp).statistic), 4),
        "pearson": round(float(pearsonr(yt, yp).statistic), 4),
    }


def sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1, keepdims=True).T
    d2 = a2 + b2 - 2.0 * (A @ B.T)
    np.maximum(d2, 0.0, out=d2)
    return d2


def run_5fold_block(tag: str, X_cv: np.ndarray, y_cv: np.ndarray, X_te: np.ndarray, folds: np.ndarray):
    t0 = time.time()
    n_cv, d = X_cv.shape
    n_te = len(X_te)

    # Precompute scaled matrices & squared Euclidean distance matrices ONCE per fold!
    fold_data = []
    oof_ridge = np.zeros(n_cv, dtype=np.float64)
    te_ridge = np.zeros(n_te, dtype=np.float64)
    alphas_r = np.logspace(0.5, 5.0, 28)

    for f in range(5):
        tr, va = folds != f, folds == f
        sc = StandardScaler().fit(X_cv[tr])
        Xtr = sc.transform(X_cv[tr]).astype(np.float64)
        Xva = sc.transform(X_cv[va]).astype(np.float64)
        Xte = sc.transform(X_te).astype(np.float64)

        m_r = RidgeCV(alphas=alphas_r).fit(Xtr, y_cv[tr])
        oof_ridge[va] = np.clip(m_r.predict(Xva), 1.0, 100.0)
        te_ridge += np.clip(m_r.predict(Xte), 1.0, 100.0) / 5.0

        # Exact RBF gamma='scale' = 1 / (d * Xtr.var()) = 1/d since StandardScaler gives var=1
        gamma_scale = 1.0 / float(d * Xtr.var())
        d2_tr = sq_dists(Xtr, Xtr)
        d2_va = sq_dists(Xva, Xtr)
        d2_te = sq_dists(Xte, Xtr)
        fold_data.append((tr, va, gamma_scale, d2_tr, d2_va, d2_te))

    # 1. RBF-SVR sweep (exact precomputed RBF kernel)
    best_svr = (999.0, None, None, None, None)
    for gmult in (0.5, 1.0, 1.5):
        K_cache = [
            (tr, va, np.exp(-(gs * gmult) * d2_tr), np.exp(-(gs * gmult) * d2_va), np.exp(-(gs * gmult) * d2_te))
            for (tr, va, gs, d2_tr, d2_va, d2_te) in fold_data
        ]
        for c in (8.0, 14.0, 22.0, 32.0):
            oof_s = np.zeros(n_cv, dtype=np.float64)
            te_s = np.zeros(n_te, dtype=np.float64)
            for tr, va, Ktr, Kva, Kte in K_cache:
                m = SVR(kernel="precomputed", C=c, epsilon=0.5, cache_size=500).fit(Ktr, y_cv[tr])
                oof_s[va] = np.clip(m.predict(Kva), 1.0, 100.0)
                te_s += np.clip(m.predict(Kte), 1.0, 100.0) / 5.0
            r = float(root_mean_squared_error(y_cv, oof_s))
            if r < best_svr[0]:
                best_svr = (r, gmult, c, oof_s, te_s)

        # 2. Exact MSE-optimizing RBF KernelRidge (reuses same K_cache!)
        if gmult == 0.5:
            best_krr = (999.0, None, None, None, None)
        for alpha in (0.15, 0.35, 0.7, 1.4, 3.0):
            oof_k = np.zeros(n_cv, dtype=np.float64)
            te_k = np.zeros(n_te, dtype=np.float64)
            for tr, va, Ktr, Kva, Kte in K_cache:
                m = KernelRidge(kernel="precomputed", alpha=alpha).fit(Ktr, y_cv[tr])
                oof_k[va] = np.clip(m.predict(Kva), 1.0, 100.0)
                te_k += np.clip(m.predict(Kte), 1.0, 100.0) / 5.0
            r = float(root_mean_squared_error(y_cv, oof_k))
            if r < best_krr[0]:
                best_krr = (r, gmult, alpha, oof_k, te_k)

    r_ridge = float(root_mean_squared_error(y_cv, oof_ridge))
    print(
        f"  [{tag:28s}] ({time.time()-t0:4.1f}s) | 5f OOF: Ridge={r_ridge:.4f} | "
        f"RBF-SVR(g*{best_svr[1]:g},C={best_svr[2]:g})={best_svr[0]:.4f} | "
        f"RBF-KRR(g*{best_krr[1]:g},a={best_krr[2]:g})={best_krr[0]:.4f}",
        flush=True,
    )
    return (oof_ridge, te_ridge), (best_svr[3], best_svr[4]), (best_krr[3], best_krr[4])


def main():
    t0 = time.time()
    paw = pd.read_csv(PAW_DIR / "train.csv")
    val_npz = np.load(TIPS_V2 / "val_predictions.npz", allow_pickle=True)
    test_npz = np.load(TIPS_V2 / "test_predictions.npz", allow_pickle=True)
    val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    paw_idx = paw.set_index("Id")
    train_ids = [pid for pid in paw_idx.index if pid not in set(val_ids) and pid not in set(test_ids)]
    all_ids = train_ids + val_ids + test_ids
    n_cv = len(train_ids) + len(val_ids)
    cv_sl, te_sl = slice(0, n_cv), slice(n_cv, len(all_ids))
    y = paw_idx.loc[all_ids, "Pawpularity"].to_numpy(dtype=np.float64)
    y_cv, y_te = y[cv_sl], y[te_sl]
    folds = np.load(DEST / "folds_5_8446.npy")

    z_sig = np.load(DEST / "siglip2_so400m_384_4tta.npz")
    sig400_4, sig400_f, sig400_p, sig400_c = z_sig["emb_4tta"], z_sig["emb_full"], z_sig["emb_pad"], z_sig["emb_crop"]
    z_pe = np.load(DEST / "pecore_l14_336_4tta.npz")
    pel_4, pel_f, pel_p, pel_c = z_pe["emb_4tta"], z_pe["emb_full"], z_pe["emb_pad"], z_pe["emb_crop"]

    peb = l2n(np.load(COACH_V1 / "paw_pecore_gpu_cache.npz")["emb_full"].astype(np.float32))
    sigb = l2n(np.load(UP / "frozen_siglip_paw_224.npz")["emb"].astype(np.float32))
    nat = np.load(UP / "paw_native_3x3_features.npz")["X"].astype(np.float32)

    X_sig400_mv = np.hstack([sig400_4, sig400_p - sig400_f, sig400_c - sig400_f])
    X_pel_mv = np.hstack([pel_4, pel_p - pel_f, pel_c - pel_f])
    X_large_both = np.hstack([sig400_4, pel_4, nat])
    X_all4 = np.hstack([sig400_4, pel_4, peb, sigb, nat])

    print("=== FAST BLAS 5-FOLD (n=8,446) RIDGE + RBF-SVR + RBF-KRR BENCHMARK ===", flush=True)
    oof_dict, te_dict = {}, {}
    for tag, X in [
        ("siglip2_so400m_384_4tta", sig400_4),
        ("siglip2_so400m_384_multiview", X_sig400_mv),
        ("pecore_l14_336_4tta", pel_4),
        ("pecore_l14_336_multiview", X_pel_mv),
        ("large_both_384_336_nat", X_large_both),
        ("all4_apache2_backbones_nat", X_all4),
    ]:
        (or_, tr_), (os_, ts_), (ok_, tk_) = run_5fold_block(tag, X[cv_sl], y_cv, X[te_sl], folds)
        oof_dict[f"{tag}_ridge"], te_dict[f"{tag}_ridge"] = or_, tr_
        oof_dict[f"{tag}_svr"], te_dict[f"{tag}_svr"] = os_, ts_
        oof_dict[f"{tag}_krr"], te_dict[f"{tag}_krr"] = ok_, tk_

    names = list(oof_dict.keys())
    O = np.column_stack([oof_dict[k] for k in names])
    T = np.column_stack([te_dict[k] for k in names])
    res = minimize(
        lambda w: root_mean_squared_error(y_cv, O @ (np.maximum(w, 0) / (np.maximum(w, 0).sum() + 1e-12))),
        np.ones(len(names)) / len(names),
        bounds=[(0, 1)] * len(names),
        method="SLSQP",
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w_opt = np.maximum(res.x, 0)
    w_opt /= w_opt.sum()
    oof_ens = O @ w_opt
    te_ens = T @ w_opt

    print("\n=== UNTOUCHED TEST SCORECARD (n=1,466) — HIGH-RES APACHE-2.0 FROZEN 4-TTA ===", flush=True)
    summary = {}
    for k in names:
        ev_cv = round(float(root_mean_squared_error(y_cv, oof_dict[k])), 4)
        ev_te = eval_paw(y_te, te_dict[k])
        summary[k] = {"oof_5fold_rmse": ev_cv, "test": ev_te}
        print(f"  {k:36s}: 5f_OOF={ev_cv:.4f} | TEST RMSE={ev_te['rmse']:.4f} | Sp={ev_te['spearman']:.4f} | R2={ev_te['r2']:.4f}", flush=True)

    ev_ens_cv = round(float(root_mean_squared_error(y_cv, oof_ens)), 4)
    ev_ens_te = eval_paw(y_te, te_ens)
    summary["apache2_highres_kernel_ensemble"] = {"oof_5fold_rmse": ev_ens_cv, "test": ev_ens_te}
    print(
        f"\n>>> HIGH-RES APACHE-2.0 ENSEMBLE: 5f_OOF={ev_ens_cv:.4f} | UNTOUCHED TEST RMSE={ev_ens_te['rmse']:.4f} | "
        f"MAE={ev_ens_te['mae']:.3f} | Sp={ev_ens_te['spearman']:.4f} | Pr={ev_ens_te['pearson']:.4f} | R2={ev_ens_te['r2']:.4f}",
        flush=True,
    )
    print("    OOF weights:", {k: round(float(v), 4) for k, v in zip(names, w_opt) if v > 0.005}, flush=True)

    np.savez_compressed(
        DEST / "highres_svr_ridge_oofs.npz",
        folds=folds, y_cv=y_cv, y_te=y_te,
        **{f"oof_{k}": oof_dict[k] for k in names},
        **{f"te_{k}": te_dict[k] for k in names},
        oof_ens=oof_ens, te_ens=te_ens,
    )
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "license": "100% Apache-2.0 (SigLIP2-SO400M-384 + PE-Core-L-14-336 + SigLIP2-B-224 + PE-Core-B-224)",
        "n_cv_5fold": n_cv,
        "n_test_untouched": len(test_ids),
        "oof_weights": {k: round(float(v), 4) for k, v in zip(names, w_opt)},
        "results": summary,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (DEST / "highres_svr_report.json").write_text(json.dumps(out, indent=2))
    print(f"DONE in {out['elapsed_s']}s -> {DEST / 'highres_svr_report.json'}", flush=True)


if __name__ == "__main__":
    main()
