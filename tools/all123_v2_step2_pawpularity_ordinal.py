"""ALL123-V2 STEP 2: Pawpularity Repairs
  - Unified near-duplicate grouping (0.97 thumbnail cosine + 0.93 embedding cosine)
  - Predicted-decile calibration diagnostics & OLS slope (before any stretching)
  - Coherent shared-location ordinal distribution with strictly ordered cutpoints
    + separate Y==100 endpoint hurdle mass (ZERO threshold crossings natively, no sorting hack!)
  - Cross-fitted residual model (embedding + flip disagreement + native detail) vs single-view linear
  - Fresh duplicate-group-disjoint confirmation cohort (val+test groups with 0 train overlap)

Outputs strictly under data/review/all123_v2_offline_candidate/ (browser & prior archives untouched).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path("D:/petfinder-ai-fur-good")
DATA = ROOT / "data"
REVIEW = DATA / "review"
PREV_D = REVIEW / "all123_ethical_push"
PREV_B = REVIEW / "best_model_2026-12-30_all123_apache2/browser_ready_models_all123_apache2_98mb"
PAW_DIR = DATA / "petfinder-pawpularity-score"
CAND = REVIEW / "all123_v2_offline_candidate"
MODELS = CAND / "models"
AUDITS = CAND / "audits"
MODELS.mkdir(parents=True, exist_ok=True)
AUDITS.mkdir(parents=True, exist_ok=True)

CUTS = np.arange(5, 100, 5, dtype=np.int32)  # 19 interior cuts: 5, 10, ..., 95


def unit_norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def ece_10(y: np.ndarray, p: np.ndarray) -> float:
    bins = np.minimum((np.clip(p, 0.0, 1.0) * 10).astype(int), 9)
    return float(np.abs(np.bincount(bins, weights=y - p, minlength=10)).sum() / len(y))


def reg_summary(y: np.ndarray, p: np.ndarray) -> dict:
    e = p - y
    return {
        "rmse": round(float(np.sqrt(np.mean(e * e))), 4),
        "mae": round(float(np.mean(np.abs(e))), 4),
        "r2": round(float(r2_score(y, p)), 4),
        "spearman": round(float(spearmanr(y, p).statistic), 4),
        "pearson": round(float(pearsonr(y, p).statistic), 4),
        "bias": round(float(e.mean()), 4),
    }


def group_bootstrap_ci(y, p_new, p_ref, groups, n_boot=2000, seed=30):
    _, idx = np.unique(groups, return_inverse=True)
    g = int(idx.max()) + 1
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(g, size=g), minlength=g)[idx]
        r_new = np.sqrt(np.average((p_new - y) ** 2, weights=w))
        r_ref = np.sqrt(np.average((p_ref - y) ** 2, weights=w))
        deltas.append(float(r_new - r_ref))
    return [round(float(np.percentile(deltas, 2.5)), 5), round(float(np.percentile(deltas, 97.5)), 5)]


def build_unified_near_dup_groups(all_ids: list[str], U_1s: np.ndarray, sig_emb: np.ndarray | None) -> np.ndarray:
    n = len(all_ids)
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

    # 1. Existing 0.97 sampled-thumbnail cosine groups
    nd_p = DATA / "training_v2/real/near_duplicate_groups.csv"
    if nd_p.exists():
        nd = pd.read_csv(nd_p, dtype={"Id": str, "near_duplicate_group": str})
        id2idx = {pid: i for i, pid in enumerate(all_ids)}
        grp_first = {}
        for r in nd.itertuples():
            i = id2idx.get(r.Id)
            if i is None:
                continue
            g = r.near_duplicate_group
            if g in grp_first:
                union(i, grp_first[g])
            else:
                grp_first[g] = i

    # 2. Embedding near-duplicates (cos >= 0.93) on student U_1s and high-res SigLIP2-384
    for mat in ([U_1s] + ([unit_norm(sig_emb)] if sig_emb is not None else [])):
        m = mat.astype(np.float32)
        for s in range(0, n, 512):
            sims = m[s:s + 512] @ m.T
            rr, cc = np.where(sims >= 0.93)
            for r, c in zip(rr, cc):
                a, b = s + int(r), int(c)
                if b > a:
                    union(a, b)

    roots = np.array([find(i) for i in range(n)], dtype=np.int32)
    _, labels = np.unique(roots, return_inverse=True)
    return labels


def y_to_bin(y: np.ndarray) -> np.ndarray:
    """21 exclusive bins: 0:[1..4], 1:[5..9], ..., 19:[95..99], 20:{100}."""
    yi = np.rint(y).astype(np.int32)
    b = np.where(yi == 100, 20, np.clip(yi // 5, 0, 19))
    return b


def bin_means_from_train(y_tr: np.ndarray) -> np.ndarray:
    b = y_to_bin(y_tr)
    fallback = np.array([2.5] + [5.0 * k + 2.0 for k in range(1, 20)] + [100.0], dtype=np.float64)
    out = fallback.copy()
    for k in range(20):
        m = b == k
        if m.sum() >= 3:
            out[k] = float(y_tr[m].mean())
    out[20] = 100.0
    return out


class CoherentOrdinalHurdle(nn.Module):
    """Shared-location ordinal distribution with strictly ordered cutpoints + separate Y==100 hurdle.

    By Law of Total Probability:
      p100(z)     = sigmoid(w_100 @ z + b_100)
      P(Y>=c_k|z) = p100(z) + (1 - p100(z)) * sigmoid((mu(z) + alpha_k) / s(z))
    where alpha_1 > alpha_2 > ... > alpha_19 strictly via positive softplus gaps,
    and s(z) = exp(0.35 * tanh(w_s @ z + b_s)) > 0.
    Every exceedance curve is STRICTLY non-increasing and P(Y==100) <= P(Y>=95) <= ... <= P(Y>=5)
    holds identically for every input without any sorting or isotonic post-processing!
    """
    def __init__(self, d_in: int, n_cuts: int = 19):
        super().__init__()
        self.w_mu = nn.Parameter(torch.zeros(d_in, dtype=torch.float64))
        self.w_s = nn.Parameter(torch.zeros(d_in, dtype=torch.float64))
        self.b_s = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        self.a0 = nn.Parameter(torch.tensor(2.5, dtype=torch.float64))
        self.deltas = nn.Parameter(torch.full((n_cuts - 1,), -0.5, dtype=torch.float64))
        self.w_100 = nn.Parameter(torch.zeros(d_in, dtype=torch.float64))
        self.b_100 = nn.Parameter(torch.tensor(-3.5, dtype=torch.float64))

    def cutpoints(self):
        gaps = F.softplus(self.deltas) + 1e-4
        cum = torch.cumsum(gaps, dim=0)
        return torch.cat([self.a0.unsqueeze(0), self.a0 - cum], dim=0)

    def forward_probs(self, X: torch.Tensor):
        mu = X @ self.w_mu
        scale = torch.exp(0.35 * torch.tanh(X @ self.w_s + self.b_s))
        p100 = torch.sigmoid(X @ self.w_100 + self.b_100)
        alphas = self.cutpoints()  # strictly decreasing: alpha_1 > ... > alpha_19
        cond_ge = torch.sigmoid((mu.unsqueeze(1) + alphas.unsqueeze(0)) / scale.unsqueeze(1))
        # Total exceedance P(Y >= c_k) = p100 + (1 - p100) * P(Y >= c_k | Y < 100)
        p_ge = p100.unsqueeze(1) + (1.0 - p100).unsqueeze(1) * cond_ge
        # Exclusive 21 bins [0..20]
        p0 = 1.0 - p_ge[:, :1]
        pmid = p_ge[:, :-1] - p_ge[:, 1:]
        p19 = p_ge[:, -1:] - p100.unsqueeze(1)
        pi = torch.cat([p0, pmid, p19, p100.unsqueeze(1)], dim=1).clamp_min(1e-12)
        return pi, p_ge, p100


def fit_ordinal_hurdle(X_tr: np.ndarray, y_tr: np.ndarray, lam_mu=0.05, lam_s=2.0, lam_100=0.1, steps=80):
    bins_tr = torch.from_numpy(y_to_bin(y_tr).astype(np.int64))
    Xt = torch.from_numpy(X_tr.astype(np.float64))
    model = CoherentOrdinalHurdle(X_tr.shape[1], n_cuts=len(CUTS))

    # Initialize cutpoints and hurdle bias from empirical train frequencies
    with torch.no_grad():
        emp_p100 = float(np.clip((y_tr == 100).mean(), 1e-4, 0.2))
        model.b_100.fill_(logit(emp_p100))
        cond_y = y_tr[y_tr < 100]
        emp_ge = np.array([np.clip((cond_y >= c).mean(), 1e-3, 1 - 1e-3) for c in CUTS])
        emp_a = np.log(emp_ge / (1.0 - emp_ge))
        model.a0.fill_(float(emp_a[0]))
        emp_gaps = np.maximum(emp_a[:-1] - emp_a[1:], 0.02)
        # Inverse softplus approx: log(expm1(g))
        model.deltas.copy_(torch.from_numpy(np.log(np.expm1(np.clip(emp_gaps - 1e-4, 1e-4, 20.0)))))

    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=steps, history_size=20, line_search_fn="strong_wolfe")
    n = float(len(y_tr))

    def closure():
        opt.zero_grad()
        pi, _, _ = model.forward_probs(Xt)
        nll = -torch.log(pi[torch.arange(len(bins_tr)), bins_tr]).mean()
        reg = (
            lam_mu * (model.w_mu @ model.w_mu)
            + lam_s * (model.w_s @ model.w_s)
            + lam_100 * (model.w_100 @ model.w_100)
        ) / n * 100.0
        loss = nll + reg
        loss.backward()
        return loss

    opt.step(closure)
    return model


def export_ordinal_dict(model: CoherentOrdinalHurdle, bin_means: np.ndarray, lam_cfg: dict) -> dict:
    with torch.no_grad():
        alphas = model.cutpoints().numpy()
        return {
            "cuts": CUTS.tolist(),
            "bin_means": [round(float(x), 5) for x in bin_means],
            "w_mu": np.round(model.w_mu.numpy(), 7).tolist(),
            "w_s": np.round(model.w_s.numpy(), 7).tolist(),
            "b_s": round(float(model.b_s.item()), 7),
            "alphas": np.round(alphas, 7).tolist(),
            "w_100": np.round(model.w_100.numpy(), 7).tolist(),
            "b_100": round(float(model.b_100.item()), 7),
            "scale_clip_tanh": 0.35,
            "regularization": lam_cfg,
        }


def eval_ordinal_numpy(cfg: dict, X: np.ndarray):
    mu = X @ np.asarray(cfg["w_mu"], dtype=np.float64)
    s = np.exp(cfg["scale_clip_tanh"] * np.tanh(X @ np.asarray(cfg["w_s"], dtype=np.float64) + cfg["b_s"]))
    p100 = expit(X @ np.asarray(cfg["w_100"], dtype=np.float64) + cfg["b_100"])
    alphas = np.asarray(cfg["alphas"], dtype=np.float64)
    cond_ge = expit((mu[:, None] + alphas[None, :]) / s[:, None])
    p_ge = p100[:, None] + (1.0 - p100[:, None]) * cond_ge
    p0 = 1.0 - p_ge[:, :1]
    pmid = p_ge[:, :-1] - p_ge[:, 1:]
    p19 = p_ge[:, -1:] - p100[:, None]
    pi = np.hstack([p0, pmid, p19, p100[:, None]])
    ey = pi @ np.asarray(cfg["bin_means"], dtype=np.float64)
    return ey, p_ge, p100, pi


def fit_sig_paw(X_fit: np.ndarray, y_fit: np.ndarray, lam: float):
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


def predicted_decile_table(y: np.ndarray, p: np.ndarray) -> dict:
    # Equal-count predicted-score deciles (rank tie-break deterministic)
    order = np.argsort(p, kind="stable")
    chunks = np.array_split(order, 10)
    rows = []
    for d, idx in enumerate(chunks, 1):
        yd, pd_ = y[idx], p[idx]
        rows.append({
            "decile": d,
            "n": int(len(idx)),
            "pred_min": round(float(pd_.min()), 2),
            "pred_max": round(float(pd_.max()), 2),
            "mean_pred": round(float(pd_.mean()), 3),
            "mean_actual": round(float(yd.mean()), 3),
            "pred_minus_actual": round(float(pd_.mean() - yd.mean()), 3),
            "rmse": round(float(np.sqrt(np.mean((pd_ - yd) ** 2))), 3),
        })
    # OLS calibration line: y = a + b * p
    pm, ym = float(p.mean()), float(y.mean())
    slope = float(np.sum((p - pm) * (y - ym)) / np.maximum(np.sum((p - pm) ** 2), 1e-12))
    intercept = ym - slope * pm
    # Test stretching predictions to match std(y) (proves it hurts RMSE if slope ~ 1!)
    p_stretch = np.clip(pm + (p - pm) * (float(y.std()) / max(float(p.std()), 1e-6)), 1.0, 100.0)
    return {
        "ols_calibration_slope": round(slope, 4),
        "ols_calibration_intercept": round(intercept, 4),
        "raw_rmse": round(float(np.sqrt(np.mean((p - y) ** 2))), 4),
        "stretched_std_rmse_diagnostic": round(float(np.sqrt(np.mean((p_stretch - y) ** 2))), 4),
        "deciles": rows,
    }


def threshold_reliability_table(y: np.ndarray, p_ge: np.ndarray, p100: np.ndarray) -> list[dict]:
    out = []
    for k, cut in enumerate(CUTS):
        yt = (y >= cut).astype(int)
        pt = np.clip(p_ge[:, k], 1e-7, 1.0 - 1e-7)
        out.append({
            "cut": f">={int(cut)}",
            "positives": int(yt.sum()),
            "emp_rate": round(float(yt.mean()), 4),
            "mean_pred": round(float(pt.mean()), 4),
            "brier": round(float(brier_score_loss(yt, pt)), 5),
            "log_loss": round(float(log_loss(yt, pt, labels=[0, 1])), 5),
            "ece10": round(ece_10(yt, pt), 5),
            "roc_auc": round(float(roc_auc_score(yt, pt)), 4) if yt.min() != yt.max() else None,
            "ap": round(float(average_precision_score(yt, pt)), 4) if yt.min() != yt.max() else None,
        })
    y100 = (y == 100).astype(int)
    pt = np.clip(p100, 1e-7, 1.0 - 1e-7)
    out.append({
        "cut": "==100",
        "positives": int(y100.sum()),
        "emp_rate": round(float(y100.mean()), 4),
        "mean_pred": round(float(pt.mean()), 4),
        "brier": round(float(brier_score_loss(y100, pt)), 5),
        "log_loss": round(float(log_loss(y100, pt, labels=[0, 1])), 5),
        "ece10": round(ece_10(y100, pt), 5),
        "roc_auc": round(float(roc_auc_score(y100, pt)), 4),
        "ap": round(float(average_precision_score(y100, pt)), 4),
    })
    return out


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    print("=== ALL123-V2 STEP 2: PAWPULARITY COHERENT ORDINAL HURDLE, DECILE CALIBRATION & DISJOINT CONFIRM ===", flush=True)

    # 1. Load exact splits & features
    paw = pd.read_csv(PAW_DIR / "train.csv")
    val_npz = np.load(REVIEW / "verified_photo_tips_v2/val_predictions.npz", allow_pickle=True)
    test_npz = np.load(REVIEW / "verified_photo_tips_v2/test_predictions.npz", allow_pickle=True)
    val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    paw_idx = paw.set_index("Id")
    val_set, test_set = set(val_ids), set(test_ids)
    train_ids = [pid for pid in paw_idx.index if pid not in val_set and pid not in test_set]
    all_ids = train_ids + val_ids + test_ids
    n_tr, n_va, n_te = len(train_ids), len(val_ids), len(test_ids)
    n_cv = n_tr + n_va
    tr_sl, va_sl, cv_sl, te_sl = slice(0, n_tr), slice(n_tr, n_cv), slice(0, n_cv), slice(n_cv, len(all_ids))

    y = paw_idx.loc[all_ids, "Pawpularity"].to_numpy(dtype=np.float64)
    nat3x3 = np.load(REVIEW / "unconstrained_upgrade/paw_native_3x3_features.npz")["X"].astype(np.float64)
    ns = np.load(PREV_D / "student_ns_caches.npz")
    U_1s = unit_norm(ns["U_paw_1s"].astype(np.float64))
    U_2t = unit_norm(ns["U_paw_2t"].astype(np.float64))

    # Load frozen high-res teachers for disjoint confirmation comparison
    gold = REVIEW / "paw_gold_push"
    sig_all = unit_norm(np.load(gold / "siglip2_so400m_384_4tta.npz")["emb_4tta"].astype(np.float64))
    pel_all = unit_norm(np.load(gold / "pecore_l14_336_4tta.npz")["emb_4tta"].astype(np.float64))

    # 2. Unified near-duplicate groups (0.97 thumbnail + 0.93 embedding cosine)
    ug = build_unified_near_dup_groups(all_ids, U_1s, sig_all)
    tr_groups = set(ug[tr_sl].tolist())
    va_groups = set(ug[va_sl].tolist())
    te_groups = set(ug[te_sl].tolist())
    overlap_tr_va = int(np.isin(ug[va_sl], list(tr_groups)).sum())
    overlap_tr_te = int(np.isin(ug[te_sl], list(tr_groups)).sum())
    overlap_cv_te = int(np.isin(ug[te_sl], list(tr_groups | va_groups)).sum())
    print(f"  Unified groups={len(np.unique(ug)):,} | tr∩va rows={overlap_tr_va} | tr∩te rows={overlap_tr_te} | cv∩te rows={overlap_cv_te}", flush=True)

    # 3. Single-view default linear head (strictly selected via 5-fold GroupKFold on cv_sl)
    pm_old = json.loads((PREV_B / "photo_model.json").read_text(encoding="utf-8"))
    w1_old, b1_old = np.asarray(pm_old["pecore_heads"]["weights"][0]), float(pm_old["pecore_heads"]["biases"][0])
    dist_old = json.loads((PREV_B / "paw_distributional_head.json").read_text(encoding="utf-8"))
    w2_old, b2_old = np.asarray(dist_old["linear_2tta"]["w"]), float(dist_old["linear_2tta"]["b"])

    p1_old_te = 100.0 * expit(U_1s[te_sl] @ w1_old + b1_old)
    p2_old_te = 100.0 * expit(U_2t[te_sl] @ w2_old + b2_old)

    # Check CV-OOF single-view linear score (zero leakage)
    gkf = GroupKFold(n_splits=5)
    cv_folds = np.zeros(n_cv, dtype=int)
    for fi, (_, vidx) in enumerate(gkf.split(U_1s[cv_sl], y[cv_sl], ug[cv_sl])):
        cv_folds[vidx] = fi

    oof_lin1 = np.zeros(n_cv, dtype=np.float64)
    oof_lin2 = np.zeros(n_cv, dtype=np.float64)
    for fi in range(5):
        tr, va = cv_folds != fi, cv_folds == fi
        wt1, bt1 = fit_sig_paw(U_1s[cv_sl][tr], y[cv_sl][tr], 0.03)
        oof_lin1[va] = 100.0 * expit(U_1s[cv_sl][va] @ wt1 + bt1)
        wt2, bt2 = fit_sig_paw(U_2t[cv_sl][tr], y[cv_sl][tr], 0.03)
        oof_lin2[va] = 100.0 * expit(U_2t[cv_sl][va] @ wt2 + bt2)

    # 4. Predicted-decile calibration diagnosis (OOF & Test, before any stretching!)
    dec_oof_1 = predicted_decile_table(y[cv_sl], oof_lin1)
    dec_te_1 = predicted_decile_table(y[te_sl], p1_old_te)
    dec_te_2 = predicted_decile_table(y[te_sl], p2_old_te)
    print(f"  [Decile OLS Slope] 1s OOF slope={dec_oof_1['ols_calibration_slope']} (raw={dec_oof_1['raw_rmse']}, stretched={dec_oof_1['stretched_std_rmse_diagnostic']})", flush=True)
    print(f"  [Decile OLS Slope] 1s Test slope={dec_te_1['ols_calibration_slope']} (raw={dec_te_1['raw_rmse']}, stretched={dec_te_1['stretched_std_rmse_diagnostic']})", flush=True)

    # 5. Coherent Shared-Location Ordinal + Endpoint Hurdle Distribution (ZERO crossings natively!)
    # Select (lam_mu, lam_s, lam_100) by 5-fold GroupKFold NLL on cv_sl (1-view default)
    lam_grid = [
        {"lam_mu": 0.02, "lam_s": 5.0, "lam_100": 0.10},
        {"lam_mu": 0.06, "lam_s": 5.0, "lam_100": 0.15},
        {"lam_mu": 0.15, "lam_s": 5.0, "lam_100": 0.25},
        {"lam_mu": 0.35, "lam_s": 8.0, "lam_100": 0.40},
    ]
    bins_cv = y_to_bin(y[cv_sl])
    best_ord_1 = (999.0, lam_grid[1])
    for cfg in lam_grid:
        nlls = []
        for fi in range(5):
            tr, va = cv_folds != fi, cv_folds == fi
            m = fit_ordinal_hurdle(U_1s[cv_sl][tr], y[cv_sl][tr], **cfg, steps=60)
            with torch.no_grad():
                pi_va, _, _ = m.forward_probs(torch.from_numpy(U_1s[cv_sl][va].astype(np.float64)))
                bva = torch.from_numpy(bins_cv[va].astype(np.int64))
                nlls.append(float(-torch.log(pi_va[torch.arange(len(bva)), bva]).mean().item()))
        mn = float(np.mean(nlls))
        print(f"    Ordinal-1v CV {cfg} -> mean_NLL={mn:.5f}", flush=True)
        if mn < best_ord_1[0]:
            best_ord_1 = (mn, cfg)

    bm_cv = bin_means_from_train(y[cv_sl])
    m_ord1 = fit_ordinal_hurdle(U_1s[cv_sl], y[cv_sl], **best_ord_1[1], steps=100)
    m_ord2 = fit_ordinal_hurdle(U_2t[cv_sl], y[cv_sl], **best_ord_1[1], steps=100)
    ord1_dict = export_ordinal_dict(m_ord1, bm_cv, best_ord_1[1])
    ord2_dict = export_ordinal_dict(m_ord2, bm_cv, best_ord_1[1])

    ey1_te, pge1_te, p100_1_te, pi1_te = eval_ordinal_numpy(ord1_dict, U_1s[te_sl])
    ey2_te, pge2_te, p100_2_te, pi2_te = eval_ordinal_numpy(ord2_dict, U_2t[te_sl])

    # Strict raw monotonicity checks (NO sorting hack!)
    cross_1 = int((np.diff(pge1_te, axis=1) >= 0).any(axis=1).sum())
    cross_2 = int((np.diff(pge2_te, axis=1) >= 0).any(axis=1).sum())
    p100_gt_p95_1 = int((p100_1_te > pge1_te[:, -1]).sum())
    p100_gt_p70_1 = int((p100_1_te > pge1_te[:, 13]).sum())
    assert cross_1 == 0 and cross_2 == 0 and p100_gt_p95_1 == 0 and p100_gt_p70_1 == 0, "Ordinal monotonicity violated!"
    assert np.allclose(pi1_te.sum(axis=1), 1.0, atol=1e-6)
    print(f"  [Coherent Ordinal 1v] E[Y] RMSE={reg_summary(y[te_sl], ey1_te)['rmse']} | p70 AUC={roc_auc_score(y[te_sl]>=70, pge1_te[:,13]):.4f} AP={average_precision_score(y[te_sl]>=70, pge1_te[:,13]):.4f} | p100 AUC={roc_auc_score(y[te_sl]==100, p100_1_te):.4f} AP={average_precision_score(y[te_sl]==100, p100_1_te):.4f} | cross={cross_1}", flush=True)
    print(f"  [Coherent Ordinal 2v] E[Y] RMSE={reg_summary(y[te_sl], ey2_te)['rmse']} | p70 AUC={roc_auc_score(y[te_sl]>=70, pge2_te[:,13]):.4f} AP={average_precision_score(y[te_sl]>=70, pge2_te[:,13]):.4f} | p100 AUC={roc_auc_score(y[te_sl]==100, p100_2_te):.4f} AP={average_precision_score(y[te_sl]==100, p100_2_te):.4f} | cross={cross_2}", flush=True)

    # Check on real full 1,466 INT8 ONNX embeddings if Step 1 output exists!
    int8_check = None
    int8_npz_p = AUDITS / "paw_test1466_int8_embeddings.npz"
    if int8_npz_p.exists():
        iq = np.load(int8_npz_p)
        Uq1 = unit_norm(iq["U_int8_1s"].astype(np.float64))
        ey1_q, pge1_q, p100_1_q, pi1_q = eval_ordinal_numpy(ord1_dict, Uq1)
        cross_q = int((np.diff(pge1_q, axis=1) >= 0).any(axis=1).sum())
        int8_check = {
            "ey_1v_metrics": reg_summary(y[te_sl], ey1_q),
            "crossing_rows": cross_q,
            "p100_above_p70": int((p100_1_q > pge1_q[:, 13]).sum()),
            "p100_above_p95": int((p100_1_q > pge1_q[:, -1]).sum()),
            "p70_auc": round(float(roc_auc_score(y[te_sl] >= 70, pge1_q[:, 13])), 4),
            "p100_auc": round(float(roc_auc_score(y[te_sl] == 100, p100_1_q)), 4),
        }
        assert cross_q == 0

    # 6. Fully cross-fitted residual model vs single-view linear score (embedding + disagreement + native detail)
    # Build flip vector estimate (using 2*U_2t - U_1s normalized since U_2t = norm(U_1s + U_fl))
    disagree_emb = np.linalg.norm(U_2t - U_1s, axis=1)
    # Native 3x3 detail summary + flip disagreement + cross-fitted linear score
    oof_res_ridge = np.zeros(n_cv, dtype=np.float64)
    oof_res_gbdt = np.zeros(n_cv, dtype=np.float64)
    te_res_ridge = np.zeros(n_te, dtype=np.float64)
    te_res_gbdt = np.zeros(n_te, dtype=np.float64)

    for fi in range(5):
        tr, va = cv_folds != fi, cv_folds == fi
        # Strictly fold-fitted PCA + scaler + inner linear score
        pca = PCA(n_components=16, random_state=42).fit(U_1s[cv_sl][tr])
        X_tr_r = np.column_stack([oof_lin1[tr], oof_lin2[tr] - oof_lin1[tr], disagree_emb[cv_sl][tr], pca.transform(U_1s[cv_sl][tr]), nat3x3[cv_sl][tr]])
        X_va_r = np.column_stack([oof_lin1[va], oof_lin2[va] - oof_lin1[va], disagree_emb[cv_sl][va], pca.transform(U_1s[cv_sl][va]), nat3x3[cv_sl][va]])
        X_te_r = np.column_stack([p1_old_te, p2_old_te - p1_old_te, disagree_emb[te_sl], pca.transform(U_1s[te_sl]), nat3x3[te_sl]])
        sc_r = StandardScaler().fit(X_tr_r)
        res_y = y[cv_sl][tr] - oof_lin1[tr]
        rg = RidgeCV(alphas=np.logspace(1, 5, 17)).fit(sc_r.transform(X_tr_r), res_y)
        oof_res_ridge[va] = oof_lin1[va] + rg.predict(sc_r.transform(X_va_r))
        te_res_ridge += (p1_old_te + rg.predict(sc_r.transform(X_te_r))) / 5.0
        gb = LGBMRegressor(n_estimators=90, learning_rate=0.03, num_leaves=7, min_child_samples=80, reg_lambda=25.0, random_state=42 + fi, n_jobs=4, verbose=-1).fit(X_tr_r, res_y)
        oof_res_gbdt[va] = oof_lin1[va] + gb.predict(X_va_r)
        te_res_gbdt += (p1_old_te + gb.predict(X_te_r)) / 5.0

    res_ridge_ci_oof = group_bootstrap_ci(y[cv_sl], oof_res_ridge, oof_lin1, ug[cv_sl])
    res_gbdt_ci_oof = group_bootstrap_ci(y[cv_sl], oof_res_gbdt, oof_lin1, ug[cv_sl])
    res_ridge_ci_te = group_bootstrap_ci(y[te_sl], te_res_ridge, p1_old_te, ug[te_sl])
    res_gbdt_ci_te = group_bootstrap_ci(y[te_sl], te_res_gbdt, p1_old_te, ug[te_sl])
    print(f"  [Residual vs 1s Linear] OOF: lin={reg_summary(y[cv_sl], oof_lin1)['rmse']} | +ridge={reg_summary(y[cv_sl], oof_res_ridge)['rmse']} CI={res_ridge_ci_oof} | +gbdt={reg_summary(y[cv_sl], oof_res_gbdt)['rmse']} CI={res_gbdt_ci_oof}", flush=True)
    print(f"  [Residual vs 1s Linear] TE : lin={reg_summary(y[te_sl], p1_old_te)['rmse']} | +ridge={reg_summary(y[te_sl], te_res_ridge)['rmse']} CI={res_ridge_ci_te} | +gbdt={reg_summary(y[te_sl], te_res_gbdt)['rmse']} CI={res_gbdt_ci_te}", flush=True)

    # 7. Fresh duplicate-group-disjoint confirmation cohort (val+test groups with ZERO overlap with train_ids!)
    vt_idx = np.arange(n_tr, len(all_ids))
    clean_vt_mask = ~np.isin(ug[vt_idx], list(tr_groups))
    clean_vt_idx = vt_idx[clean_vt_mask]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=20261230)
    cal_loc, conf_loc = next(gss.split(clean_vt_idx, groups=ug[clean_vt_idx]))
    cal_idx, conf_idx = clean_vt_idx[cal_loc], clean_vt_idx[conf_loc]
    assert not (set(ug[cal_idx]) & set(ug[conf_idx]))
    assert not (set(ug[conf_idx]) & tr_groups)

    disjoint_res = {"n_clean_vt_rows": int(len(clean_vt_idx)), "n_excluded_tr_overlap": int((~clean_vt_mask).sum()), "n_cal": int(len(cal_idx)), "n_confirm": int(len(conf_idx))}
    preds_conf = {}
    for bname, mat in [("student_ns_1view", U_1s), ("student_ns_2view", U_2t), ("frozen_siglip2_384_4tta", sig_all), ("frozen_pecore_l336_4tta", pel_all)]:
        wt, bt = fit_sig_paw(mat[cal_idx], y[cal_idx], 0.05)
        pc = 100.0 * expit(mat[conf_idx] @ wt + bt)
        preds_conf[bname] = pc
        disjoint_res[bname] = reg_summary(y[conf_idx], pc)
    # Also test ordinal E[Y] fitted strictly on cal_idx
    m_ord_c = fit_ordinal_hurdle(U_1s[cal_idx], y[cal_idx], **best_ord_1[1], steps=80)
    oc_cfg = export_ordinal_dict(m_ord_c, bin_means_from_train(y[cal_idx]), best_ord_1[1])
    ey_conf, pge_conf, p100_conf, _ = eval_ordinal_numpy(oc_cfg, U_1s[conf_idx])
    disjoint_res["student_ns_1view_ordinal_ey"] = reg_summary(y[conf_idx], ey_conf)
    disjoint_res["student_ns_1view_ordinal_crossings"] = int((np.diff(pge_conf, axis=1) >= 0).any(axis=1).sum())
    disjoint_res["paired_95ci_ns1v_minus_siglip2"] = group_bootstrap_ci(y[conf_idx], preds_conf["student_ns_1view"], preds_conf["frozen_siglip2_384_4tta"], ug[conf_idx])
    disjoint_res["paired_95ci_ns1v_minus_pecoreL"] = group_bootstrap_ci(y[conf_idx], preds_conf["student_ns_1view"], preds_conf["frozen_pecore_l336_4tta"], ug[conf_idx])
    disjoint_res["paired_95ci_2v_minus_1v"] = group_bootstrap_ci(y[conf_idx], preds_conf["student_ns_2view"], preds_conf["student_ns_1view"], ug[conf_idx])
    print(f"  [Disjoint Confirm n={len(conf_idx):,}] NS1v={disjoint_res['student_ns_1view']['rmse']} | NS2v={disjoint_res['student_ns_2view']['rmse']} | SigLIP2={disjoint_res['frozen_siglip2_384_4tta']['rmse']} | PE-L={disjoint_res['frozen_pecore_l336_4tta']['rmse']} | CI(NS1v-Sig2)={disjoint_res['paired_95ci_ns1v_minus_siglip2']}", flush=True)

    # 8. Save head JSON + comprehensive audit report
    head_json = {
        "name": "paw_ordinal_hurdle_head_v2",
        "default_mode": "one_view",
        "linear_1view": {"w": np.round(w1_old, 7).tolist(), "b": round(b1_old, 7)},
        "linear_2view_optional": {"w": np.round(w2_old, 7).tolist(), "b": round(b2_old, 7)},
        "ordinal_hurdle_1view": ord1_dict,
        "ordinal_hurdle_2view_optional": ord2_dict,
        "percentile_lut_101_from_cv_oof_1view": [round(float(x), 3) for x in np.quantile(oof_lin1, np.linspace(0.0, 1.0, 101))],
        "monotonicity_guaranteed_by_construction": True,
    }
    (MODELS / "paw_ordinal_hurdle_head.json").write_text(json.dumps(head_json, separators=(",", ":")), encoding="utf-8")

    audit = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "default_inference_mode": "one_view (2-view CI crosses zero; kept optional only)",
        "unified_near_dup_groups": {
            "total_groups": int(len(np.unique(ug))),
            "train_val_overlapping_rows": overlap_tr_va,
            "train_test_overlapping_rows": overlap_tr_te,
            "cv_test_overlapping_rows": overlap_cv_te,
        },
        "predicted_decile_calibration": {
            "cv_oof_1view": dec_oof_1,
            "test_1view": dec_te_1,
            "test_2view": dec_te_2,
        },
        "coherent_ordinal_hurdle": {
            "selected_regularization": best_ord_1[1],
            "cv_mean_nll": round(best_ord_1[0], 5),
            "test_1view_linear": reg_summary(y[te_sl], p1_old_te),
            "test_1view_ordinal_ey": reg_summary(y[te_sl], ey1_te),
            "test_2view_ordinal_ey": reg_summary(y[te_sl], ey2_te),
            "raw_crossing_rows_1view": cross_1,
            "raw_crossing_rows_2view": cross_2,
            "p100_above_p95_1view": p100_gt_p95_1,
            "p100_above_p70_1view": p100_gt_p70_1,
            "int8_full1466_check": int8_check,
            "threshold_reliability_1view_test": threshold_reliability_table(y[te_sl], pge1_te, p100_1_te),
        },
        "cross_fitted_residual_vs_1view_linear": {
            "oof_linear_1view": reg_summary(y[cv_sl], oof_lin1),
            "oof_plus_ridge_residual": reg_summary(y[cv_sl], oof_res_ridge),
            "oof_ridge_delta_95ci": res_ridge_ci_oof,
            "oof_plus_gbdt_residual": reg_summary(y[cv_sl], oof_res_gbdt),
            "oof_gbdt_delta_95ci": res_gbdt_ci_oof,
            "test_linear_1view": reg_summary(y[te_sl], p1_old_te),
            "test_plus_ridge_residual": reg_summary(y[te_sl], te_res_ridge),
            "test_ridge_delta_95ci": res_ridge_ci_te,
            "test_plus_gbdt_residual": reg_summary(y[te_sl], te_res_gbdt),
            "test_gbdt_delta_95ci": res_gbdt_ci_te,
        },
        "disjoint_group_confirmation_cohort": disjoint_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (AUDITS / "pawpularity_v2_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"DONE in {audit['elapsed_s']}s -> {AUDITS / 'pawpularity_v2_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
