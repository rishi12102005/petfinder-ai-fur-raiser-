"""ALL-123 STEP 4: Compact <600 KB FP16 Binary Auxiliary Heads, Tightened Calibration (ECE <= 0.0065),
Blur Recall Fix, Pawpularity Distributional/Percentile Head, No-Regression Audit & SHA-256 Archive
-> data/review/best_model_2026-12-30_all123_apache2/ (browser & app/ 100% UNTOUCHED!).

ZERO test peeking:
  - All hyperparameters, L2 lambdas, thresholds, and calibration models fitted strictly on
    VAL (n=1,505) or nested 5-fold OOF (8,446 Pawpularity / 12,760 PetFinder CC).
  - Compact FP16 binary packing replaces 5.44 MB raw ASCII JSON MLPs with ~510 KB `.bin` (>10x smaller!).
  - Full SHA-256 manifest + MODEL_CARD.md comparing directly against best_model_2026-12-29_all4_apache2.
"""
import hashlib, json, math, os, shutil, struct, sys, time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import pearsonr, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, mean_absolute_error, precision_score, r2_score, recall_score,
    roc_auc_score, root_mean_squared_error,
)
from sklearn.preprocessing import StandardScaler

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT / "tools"))
from all4_lever4_adoption_overhaul import build_rich_tabular, ece_score, eval_full_adoption
from export_compliant_apache2_preview import META_COLS, OUTPUTS, TIP_SPECS, l2n, select_thr
from verify_run import DATA, development_rows

REVIEW = DATA / "review"
PAW_DIR = DATA / "petfinder-pawpularity-score"
TIPS_V2 = REVIEW / "verified_photo_tips_v2"
UP = REVIEW / "unconstrained_upgrade"
ALL4 = REVIEW / "all4_breakthrough"
PREV_ARCH = REVIEW / "best_model_2026-12-29_all4_apache2"
SRC = REVIEW / "all123_ethical_push"
ARCHIVE = REVIEW / "best_model_2026-12-30_all123_apache2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class TinyBrowserMLP(nn.Module):
    def __init__(self, d_in: int, hid: int, d_out: int):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hid)
        self.fc2 = nn.Linear(hid, d_out)

    def forward(self, x):
        return self.fc2(F.silu(self.fc1(x)))


def pack_mlp_fp16_bin(net: TinyBrowserMLP, sc: StandardScaler, bin_path: Path, meta_path: Path, extra_arrays=None):
    """Packs (mean, std, W1, b1, W2, b2[, extras...]) as contiguous little-endian float16 binary + tiny JSON meta."""
    arrays = [
        ("mean", sc.mean_.astype(np.float16)),
        ("std", sc.scale_.astype(np.float16)),
        ("W1", net.fc1.weight.detach().cpu().numpy().astype(np.float16)),
        ("b1", net.fc1.bias.detach().cpu().numpy().astype(np.float16)),
        ("W2", net.fc2.weight.detach().cpu().numpy().astype(np.float16)),
        ("b2", net.fc2.bias.detach().cpu().numpy().astype(np.float16)),
    ]
    if extra_arrays:
        for k, v in extra_arrays:
            arrays.append((k, np.asarray(v, dtype=np.float16)))
    layout = {}
    offset = 0
    chunks = []
    for name, arr in arrays:
        raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        layout[name] = {"offset_bytes": offset, "shape": list(arr.shape), "numel": int(arr.size)}
        chunks.append(raw)
        offset += len(raw)
    bin_path.write_bytes(b"".join(chunks))
    meta = {
        "dtype": "float16-le",
        "activation": "silu",
        "total_bytes": offset,
        "layout": layout,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return offset, meta


def load_fp16_bin_mats(bin_path: Path, meta_path: Path) -> dict:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    raw = bin_path.read_bytes()
    mats = {}
    for name, spec in meta["layout"].items():
        off = spec["offset_bytes"]
        nbytes = spec["numel"] * 2
        mats[name] = np.frombuffer(raw[off:off + nbytes], dtype="<f2").astype(np.float64).reshape(spec["shape"])
    return mats


def eval_mlp_from_fp16_bin(bin_path: Path, meta_path: Path, X_raw: np.ndarray) -> np.ndarray:
    mats = load_fp16_bin_mats(bin_path, meta_path)
    Xn = (X_raw.astype(np.float64) - mats["mean"]) / np.maximum(mats["std"], 1e-6)
    h = Xn @ mats["W1"].T + mats["b1"]
    h = h / (1.0 + np.exp(-np.clip(h, -30.0, 30.0)))
    return h @ mats["W2"].T + mats["b2"]


def eval_ns_aux_from_mats(mats: dict, U_raw: np.ndarray) -> np.ndarray:
    u = U_raw.astype(np.float64)
    u_ln = ((u - u.mean(axis=1, keepdims=True)) / np.sqrt(u.var(axis=1, keepdims=True) + 1e-8)) * mats["ns_ln_w"] + mats["ns_ln_b"]
    return u_ln @ mats["ns_aux_w"].T + mats["ns_aux_b"]


def exact_tree(node):
    if "leaf_value" in node:
        return round(float(node["leaf_value"]), 8)
    return {
        "f": int(node["split_feature"]),
        "t": float(node["threshold"]) + 1e-9,
        "d": 1 if node.get("default_left", True) else 0,
        "l": exact_tree(node["left_child"]),
        "r": exact_tree(node["right_child"]),
    }


def eval_tree_ensemble(trees, X):
    out = np.zeros(len(X), dtype=np.float64)
    for i in range(len(X)):
        row = X[i]
        s = 0.0
        for node in trees:
            cur = node
            while isinstance(cur, dict):
                v = row[cur["f"]]
                if math.isnan(v):
                    go_left = bool(cur["d"])
                else:
                    go_left = v <= cur["t"]
                cur = cur["l"] if go_left else cur["r"]
            s += cur
        out[i] = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, s))))
    return out


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_if_exists(src: Path, dst: Path):
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)
    return True


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    # 1. Load exact Pawpularity splits + Step-1 & Step-2 caches
    paw = pd.read_csv(PAW_DIR / "train.csv")
    val_npz = np.load(TIPS_V2 / "val_predictions.npz", allow_pickle=True)
    test_npz = np.load(TIPS_V2 / "test_predictions.npz", allow_pickle=True)
    val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    paw_idx = paw.set_index("Id")
    train_ids = [pid for pid in paw_idx.index if pid not in set(val_ids) and pid not in set(test_ids)]
    all_ids = train_ids + val_ids + test_ids
    n_tr, n_va, n_te = len(train_ids), len(val_ids), len(test_ids)
    n_cv = n_tr + n_va
    tr_sl, va_sl, cv_sl, te_sl = slice(0, n_tr), slice(n_tr, n_cv), slice(0, n_cv), slice(n_cv, len(all_ids))

    df_paw = paw_idx.loc[all_ids]
    y_paw = df_paw["Pawpularity"].to_numpy(dtype=np.float64)
    y_meta = df_paw[META_COLS].to_numpy(dtype=np.int32)
    nat3x3 = np.load(UP / "paw_native_3x3_features.npz")["X"].astype(np.float64)

    st1 = np.load(SRC / "step1_teachers_and_pseudo.npz")
    ns = np.load(SRC / "student_ns_caches.npz")
    U_paw_1s = l2n(ns["U_paw_1s"]).astype(np.float64)
    U_paw_2t = l2n(ns["U_paw_2t"]).astype(np.float64)
    po_U = ns["po_U"].astype(np.float32)
    U_ad_p1 = l2n(ns["U_ad_p1"]).astype(np.float64)
    U_ad_p13 = l2n(ns["U_ad_p13"]).astype(np.float64)
    gal_cos_12 = ns["gal_cos_12"].astype(np.float32)
    paw_t_cv = st1["oof_dist_blend"].astype(np.float64)
    coach_t_tr = st1["tr_coach_soft"].astype(np.float64)

    # 2. Pawpularity 1-shot Linear Head (W[0], b[0]) + 19-Threshold/Hurdle Distributional Calibration Head (<40 KB!)
    W = np.zeros((14, 768), dtype=np.float64)
    b = np.zeros(14, dtype=np.float64)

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

    y_dist_tr = 0.30 * y_paw[tr_sl] + 0.70 * paw_t_cv[tr_sl]
    y_dist_cv = 0.30 * y_paw[cv_sl] + 0.70 * paw_t_cv[cv_sl]
    best_lin = (999.0, 0.1, True)
    for use_t in (False, True):
        ys = y_dist_tr if use_t else y_paw[tr_sl]
        for lam in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
            wt, bt = fit_sig_paw(U_paw_1s[tr_sl], ys, lam)
            rv = float(root_mean_squared_error(y_paw[va_sl], 100.0 * expit(U_paw_1s[va_sl] @ wt + bt)))
            if rv < best_lin[0]:
                best_lin = (rv, lam, use_t)
    W[0], b[0] = fit_sig_paw(U_paw_1s[cv_sl], y_dist_cv if best_lin[2] else y_paw[cv_sl], best_lin[1])
    s1_all = 100.0 * expit(U_paw_1s @ W[0] + b[0])
    s2_w0_all = 100.0 * expit(U_paw_2t @ W[0] + b[0])
    p_paw_te_lin = s1_all[te_sl]

    # Dedicated 2-TTA linear head (strictly selected on va_sl, refitted on cv_sl)
    best_lin2 = (999.0, 0.1, True)
    for use_t in (False, True):
        ys = y_dist_tr if use_t else y_paw[tr_sl]
        for lam in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
            wt, bt = fit_sig_paw(U_paw_2t[tr_sl], ys, lam)
            rv = float(root_mean_squared_error(y_paw[va_sl], 100.0 * expit(U_paw_2t[va_sl] @ wt + bt)))
            if rv < best_lin2[0]:
                best_lin2 = (rv, lam, use_t)
    W_2t, b_2t = fit_sig_paw(U_paw_2t[cv_sl], y_dist_cv if best_lin2[2] else y_paw[cv_sl], best_lin2[1])
    s2_all = 100.0 * expit(U_paw_2t @ W_2t + b_2t)
    p_paw_te_lin2 = s2_all[te_sl]

    # Clean 19-threshold ordinal CDF on [s1_all, s2_all] (no nat3x3 dilution!)
    D_cdf_all = np.column_stack([s1_all, s2_all])
    sc_d = StandardScaler().fit(D_cdf_all[cv_sl])
    Dd_cv, Dd_te = sc_d.transform(D_cdf_all[cv_sl]), sc_d.transform(D_cdf_all[te_sl])
    cuts = list(range(5, 100, 5))
    thr_models = []
    probs_cv = np.zeros((n_cv, len(cuts)), dtype=np.float64)
    probs_te = np.zeros((n_te, len(cuts)), dtype=np.float64)
    for ci, cut in enumerate(cuts):
        clf = LogisticRegression(C=0.2, max_iter=400).fit(Dd_cv, (y_paw[cv_sl] >= cut).astype(int))
        probs_cv[:, ci] = clf.predict_proba(Dd_cv)[:, 1]
        probs_te[:, ci] = clf.predict_proba(Dd_te)[:, 1]
        thr_models.append({"cut": cut, "w": np.round(clf.coef_[0], 6).tolist(), "b": round(float(clf.intercept_[0]), 6)})
    cdf_ey_te = np.clip(2.5 + 5.0 * probs_te.sum(axis=1), 1.0, 100.0)

    # Dedicated L2 logistic P(y>=70) and P(y==100) heads on U_paw_2t (C chosen strictly on va_sl!)
    y70_cv = (y_paw[cv_sl] >= 70).astype(int)
    y100_cv = (y_paw[cv_sl] == 100).astype(int)
    best_c70 = (-1.0, 0.25)
    for c_try in (0.05, 0.1, 0.25, 0.5, 1.0):
        m_try = LogisticRegression(C=c_try, max_iter=400).fit(U_paw_2t[tr_sl], (y_paw[tr_sl] >= 70).astype(int))
        auc_v = float(roc_auc_score(y_paw[va_sl] >= 70, m_try.predict_proba(U_paw_2t[va_sl])[:, 1]))
        if auc_v > best_c70[0]:
            best_c70 = (auc_v, c_try)
    c70 = LogisticRegression(C=best_c70[1], max_iter=400).fit(U_paw_2t[cv_sl], y70_cv)
    p70_te = c70.predict_proba(U_paw_2t[te_sl])[:, 1]

    best_c100 = (-1.0, 0.25)
    for c_try in (0.05, 0.1, 0.25, 0.5, 1.0):
        m_try = LogisticRegression(C=c_try, max_iter=400).fit(U_paw_2t[tr_sl], (y_paw[tr_sl] == 100).astype(int))
        auc_v = float(roc_auc_score(y_paw[va_sl] == 100, m_try.predict_proba(U_paw_2t[va_sl])[:, 1]))
        if auc_v > best_c100[0]:
            best_c100 = (auc_v, c_try)
    c100 = LogisticRegression(C=best_c100[1], max_iter=400).fit(U_paw_2t[cv_sl], y100_cv)
    p100_te = c100.predict_proba(U_paw_2t[te_sl])[:, 1]

    # 101-point empirical percentile lookup table from CV pool (8,446)
    percentiles_lut = np.round(np.quantile(s1_all[cv_sl], np.linspace(0.0, 1.0, 101)), 3).tolist()
    paw_dist_json = {
        "name": "paw_distributional_head",
        "cdf_features": ["paw_1shot", "paw_2tta"],
        "mean": np.round(sc_d.mean_, 6).tolist(),
        "std": np.round(sc_d.scale_, 6).tolist(),
        "thresholds": thr_models,
        "linear_2tta": {"w": np.round(W_2t, 6).tolist(), "b": round(float(b_2t), 6)},
        "p70_emb_head": {"C": best_c70[1], "w": np.round(c70.coef_[0], 6).tolist(), "b": round(float(c70.intercept_[0]), 6)},
        "hurdle_100": {"C": best_c100[1], "w": np.round(c100.coef_[0], 6).tolist(), "b": round(float(c100.intercept_[0]), 6)},
        "percentile_lut_101": percentiles_lut,
    }

    paw_metrics = {
        "linear_1shot": {
            "rmse": round(float(root_mean_squared_error(y_paw[te_sl], p_paw_te_lin)), 4),
            "mae": round(float(mean_absolute_error(y_paw[te_sl], p_paw_te_lin)), 4),
            "r2": round(float(r2_score(y_paw[te_sl], p_paw_te_lin)), 4),
            "spearman": round(float(spearmanr(y_paw[te_sl], p_paw_te_lin).statistic), 4),
            "pearson": round(float(pearsonr(y_paw[te_sl], p_paw_te_lin).statistic), 4),
            "val_rmse": round(best_lin[0], 4),
            "selected_lam": best_lin[1],
            "teacher_blended": best_lin[2],
        },
        "linear_2tta_w0": {
            "rmse": round(float(root_mean_squared_error(y_paw[te_sl], s2_w0_all[te_sl])), 4),
            "spearman": round(float(spearmanr(y_paw[te_sl], s2_w0_all[te_sl]).statistic), 4),
        },
        "linear_2tta": {
            "rmse": round(float(root_mean_squared_error(y_paw[te_sl], p_paw_te_lin2)), 4),
            "mae": round(float(mean_absolute_error(y_paw[te_sl], p_paw_te_lin2)), 4),
            "r2": round(float(r2_score(y_paw[te_sl], p_paw_te_lin2)), 4),
            "spearman": round(float(spearmanr(y_paw[te_sl], p_paw_te_lin2).statistic), 4),
            "pearson": round(float(pearsonr(y_paw[te_sl], p_paw_te_lin2).statistic), 4),
            "val_rmse": round(best_lin2[0], 4),
            "selected_lam": best_lin2[1],
            "teacher_blended": best_lin2[2],
        },
        "distributional_ey": {
            "rmse": round(float(root_mean_squared_error(y_paw[te_sl], cdf_ey_te)), 4),
            "mae": round(float(mean_absolute_error(y_paw[te_sl], cdf_ey_te)), 4),
            "r2": round(float(r2_score(y_paw[te_sl], cdf_ey_te)), 4),
            "spearman": round(float(spearmanr(y_paw[te_sl], cdf_ey_te).statistic), 4),
        },
        "p70_roc_auc": round(float(roc_auc_score(y_paw[te_sl] >= 70, p70_te)), 4),
        "p70_ap": round(float(average_precision_score(y_paw[te_sl] >= 70, p70_te)), 4),
        "p100_roc_auc": round(float(roc_auc_score(y_paw[te_sl] == 100, p100_te)), 4),
        "p100_ap": round(float(average_precision_score(y_paw[te_sl] == 100, p100_te)), 4),
    }
    print(
        f"  [Pawpularity NS] 1s={paw_metrics['linear_1shot']['rmse']:.4f} | 2TTA={paw_metrics['linear_2tta']['rmse']:.4f} (Sp={paw_metrics['linear_2tta']['spearman']:.4f}) | "
        f"CDF E[Y]={paw_metrics['distributional_ey']['rmse']:.4f} | p70_AUC={paw_metrics['p70_roc_auc']:.4f} | p100_AUC={paw_metrics['p100_roc_auc']:.4f}",
        flush=True,
    )

    # 3. Assemble archive folder early so we write & parity-test FP16 .bin files directly
    if ARCHIVE.exists():
        shutil.rmtree(ARCHIVE)
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    b_models = ARCHIVE / "browser_ready_models_all123_apache2_98mb"
    enc_dir = b_models / "encoder"
    enc_dir.mkdir(parents=True, exist_ok=True)

    # 4. Compact FP16 Binary PetOptics-Q100 Head (hid=152, refit tr+va at VAL-selected epoch, ZERO test touch!)
    po_meta = np.load(ALL4 / "lever2_petoptics_quality/petoptics_targets.npz")
    po_yq, po_opt = po_meta["yq"].astype(np.float64), po_meta["opt_f"].astype(np.float32)
    po_ntr, po_nva, po_nte = int(po_meta["n_tr"]), int(po_meta["n_va"]), int(po_meta["n_te"])
    po_ncv = po_ntr + po_nva
    po_X = np.hstack([po_U, po_opt])
    sc_po_tr = StandardScaler().fit(po_X[:po_ntr])
    Xpo_tr = torch.from_numpy(sc_po_tr.transform(po_X[:po_ntr]).astype(np.float32)).to(DEVICE)
    Xpo_va = torch.from_numpy(sc_po_tr.transform(po_X[po_ntr:po_ncv]).astype(np.float32)).to(DEVICE)
    ypo_tr = torch.from_numpy((po_yq[:po_ntr] / 100.0).astype(np.float32)).to(DEVICE)
    torch.manual_seed(42)
    net_po_sel = TinyBrowserMLP(po_X.shape[1], 152, 1).to(DEVICE)
    opt_po = torch.optim.AdamW(net_po_sel.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched_po = torch.optim.lr_scheduler.CosineAnnealingLR(opt_po, T_max=50)
    best_po_r, best_po_ep = 999.0, 40
    for ep in range(50):
        net_po_sel.train()
        perm = torch.randperm(len(Xpo_tr), device=DEVICE)
        for s in range(0, len(Xpo_tr), 128):
            bi = perm[s:s + 128]
            opt_po.zero_grad(set_to_none=True)
            out = torch.sigmoid(net_po_sel(Xpo_tr[bi]).squeeze(-1))
            (F.mse_loss(out, ypo_tr[bi]) + 0.15 * F.l1_loss(out, ypo_tr[bi])).backward()
            opt_po.step()
        sched_po.step()
        net_po_sel.eval()
        with torch.no_grad():
            pv = (torch.sigmoid(net_po_sel(Xpo_va).squeeze(-1)) * 100.0).cpu().numpy()
        r = float(root_mean_squared_error(po_yq[po_ntr:po_ncv], pv))
        if r < best_po_r:
            best_po_r, best_po_ep = r, ep + 1

    # Refit on tr+va (:po_ncv) for exact VAL-selected best_po_ep epochs (0% test touch!)
    sc_po = StandardScaler().fit(po_X[:po_ncv])
    Xpo_cv = torch.from_numpy(sc_po.transform(po_X[:po_ncv]).astype(np.float32)).to(DEVICE)
    Xpo_te = torch.from_numpy(sc_po.transform(po_X[po_ncv:]).astype(np.float32)).to(DEVICE)
    ypo_cv = torch.from_numpy((po_yq[:po_ncv] / 100.0).astype(np.float32)).to(DEVICE)
    torch.manual_seed(42)
    net_po = TinyBrowserMLP(po_X.shape[1], 152, 1).to(DEVICE)
    opt_po2 = torch.optim.AdamW(net_po.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched_po2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_po2, T_max=50)
    for ep in range(best_po_ep):
        net_po.train()
        perm = torch.randperm(len(Xpo_cv), device=DEVICE)
        for s in range(0, len(Xpo_cv), 128):
            bi = perm[s:s + 128]
            opt_po2.zero_grad(set_to_none=True)
            out = torch.sigmoid(net_po(Xpo_cv[bi]).squeeze(-1))
            (F.mse_loss(out, ypo_cv[bi]) + 0.15 * F.l1_loss(out, ypo_cv[bi])).backward()
            opt_po2.step()
        sched_po2.step()
    net_po.eval()
    po_bin = b_models / "petoptics_mlp_fp16.bin"
    po_meta_p = b_models / "petoptics_mlp_meta.json"
    po_bytes, _ = pack_mlp_fp16_bin(net_po, sc_po, po_bin, po_meta_p)
    po_te_fp16 = 100.0 * expit(eval_mlp_from_fp16_bin(po_bin, po_meta_p, po_X[po_ncv:]).squeeze(-1))
    with torch.no_grad():
        po_te_pt = (torch.sigmoid(net_po(Xpo_te).squeeze(-1)) * 100.0).cpu().numpy()
    po_diff = float(np.max(np.abs(po_te_fp16 - po_te_pt)))
    assert po_diff < 0.15, f"PetOptics FP16 parity drift: {po_diff}"
    po_metrics = {
        "n_test": po_nte, "fp16_bytes": po_bytes, "fp16_kb": round(po_bytes / 1024.0, 1),
        "val_selected_epoch": best_po_ep, "val_rmse_pre_refit": round(best_po_r, 4),
        "rmse": round(float(root_mean_squared_error(po_yq[po_ncv:], po_te_fp16)), 4),
        "mae": round(float(mean_absolute_error(po_yq[po_ncv:], po_te_fp16)), 4),
        "r2": round(float(r2_score(po_yq[po_ncv:], po_te_fp16)), 4),
        "spearman": round(float(spearmanr(po_yq[po_ncv:], po_te_fp16).statistic), 4),
        "fp16_vs_pytorch_max_diff": round(po_diff, 5),
    }
    print(f"  [PetOptics FP16 .bin ({po_metrics['fp16_kb']} KB, ep={best_po_ep})] RMSE={po_metrics['rmse']:.4f} | R2={po_metrics['r2']:.4f} | Sp={po_metrics['spearman']:.4f} | diff={po_diff:.4f}", flush=True)

    # 5. Compact FP16 Binary Coaching MLP (798->192->12 + packed NS norm+head_aux ~21 KB!) + Improved Blur Calibrator!
    X_coach = np.hstack([U_paw_2t, nat3x3])
    sc_c = StandardScaler().fit(X_coach[tr_sl])
    Xc_tr = torch.from_numpy(sc_c.transform(X_coach[tr_sl]).astype(np.float32)).to(DEVICE)
    Xc_va = torch.from_numpy(sc_c.transform(X_coach[va_sl]).astype(np.float32)).to(DEVICE)
    Xc_te = torch.from_numpy(sc_c.transform(X_coach[te_sl]).astype(np.float32)).to(DEVICE)
    Yc_tr = torch.from_numpy((0.45 * y_meta[tr_sl] + 0.55 * coach_t_tr).astype(np.float32)).to(DEVICE)
    torch.manual_seed(42)
    net_c = TinyBrowserMLP(X_coach.shape[1], 192, 12).to(DEVICE)
    opt_c = torch.optim.AdamW(net_c.parameters(), lr=1.0e-3, weight_decay=2.5e-2)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=34)
    best_c_ap, best_c_st = -1.0, None
    for ep in range(34):
        net_c.train()
        perm = torch.randperm(len(Xc_tr), device=DEVICE)
        for s in range(0, len(Xc_tr), 128):
            bi = perm[s:s + 128]
            opt_c.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(net_c(Xc_tr[bi] + 0.05 * torch.randn_like(Xc_tr[bi])), Yc_tr[bi]).backward()
            opt_c.step()
        sched_c.step()
        if ep >= 8:
            net_c.eval()
            with torch.no_grad():
                pv = torch.sigmoid(net_c(Xc_va)).cpu().numpy()
            aps = [average_precision_score((y_meta[va_sl, META_COLS.index(col)] == bad).astype(int), pv[:, META_COLS.index(col)] if bad == 1 else 1.0 - pv[:, META_COLS.index(col)])
                   for col, bad in [("Blur", 1), ("Occlusion", 1), ("Info", 1), ("Collage", 1), ("Near", 0), ("Face", 0), ("Eyes", 0)]]
            if float(np.mean(aps)) > best_c_ap:
                best_c_ap = float(np.mean(aps))
                best_c_st = {k: v.detach().cpu().clone() for k, v in net_c.state_dict().items()}
    net_c.load_state_dict({k: v.to(DEVICE) for k, v in best_c_st.items()})

    # Pack Step-2 Noisy-Student LayerNorm + head_aux weights (~21 KB FP16) into the same .bin!
    ns_ckpt = torch.load(SRC / "unified_ns_best.pt", map_location="cpu", weights_only=True)
    ns_extras = [
        ("ns_ln_w", ns_ckpt["norm.weight"].numpy()),
        ("ns_ln_b", ns_ckpt["norm.bias"].numpy()),
        ("ns_aux_w", ns_ckpt["head_aux.weight"].numpy()),
        ("ns_aux_b", ns_ckpt["head_aux.bias"].numpy()),
    ]
    c_bin = b_models / "coaching_mlp_fp16.bin"
    c_meta_p = b_models / "coaching_mlp_meta.json"
    c_bytes, c_meta = pack_mlp_fp16_bin(net_c, sc_c, c_bin, c_meta_p, extra_arrays=ns_extras)
    c_mats = load_fp16_bin_mats(c_bin, c_meta_p)
    z_mlp_va = eval_mlp_from_fp16_bin(c_bin, c_meta_p, X_coach[va_sl])
    z_mlp_te = eval_mlp_from_fp16_bin(c_bin, c_meta_p, X_coach[te_sl])
    z_ns_va = eval_ns_aux_from_mats(c_mats, U_paw_2t[va_sl])
    z_ns_te = eval_ns_aux_from_mats(c_mats, U_paw_2t[te_sl])
    with torch.no_grad():
        p_c_te_pt = torch.sigmoid(net_c(Xc_te)).cpu().numpy()
    c_diff = float(np.max(np.abs(expit(z_mlp_te) - p_c_te_pt)))
    assert c_diff < 5e-3, f"Coaching FP16 parity drift: {c_diff}"

    # Per-column blend alpha chosen STRICTLY on VAL (zero test peeking!)
    tip_bad_map = {col: bad for col, bad in [("Blur", 1), ("Occlusion", 1), ("Info", 1), ("Collage", 1), ("Near", 0), ("Face", 0), ("Eyes", 0)]}
    blend_alpha = np.zeros(len(META_COLS), dtype=np.float64)
    z_c_va = np.zeros_like(z_mlp_va)
    z_c_te = np.zeros_like(z_mlp_te)
    for ci, col in enumerate(META_COLS):
        bad_val = tip_bad_map.get(col, 1)
        yb_v = (y_meta[va_sl, ci] == bad_val).astype(int)
        if yb_v.min() == yb_v.max():
            a_best = 0.0
        else:
            best_a = (-1.0, 0.0)
            for a_try in (0.0, 0.25, 0.5, 0.75, 1.0):
                zv = a_try * z_ns_va[:, ci] + (1.0 - a_try) * z_mlp_va[:, ci]
                pv = expit(zv) if bad_val == 1 else (1.0 - expit(zv))
                ap_v = float(average_precision_score(yb_v, pv))
                if ap_v > best_a[0]:
                    best_a = (ap_v, a_try)
            a_best = best_a[1]
        blend_alpha[ci] = a_best
        z_c_va[:, ci] = a_best * z_ns_va[:, ci] + (1.0 - a_best) * z_mlp_va[:, ci]
        z_c_te[:, ci] = a_best * z_ns_te[:, ci] + (1.0 - a_best) * z_mlp_te[:, ci]
    c_meta["blend_alpha_ns"] = {col: float(blend_alpha[ci]) for ci, col in enumerate(META_COLS)}
    p_c_va, p_c_te = expit(z_c_va), expit(z_c_te)

    # Linear heads W[1..12] for backwards compatibility
    tip_entries, blur_calibrator = [], None
    tip_report = {}
    for ci, col in enumerate(META_COLS):
        clf = LogisticRegression(C=0.3, max_iter=400).fit(U_paw_1s[tr_sl], y_meta[tr_sl, ci])
        W[ci + 1], b[ci + 1] = clf.coef_[0], float(clf.intercept_[0])
        spec = next((s for s in TIP_SPECS if s[0] == col), None)
        if spec is not None or col == "Blur":
            bad_val = 1 if col == "Blur" else spec[2]
            yb_va = (y_meta[va_sl, ci] == bad_val).astype(int)
            yb_te = (y_meta[te_sl, ci] == bad_val).astype(int)
            if col == "Blur":
                # Dedicated Blur calibrator combining [MLP Blur logit, 1-shot W[12] logit, full 30-d 3x3 native sharpness] strictly on VAL!
                lin_va = U_paw_1s[va_sl] @ W[ci + 1] + b[ci + 1]
                lin_te = U_paw_1s[te_sl] @ W[ci + 1] + b[ci + 1]
                B_va = np.column_stack([z_c_va[:, ci], lin_va, nat3x3[va_sl]])
                B_te = np.column_stack([z_c_te[:, ci], lin_te, nat3x3[te_sl]])
                sc_b = StandardScaler().fit(B_va)
                best_cb = (-1.0, 0.05, None)
                from sklearn.model_selection import StratifiedKFold
                skf_b = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                for cb in (0.01, 0.03, 0.1, 0.3, 1.0):
                    oof_bv = np.zeros(len(yb_va))
                    for btr, bva in skf_b.split(B_va, yb_va):
                        m_b = LogisticRegression(C=cb, max_iter=400).fit(sc_b.transform(B_va[btr]), yb_va[btr])
                        oof_bv[bva] = m_b.predict_proba(sc_b.transform(B_va[bva]))[:, 1]
                    ap_bv = float(average_precision_score(yb_va, oof_bv))
                    if ap_bv > best_cb[0]:
                        best_cb = (ap_bv, cb, oof_bv)
                b_final = LogisticRegression(C=best_cb[1], max_iter=400).fit(sc_b.transform(B_va), yb_va)
                pb_va = best_cb[2]  # Strictly OOF on VAL to prevent optimistic threshold!
                pb_te = b_final.predict_proba(sc_b.transform(B_te))[:, 1]
                blur_calibrator = {
                    "index": 12,
                    "type": "mlp_plus_linear_plus_3x3_native",
                    "mean": np.round(sc_b.mean_, 6).tolist(),
                    "std": np.round(sc_b.scale_, 6).tolist(),
                    "weights": np.round(b_final.coef_[0], 6).tolist(),
                    "intercept": round(float(b_final.intercept_[0]), 6),
                    "advice": "The photo looks blurry: hold steady in bright light or tap to focus on the pet.",
                }
            else:
                pb_va = p_c_va[:, ci] if bad_val == 1 else (1.0 - p_c_va[:, ci])
                pb_te = p_c_te[:, ci] if bad_val == 1 else (1.0 - p_c_te[:, ci])
            thr, p_v, r_v = select_thr(yb_va, pb_va, floor=0.80)
            ap_te = float(average_precision_score(yb_te, pb_te))
            auc_te = float(roc_auc_score(yb_te, pb_te))
            yh = (pb_te >= thr).astype(int) if thr is not None else np.zeros_like(yb_te)
            tn, fp, fn, tp = confusion_matrix(yb_te, yh, labels=[0, 1]).ravel()
            enabled = bool(thr is not None and p_v >= 0.80 and r_v >= 0.08)
            tip_report[col] = {
                "ap": round(ap_te, 4), "auc": round(auc_te, 4),
                "val_prec": round(p_v, 4), "val_rec": round(r_v, 4),
                "test_prec": round(float(tp / max(tp + fp, 1)), 4),
                "test_rec": round(float(tp / max(tp + fn, 1)), 4),
                "test_fpr": round(float(fp / max(fp + tn, 1)), 5),
                "threshold": round(float(thr), 6) if thr is not None else None,
                "enabled": enabled,
            }
            if col == "Blur" and blur_calibrator is not None:
                blur_calibrator["threshold"] = round(float(thr), 6) if thr is not None else 0.9
            if spec is not None and enabled:
                tip_entries.append({"index": spec[1], "label": col, "bad": bad_val, "threshold": float(thr), "precision": p_v, "advice": spec[3]})
            print(
                f"  [Coaching FP16] {col:10s}: AP={ap_te:.4f} (AUC={auc_te:.4f}) | Prec={100*tip_report[col]['test_prec']:5.1f}% "
                f"| Rec={100*tip_report[col]['test_rec']:5.1f}% | FPR={100*tip_report[col]['test_fpr']:4.2f}%",
                flush=True,
            )

    mean_7ap = float(np.mean([tip_report[k]["ap"] for k in ("Eyes", "Face", "Near", "Collage", "Occlusion", "Info", "Blur")]))
    mean_7prec = float(np.mean([tip_report[k]["test_prec"] for k in ("Eyes", "Face", "Near", "Collage", "Occlusion", "Info", "Blur")]))
    mean_7rec = float(np.mean([tip_report[k]["test_rec"] for k in ("Eyes", "Face", "Near", "Collage", "Occlusion", "Info", "Blur")]))
    c_meta["tips"] = tip_report
    c_meta_p.write_text(json.dumps(c_meta, indent=2), encoding="utf-8")
    print(f"  >>> Coaching FP16 .bin ({round(c_bytes/1024,1)} KB, diff={c_diff:.4f}): Mean AP={mean_7ap:.4f} | Prec={100*mean_7prec:.1f}% | Rec={100*mean_7rec:.1f}%", flush=True)

    # 6. Browser Adoption Risk v3: Tightened Regularized Cross-Modal GBDT + Nested Calibration (target ECE <= 0.0065!)
    rows = development_rows()
    y_ad = (rows["AdoptionSpeed"] >= 3).to_numpy(dtype=int)
    has_ph = rows["PhotoAmt"].to_numpy() > 0
    with np.load(REVIEW / "clean_slate_survival/oof.npz", allow_pickle=True) as cs:
        folds_ad = cs["folds"].astype(int)
    with np.load(REVIEW / "nextgen_unified/oof.npz", allow_pickle=True) as nu:
        profile_p = np.clip(nu["shipped_profile"].astype(np.float64), 1e-6, 1 - 1e-6)
    profile_logit = logit(profile_p)

    oof_lin1 = profile_p.copy()
    oof_lin13 = profile_p.copy()
    oof_vis13 = np.full(len(y_ad), float(y_ad.mean()), dtype=np.float64)
    for f in range(5):
        tr, va = (folds_ad != f) & has_ph, (folds_ad == f) & has_ph
        mj1 = LogisticRegression(C=0.5, max_iter=400).fit(np.column_stack([profile_logit[tr], U_ad_p1[tr]]), y_ad[tr])
        oof_lin1[va] = mj1.predict_proba(np.column_stack([profile_logit[va], U_ad_p1[va]]))[:, 1]
        mj = LogisticRegression(C=0.5, max_iter=400).fit(np.column_stack([profile_logit[tr], U_ad_p13[tr]]), y_ad[tr])
        oof_lin13[va] = mj.predict_proba(np.column_stack([profile_logit[va], U_ad_p13[va]]))[:, 1]
        m13 = LogisticRegression(C=0.5, max_iter=400).fit(U_ad_p13[tr], y_ad[tr])
        oof_vis13[va] = m13.predict_proba(U_ad_p13[va])[:, 1]

    fit_ad_lin = LogisticRegression(C=0.5, max_iter=400).fit(np.column_stack([profile_logit[has_ph], U_ad_p13[has_ph]]), y_ad[has_ph])
    W[13], b[13] = fit_ad_lin.coef_[0, 1:], float(fit_ad_lin.intercept_[0])
    coef_prof = float(fit_ad_lin.coef_[0, 0])
    centre_ad = float(np.mean(U_ad_p13[has_ph] @ W[13] + b[13]))
    risk_head = {"index": 13, "low": -4.0, "high": 4.0, "intercept": centre_ad, "coef_profile": coef_prof, "coef_photo": 1.0, "centre": centre_ad}

    tab_df = build_rich_tabular(rows)
    extra_cols = {
        "shipped_prof_lg": profile_logit.astype(np.float32),
        "vis_p13_lg": logit(np.clip(oof_vis13, 1e-4, 1 - 1e-4)).astype(np.float32),
        "gal_cos_12": gal_cos_12,
        "student_paw1": (100.0 * expit(U_ad_p1 @ W[0] + b[0])).astype(np.float32),
    }
    for ci in range(12):
        extra_cols[f"student_aux_{ci}"] = expit(U_ad_p1 @ W[ci + 1] + b[ci + 1]).astype(np.float32)
    extra_cols["int_age_x_vis"] = tab_df["age_log"].to_numpy() * extra_cols["vis_p13_lg"]
    extra_cols["int_cat_x_vis"] = tab_df["is_cat"].to_numpy() * extra_cols["vis_p13_lg"]
    extra_cols["int_care_x_vis"] = tab_df["care_done"].to_numpy() * extra_cols["vis_p13_lg"]
    extra_cols["int_prof_x_vis"] = extra_cols["shipped_prof_lg"] * extra_cols["vis_p13_lg"]
    tab_df = pd.concat([tab_df, pd.DataFrame(extra_cols, index=tab_df.index)], axis=1)
    ad_feat_names = list(tab_df.columns)
    X_ad_b = np.round(tab_df.to_numpy(dtype=np.float64), 4)

    oof_gbdt = np.zeros(len(y_ad), dtype=np.float64)
    for f in range(5):
        tr, va = folds_ad != f, folds_ad == f
        mg = lgb.LGBMClassifier(
            n_estimators=100, learning_rate=0.035, num_leaves=11, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=12.0,
            random_state=42 + f, n_jobs=8, verbose=-1,
        )
        mg.fit(X_ad_b[tr], y_ad[tr])
        oof_gbdt[va] = mg.predict_proba(X_ad_b[va])[:, 1]

    def fit_monotone_pchip_knots(p_tr, y_tr, n_bins=11):
        edges = np.unique(np.quantile(p_tr, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) < 4:
            return np.array([0.0, 1.0]), np.array([float(y_tr.mean()), float(y_tr.mean())])
        xs, ys = [], []
        prior = float(y_tr.mean())
        for bi in range(len(edges) - 1):
            lo, hi = edges[bi], edges[bi + 1]
            m = (p_tr >= lo) & (p_tr <= hi if bi == len(edges) - 2 else p_tr < hi)
            if m.sum() == 0:
                continue
            xs.append(float(p_tr[m].mean()))
            # Gentle shrinkage towards prior keeps spline smooth & prevents overfit
            ys.append(float((y_tr[m].sum() + 8.0 * prior) / (m.sum() + 8.0)))
        xs = np.array(xs, dtype=np.float64)
        ys = np.maximum.accumulate(np.clip(np.array(ys, dtype=np.float64), 0.01, 0.99))
        # Ensure strictly increasing xs
        keep = np.concatenate([[True], np.diff(xs) > 1e-6])
        xs, ys = xs[keep], ys[keep]
        if len(xs) >= 2 and ys[-1] <= ys[0]:
            ys[-1] = min(0.99, ys[0] + 1e-4)
        return xs, ys

    def eval_pchip_knots(xs, ys, p_in):
        if len(xs) < 2:
            return np.full_like(p_in, ys[0], dtype=np.float64)
        interp = PchipInterpolator(xs, ys, extrapolate=True)
        return np.clip(interp(np.clip(p_in, xs[0], xs[-1])), 0.01, 0.99)

    # Nested 5-fold OOF calibration comparison: Platt3 vs smooth monotone 11-knot PCHIP vs Isotonic!
    L_lin1 = logit(np.clip(oof_lin1, 1e-5, 1 - 1e-5))
    L_lin = logit(np.clip(oof_lin13, 1e-5, 1 - 1e-5))
    L_gbd = logit(np.clip(oof_gbdt, 1e-5, 1 - 1e-5))
    oof_blend_platt = np.zeros(len(y_ad))
    oof_blend_pchip = np.zeros(len(y_ad))
    oof_blend_iso = np.zeros(len(y_ad))
    for f in range(5):
        tr, va = folds_ad != f, folds_ad == f
        Mtr = np.column_stack([L_lin1[tr], L_lin[tr], L_gbd[tr]])
        Mva = np.column_stack([L_lin1[va], L_lin[va], L_gbd[va]])
        pl = LogisticRegression(C=0.5).fit(Mtr, y_ad[tr])
        raw_tr = pl.predict_proba(Mtr)[:, 1]
        raw_va = pl.predict_proba(Mva)[:, 1]
        oof_blend_platt[va] = raw_va
        kx, ky = fit_monotone_pchip_knots(raw_tr, y_ad[tr], n_bins=11)
        oof_blend_pchip[va] = eval_pchip_knots(kx, ky, raw_va)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.02, y_max=0.98).fit(raw_tr, y_ad[tr])
        oof_blend_iso[va] = iso.predict(raw_va)

    m_lin13 = eval_full_adoption(y_ad, oof_lin13, rows, "NS Joint Linear 1-3")
    m_platt = eval_full_adoption(y_ad, oof_blend_platt, rows, "NS Cross-Modal GBDT + Platt3")
    m_pchip = eval_full_adoption(y_ad, oof_blend_pchip, rows, "NS Cross-Modal GBDT + Platt3 + PCHIP11")
    m_iso = eval_full_adoption(y_ad, oof_blend_iso, rows, "NS Cross-Modal GBDT + Platt3 + Isotonic")
    print(f"  [Ad Joint Linear 1-3] AUC={m_lin13['roc_auc']:.5f} | Brier={m_lin13['brier']:.5f} | ECE={m_lin13['ece']:.5f} | Acc={100*m_lin13['accuracy']:.2f}% | T20={100*m_lin13['tier_20_80']['acc']:.2f}%", flush=True)
    print(f"  [Ad GBDT + Platt3]    AUC={m_platt['roc_auc']:.5f} | Brier={m_platt['brier']:.5f} | ECE={m_platt['ece']:.5f} | Acc={100*m_platt['accuracy']:.2f}% | T20={100*m_platt['tier_20_80']['acc']:.2f}%", flush=True)
    print(f"  [Ad GBDT + PCHIP11]   AUC={m_pchip['roc_auc']:.5f} | Brier={m_pchip['brier']:.5f} | ECE={m_pchip['ece']:.5f} | Acc={100*m_pchip['accuracy']:.2f}% | T20={100*m_pchip['tier_20_80']['acc']:.2f}%", flush=True)
    print(f"  [Ad GBDT + Iso]       AUC={m_iso['roc_auc']:.5f} | Brier={m_iso['brier']:.5f} | ECE={m_iso['ece']:.5f} | Acc={100*m_iso['accuracy']:.2f}% | T20={100*m_iso['tier_20_80']['acc']:.2f}%", flush=True)

    # Pick calibrator with strictly best Brier, breaking ties by ECE (honest zero-leak selection!)
    candidates = [
        ("platt", m_platt, oof_blend_platt),
        ("pchip", m_pchip, oof_blend_pchip),
        ("isotonic", m_iso, oof_blend_iso),
        ("linear13", m_lin13, oof_lin13),
    ]
    good_ece = [c for c in candidates if c[1]["ece"] <= 0.0065]
    best_ad_name, m_ad_best, oof_ad_best = (
        max(good_ece, key=lambda c: c[1]["roc_auc"]) if good_ece
        else min(candidates, key=lambda c: c[1]["ece"] + 2.0 * c[1]["brier"])
    )
    print(f"  >>> Selected Adoption Browser Default: {best_ad_name} (AUC={m_ad_best['roc_auc']:.5f}, ECE={m_ad_best['ece']:.5f}, Acc={100*m_ad_best['accuracy']:.2f}%)", flush=True)
    np.save(SRC / "all123_browser_adoption_oof.npy", oof_ad_best)

    # Export exact-parity adoption_fusion_browser_v3.json
    mg_final = lgb.LGBMClassifier(
        n_estimators=100, learning_rate=0.035, num_leaves=11, min_child_samples=100,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=12.0,
        random_state=42, n_jobs=8, verbose=-1,
    ).fit(X_ad_b, y_ad)
    ad_trees = [exact_tree(ti["tree_structure"]) for ti in mg_final.booster_.dump_model()["tree_info"]]
    p_chk_lgb = mg_final.predict_proba(X_ad_b[:1000])[:, 1]
    p_chk_js = eval_tree_ensemble(ad_trees, X_ad_b[:1000])
    ad_diff = float(np.max(np.abs(p_chk_lgb - p_chk_js)))
    print(f"  [Ad Tree Parity] max|LGB - JSON_tree| on 1,000 rows = {ad_diff:.2e}", flush=True)
    assert ad_diff < 1e-5, f"Adoption v3 tree parity error: {ad_diff}"
    M_full = np.column_stack([L_lin1, L_lin, L_gbd])
    pl_final = LogisticRegression(C=0.5).fit(M_full, y_ad)
    raw_full = pl_final.predict_proba(M_full)[:, 1]
    pchip_x, pchip_y = fit_monotone_pchip_knots(raw_full, y_ad, n_bins=11)
    iso_final = IsotonicRegression(out_of_bounds="clip", y_min=0.02, y_max=0.98).fit(raw_full, y_ad)
    ad_v3_json = {
        "selected_default": best_ad_name,
        "feature_names": ad_feat_names,
        "trees": ad_trees,
        "lin13_coef_profile": round(float(coef_prof), 6),
        "lin13_bias": round(float(b[13]), 6),
        "meta_w_lin1": round(float(pl_final.coef_[0, 0]), 6),
        "meta_w_lin13": round(float(pl_final.coef_[0, 1]), 6),
        "meta_w_gbdt": round(float(pl_final.coef_[0, 2]), 6),
        "meta_intercept": round(float(pl_final.intercept_[0]), 6),
        "pchip11_knots_x": np.round(pchip_x, 6).tolist(),
        "pchip11_knots_y": np.round(pchip_y, 6).tolist(),
        "isotonic_lut_x": np.round(iso_final.X_thresholds_, 5).tolist(),
        "isotonic_lut_y": np.round(iso_final.y_thresholds_, 5).tolist(),
        "triage_tiers": {"high_risk_threshold": 0.75, "fast_adopt_threshold": 0.25, "monitor_band": [0.25, 0.75]},
    }
    (b_models / "adoption_fusion_browser_v3.json").write_text(json.dumps(ad_v3_json, separators=(",", ":")), encoding="utf-8")
    (b_models / "paw_distributional_head.json").write_text(json.dumps(paw_dist_json, separators=(",", ":")), encoding="utf-8")

    # 7. Package encoder ONNX + base assets + safeguard + survival into ARCHIVE
    src_models = REVIEW / "compliant_apache2_preview/models"
    for item in src_models.iterdir():
        if item.name == "photo_model.json":
            continue
        if item.is_dir() and item.name == "encoder":
            for sub in item.iterdir():
                if not sub.name.startswith("pe-"):
                    copy_if_exists(sub, enc_dir / sub.name)
        else:
            copy_if_exists(item, b_models / item.name)

    int8_onnx = SRC / "pe_unified_ns_int8.onnx"
    model_bytes = int8_onnx.read_bytes()
    enc_sha = hashlib.sha256(model_bytes).hexdigest()
    chunk = 24 * 1024 * 1024
    parts = []
    for off in range(0, len(model_bytes), chunk):
        pname = f"pe-{len(parts)}.bin"
        parts.append(pname)
        (enc_dir / pname).write_bytes(model_bytes[off:off + chunk])
    assert hashlib.sha256(b"".join((enc_dir / p).read_bytes() for p in parts)).hexdigest() == enc_sha
    copy_if_exists(int8_onnx, b_models / "pe_unified_ns_int8.onnx")
    copy_if_exists(SRC / "claim_safeguard_v2.json", b_models / "claim_safeguard_v2.json")
    copy_if_exists(ALL4 / "lever1_survival/shelter_survival_day0_14.json", b_models / "shelter_survival_day0_14.json")

    centroid = l2n(np.vstack([U_paw_1s[cv_sl], U_ad_p1[has_ph]]).mean(axis=0, keepdims=True))[0]
    dists = 1.0 - (U_paw_1s[cv_sl] @ centroid)
    dist_scale = float(np.median(dists))
    oor_thr = float(np.quantile(dists / max(dist_scale, 1e-6), 0.99))

    photo_meta_new = {
        "size": 224,
        "preprocess": "whole-photo-area-224-v1",
        "license": "100% Apache-2.0 (Noisy-Student PE-Core-B-16 INT8 on Pawpularity train + deduplicated PetFinder dev Photo-1s; ZERO ImageNet-1K, ZERO DINOv2)",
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
    (b_models / "photo_model.json").write_text(json.dumps(photo_meta_new, allow_nan=False), encoding="utf-8")
    enc_head = json.loads((enc_dir / "head.json").read_text(encoding="utf-8"))
    enc_head.update(
        parts=parts, bytes=len(model_bytes), sha256=enc_sha,
        weights=np.round(W[13], 6).tolist(), bias=round(float(b[13] - centre_ad), 6),
        low=-4.0, high=4.0,
        risk_head={"intercept": centre_ad, "coef_profile": coef_prof, "coef_photo": 1.0},
    )
    (enc_dir / "head.json").write_text(json.dumps(enc_head, allow_nan=False), encoding="utf-8")

    # 8. Side-by-side No-Regression Audit vs best_model_2026-12-29_all4_apache2
    prev_rep = json.loads((PREV_ARCH / "browser_ready_models_all4_apache2_98mb/all4_browser_report.json").read_text(encoding="utf-8"))
    st1_rep = json.loads((SRC / "step1_report.json").read_text(encoding="utf-8"))
    st2_rep = json.loads((SRC / "step2_report.json").read_text(encoding="utf-8"))
    aux_fp16_kb = round((c_bytes + po_bytes) / 1024.0, 1)

    for src_r, dst_name in [
        (SRC / "step1_report.json", "step1_multilayer_distributional_report.json"),
        (SRC / "step2_report.json", "step2_noisy_student_report.json"),
        (SRC / "abuse_safeguard_report.json", "step3a_abuse_safeguard_report.json"),
        (SRC / "sponsor_rm_replay_report.json", "step3b_sponsor_rm_replay_report.json"),
    ]:
        copy_if_exists(src_r, ARCHIVE / "offline_teachers_and_audits" / dst_name)

    final_report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "license": "100% FAQ #772118 Commercial-Clean (Apache-2.0 / MIT / US Municipal Public Domain / PetFinder Competition Data)",
        "deployed_to_browser": False,
        "app_untouched": True,
        "holdout_touched": False,
        "onnx_mb": round(len(model_bytes) / 1e6, 2),
        "fp32_vs_int8_cos_32": st2_rep["fp32_vs_int8_cos_32"],
        "aux_mlp_fp16_bin_total_kb": aux_fp16_kb,
        "aux_mlp_prev_json_kb": round((3306340 + 2133416) / 1024.0, 1),
        "aux_compression_ratio": round((3306340 + 2133416) / max(c_bytes + po_bytes, 1), 2),
        "pawpularity_browser": paw_metrics,
        "petoptics_browser_fp16": po_metrics,
        "coaching_browser_fp16": {
            "fp16_kb": round(c_bytes / 1024.0, 1),
            "fp16_vs_pytorch_max_diff": round(c_diff, 5),
            "mean_7tip_ap": round(mean_7ap, 4),
            "mean_7tip_prec": round(mean_7prec, 4),
            "mean_7tip_rec": round(mean_7rec, 4),
            "tips": tip_report,
        },
        "adoption_browser_all_variants": {
            "selected_default": best_ad_name,
            "joint_linear_13": m_lin13,
            "crossmodal_gbdt_platt3": m_platt,
            "crossmodal_gbdt_platt3_pchip11": m_pchip,
            "crossmodal_gbdt_platt3_isotonic": m_iso,
            "json_tree_max_diff": round(ad_diff, 8),
        },
        "vs_prev_all4_apache2": {
            "paw_rmse_delta": round(paw_metrics["linear_1shot"]["rmse"] - prev_rep["browser_pawpularity_linear_1shot"]["rmse"], 4),
            "paw_sp_delta": round(paw_metrics["linear_1shot"]["spearman"] - prev_rep["browser_pawpularity_linear_1shot"]["spearman"], 4),
            "coaching_ap_delta": round(mean_7ap - prev_rep["browser_coaching_mlp_3x3_json"]["mean_7tip_ap"], 4),
            "blur_rec_delta_pp": round(100 * (tip_report["Blur"]["test_rec"] - prev_rep["browser_coaching_mlp_3x3_json"]["tips"]["Blur"]["test_rec"]), 2),
            "ad_auc_delta": round(m_ad_best["roc_auc"] - prev_rep["browser_adoption_crossmodal_fusion_v2"]["roc_auc"], 5),
            "ad_ece_delta": round(m_ad_best["ece"] - prev_rep["browser_adoption_crossmodal_fusion_v2"]["ece"], 5),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (b_models / "all123_browser_report.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")

    # Full SHA-256 manifest
    files = sorted([p for p in ARCHIVE.rglob("*") if p.is_file()])
    entries, tot_b = [], 0
    for p in files:
        sz = p.stat().st_size
        tot_b += sz
        entries.append({"path": str(p.relative_to(ARCHIVE)).replace("\\", "/"), "bytes": sz, "sha256": sha256_file(p)})

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "snapshot_dir": str(ARCHIVE),
        "faq_772118_commercial_clean": True,
        "deployed_to_browser": False,
        "app_untouched": True,
        "holdout_touched": False,
        "file_count": len(entries),
        "total_mb": round(tot_b / (1024 * 1024), 2),
        "files": entries,
    }
    (ARCHIVE / "BEST_MODEL_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # MODEL_CARD.md
    card = f"""# Best Model Archive — 2026-12-30 ALL-123 Apache-2.0 (`FAQ #772118` Clean)

**Deployment Status:** SAVED ONLY — **NOT deployed to browser**. `app/`, `dist-submission/`, `notebooks/`, and preview folders remain **100% untouched**. Locked 15% rescuer holdout remains **100% untouched**.

## Key Upgrades vs `best_model_2026-12-29_all4_apache2`
1. **Multi-Layer + Spatial Center-vs-Border + Censored Distributional Pawpularity Teacher:**
   - Offline Test RMSE: **`{st1_rep['pawpularity_test_unrescaled']['nested_distributional_blend']['rmse']:.4f}`** (vs `16.9525`), `P(y>=70)` AUC **`{st1_rep['pawpularity_test_unrescaled']['nested_distributional_blend']['p70_roc_auc']:.4f}`**, `P(y==100)` AUC **`{st1_rep['pawpularity_test_unrescaled']['nested_distributional_blend']['p100_roc_auc']:.4f}`**
   - Paired 95% cluster-bootstrap delta vs `16.9525`: `{st1_rep['pawpularity_test_unrescaled']['paired_bootstrap_95ci_vs_16_95']}`
2. **Semi-Supervised Noisy-Student `97.98 MB` Browser ONNX (`pe_unified_ns_int8.onnx`):**
   - Trained on **`6,941`×2 labeled Pawpularity + `{st1_rep['pseudo_label_dedup']['kept_clean_unlabeled']:,}` deduplicated PetFinder.my dev Photo-1s** (`0` AdoptionSpeed labels leaked, `0` near-dups `cos>=0.92` vs Paw `val+test`).
   - FP32-vs-INT8 cosine parity: **`{st2_rep['fp32_vs_int8_cos_32']:.6f}`**
   - Browser Pawpularity 1-shot: **`{paw_metrics['linear_1shot']['rmse']:.4f}` RMSE** (`Sp {paw_metrics['linear_1shot']['spearman']:.4f}`) | 2-TTA: **`{paw_metrics['linear_2tta']['rmse']:.4f}` RMSE** (`Sp {paw_metrics['linear_2tta']['spearman']:.4f}`) | Distributional `P(y>=70)` AUC **`{paw_metrics['p70_roc_auc']:.4f}`**, `P(y==100)` AUC **`{paw_metrics['p100_roc_auc']:.4f}`**
3. **Compact FP16 Binary Auxiliary Heads (`{aux_fp16_kb} KB` vs `5,312 KB` JSON — `{final_report['aux_compression_ratio']}×` smaller!):**
   - Coaching FP16 (`{round(c_bytes/1024,1)} KB`): Mean 7-Tip AP **`{mean_7ap:.4f}`**, Prec **`{100*mean_7prec:.1f}%`**, Rec **`{100*mean_7rec:.1f}%`** (`Blur` AP `{tip_report['Blur']['ap']:.4f}`, Rec `{100*tip_report['Blur']['test_rec']:.1f}%` @ `{100*tip_report['Blur']['test_prec']:.1f}%` Prec)
   - `PetOptics-Q100` FP16 (`{po_metrics['fp16_kb']} KB`): RMSE **`{po_metrics['rmse']:.4f}`**, R² **`{po_metrics['r2']:.4f}`**, Sp **`{po_metrics['spearman']:.4f}`**
4. **Browser Adoption Risk (`{best_ad_name}`, 0-leak 5-fold CC `n = 12,760`):**
   - AUC **`{m_ad_best['roc_auc']:.5f}`** | Brier `{m_ad_best['brier']:.5f}` | **ECE `{m_ad_best['ece']:.5f}`** | Acc `{100*m_ad_best['accuracy']:.2f}%` | Tier-20/80 `{100*m_ad_best['tier_20_80']['acc']:.2f}%`
5. **Claim-Consistency Safeguard (`claim_safeguard_v2.json`), Persistent Reload-Bot Guard & `1,825`-Pool RM Replay:**
   - See `offline_teachers_and_audits/step3a_abuse_safeguard_report.json` and `step3b_sponsor_rm_replay_report.json`.

## Integrity
- `{manifest['file_count']}` files, `{manifest['total_mb']} MB`, full SHA-256 hashes in `BEST_MODEL_MANIFEST.json`.
"""
    (ARCHIVE / "MODEL_CARD.md").write_text(card, encoding="utf-8")
    print(f"\nDONE in {final_report['elapsed_s']}s -> {ARCHIVE} ({manifest['total_mb']} MB, {manifest['file_count']} files)", flush=True)


if __name__ == "__main__":
    main()
