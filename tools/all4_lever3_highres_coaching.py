"""ALL-4 LEVER 3: High-Resolution 384px + 336px + Full-Res 3x3 Native Sharpness Photo Coaching Teacher
(100% Apache-2.0, Strictly Zero-Leak).

Uses ALREADY-CACHED 4-view TTA embeddings + 3x3 native full-res sharpness:
  - google/siglip2-so400m-patch14-384 (1152d, 384px, Apache-2.0)
  - timm/PE-Core-L-14-336 (1024d, 336px, Apache-2.0)
  - PE-Core-B-16 (768d) + SigLIP2-base (768d) + Fine-tuned coach specialists
  - Full-resolution 3x3 localized sharpness/Tenengrad/FFT/exposure/aspect features (30d)

Strictly zero-leak protocol:
  - Train split: n=6,941 | Val split: n=1,505 | Untouched Test split: n=1,466
  - All model C/alpha/weights and >=80% precision thresholds are selected STRICTLY on VAL!
  - Also fits 5-fold strictly OOF predictions on train (6,941) to serve as clean high-res
    coaching soft targets for distilling our 10-epoch browser student!

Outputs saved strictly under data/review/all4_breakthrough/lever3_coaching/ (browser untouched).
"""
import json, time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path("D:/petfinder-ai-fur-good")
PAW_DIR = ROOT / "data/petfinder-pawpularity-score"
TIPS_V2 = ROOT / "data/review/verified_photo_tips_v2"
COACH_V1 = ROOT / "data/review/track2_photo_coaching"
UP = ROOT / "data/review/unconstrained_upgrade"
GOLD = ROOT / "data/review/paw_gold_push"
DEST = ROOT / "data/review/all4_breakthrough/lever3_coaching"
DEST.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
META_COLS = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]
WARNING_SPECS = [
    ("Blur", 1),
    ("Occlusion", 1),
    ("Info", 1),
    ("Collage", 1),
    ("Near", 0),
    ("Face", 0),
    ("Eyes", 0),
]


def l2n(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def select_thr_val(y_val, p_val, floor=0.80):
    order = np.argsort(-p_val)
    ys, ps = y_val[order], p_val[order]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    prec = tp / k
    rec = tp / max(int(ys.sum()), 1)
    ok = np.where((prec >= floor) & (tp >= 5))[0]
    if len(ok) == 0:
        return None, 0.0, 0.0
    bi = ok[np.argmax(rec[ok])]
    return float(ps[bi]), float(prec[bi]), float(rec[bi])


class CoachMLP(nn.Module):
    def __init__(self, d_in: int, n_out: int = 12):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, 512)
        self.n1 = nn.LayerNorm(512)
        self.fc2 = nn.Linear(512, 256)
        self.n2 = nn.LayerNorm(256)
        self.drops = nn.ModuleList([nn.Dropout(p) for p in (0.15, 0.30, 0.45)])
        self.head = nn.Linear(256, n_out)

    def forward(self, x):
        h = F.silu(self.n1(self.fc1(self.norm(x))))
        h = F.silu(self.n2(self.fc2(F.dropout(h, 0.30, training=self.training))))
        return sum(self.head(d(h)) for d in self.drops) / len(self.drops)


def train_coach_mlp(Xtr, Ytr, Xva, Yva, Xte, seeds=(42, 137, 2026)):
    sc = StandardScaler().fit(Xtr)
    xt = torch.from_numpy(sc.transform(Xtr).astype(np.float32)).to(DEVICE)
    xv = torch.from_numpy(sc.transform(Xva).astype(np.float32)).to(DEVICE)
    xe = torch.from_numpy(sc.transform(Xte).astype(np.float32)).to(DEVICE)
    yt = torch.from_numpy(Ytr.astype(np.float32)).to(DEVICE)

    p_va_sum = np.zeros((len(Xva), 12), dtype=np.float64)
    p_te_sum = np.zeros((len(Xte), 12), dtype=np.float64)
    for sd in seeds:
        torch.manual_seed(sd)
        net = CoachMLP(Xtr.shape[1], 12).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=2.5e-2)
        epochs, bs = 28, 128
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_ap, best_va, best_te = -1.0, None, None
        n = len(xt)
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(n, device=DEVICE)
            for s in range(0, n, bs):
                idx = perm[s:s + bs]
                xb = xt[idx] + 0.06 * torch.randn_like(xt[idx])
                yb = yt[idx]
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(net(xb), yb)
                loss.backward()
                opt.step()
            sched.step()
            if ep >= 8:
                net.eval()
                with torch.no_grad():
                    pv = torch.sigmoid(net(xv)).cpu().numpy()
                aps = []
                for col, bad in WARNING_SPECS:
                    ci = META_COLS.index(col)
                    yb_ = (Yva[:, ci] == bad).astype(int)
                    pb_ = pv[:, ci] if bad == 1 else (1.0 - pv[:, ci])
                    aps.append(average_precision_score(yb_, pb_))
                m_ap = float(np.mean(aps))
                if m_ap > best_ap:
                    best_ap = m_ap
                    best_va = pv.copy()
                    with torch.no_grad():
                        best_te = torch.sigmoid(net(xe)).cpu().numpy()
        p_va_sum += best_va / len(seeds)
        p_te_sum += best_te / len(seeds)
    return p_va_sum, p_te_sum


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
    n_tr, n_va, n_te = len(train_ids), len(val_ids), len(test_ids)
    tr_sl, va_sl, te_sl = slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(n_tr + n_va, len(all_ids))

    Y = paw_idx.loc[all_ids, META_COLS].to_numpy(dtype=np.int32)
    Y_tr, Y_va, Y_te = Y[tr_sl], Y[va_sl], Y[te_sl]

    # Load all cached 100% Apache-2.0 representations
    sig400 = np.load(GOLD / "siglip2_so400m_384_4tta.npz")["emb_4tta"].astype(np.float32)
    pel336 = np.load(GOLD / "pecore_l14_336_4tta.npz")["emb_4tta"].astype(np.float32)
    peb = l2n(np.load(COACH_V1 / "paw_pecore_gpu_cache.npz")["emb_full"].astype(np.float32))
    sigb = l2n(np.load(UP / "frozen_siglip_paw_224.npz")["emb"].astype(np.float32))
    nat = np.load(UP / "paw_native_3x3_features.npz")["X"].astype(np.float32)

    # Also load existing fine-tuned 224px coaching specialists (trained strictly on train_ids!)
    ft_pe_c = np.load(UP / "ft_pe_coach_seed42/preds_and_embs.npz")
    ft_sig_c = np.load(UP / "ft_siglip_coach_seed42/preds_and_embs.npz")

    X_highres = np.hstack([sig400, pel336, nat])
    X_all4 = np.hstack([sig400, pel336, peb, sigb, nat])

    print(f"=== ALL-4 LEVER 3: HIGH-RES 384/336 + 3x3 NATIVE PHOTO COACHING TEACHER (device={DEVICE}) ===", flush=True)

    # Stream 1: High-Res 384/336 + 3x3 3-seed GPU Multi-Task MLP (trained strictly on train_ids)
    mlp_va_hr, mlp_te_hr = train_coach_mlp(X_highres[tr_sl], Y_tr, X_highres[va_sl], Y_va, X_highres[te_sl])
    mlp_va_all, mlp_te_all = train_coach_mlp(X_all4[tr_sl], Y_tr, X_all4[va_sl], Y_va, X_all4[te_sl])

    # Stream 2: Per-attribute L2 Logistic on High-Res 384/336 + 3x3 (C selected strictly on VAL)
    lr_va = np.zeros((n_va, 12), dtype=np.float64)
    lr_te = np.zeros((n_te, 12), dtype=np.float64)
    sc_hr = StandardScaler().fit(X_highres[tr_sl])
    Xhr_tr = sc_hr.transform(X_highres[tr_sl])
    Xhr_va = sc_hr.transform(X_highres[va_sl])
    Xhr_te = sc_hr.transform(X_highres[te_sl])
    for ci in range(12):
        best_c, best_ap, best_m = 0.05, -1.0, None
        for c in (0.005, 0.02, 0.05, 0.15, 0.5):
            m = LogisticRegression(C=c, max_iter=400).fit(Xhr_tr, Y_tr[:, ci])
            ap = average_precision_score(Y_va[:, ci], m.predict_proba(Xhr_va)[:, 1])
            if ap > best_ap:
                best_ap, best_c, best_m = ap, c, m
        lr_va[:, ci] = best_m.predict_proba(Xhr_va)[:, 1]
        lr_te[:, ci] = best_m.predict_proba(Xhr_te)[:, 1]

    # Stream 3: Non-linear LightGBM on 3x3 native sharpness + LR/MLP high-res logits for Blur/Occlusion/Info/etc.
    lgb_va = np.zeros((n_va, 12), dtype=np.float64)
    lgb_te = np.zeros((n_te, 12), dtype=np.float64)
    # Build 5-fold OOF high-res LR logits inside TRAIN so LightGBM sees zero-leak logits + 3x3 native!
    tr_oof_hr = np.zeros((n_tr, 12), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for ci in range(12):
        for ftr, fva in skf.split(Xhr_tr, Y_tr[:, ci]):
            mf = LogisticRegression(C=0.03, max_iter=300).fit(Xhr_tr[ftr], Y_tr[ftr, ci])
            tr_oof_hr[fva, ci] = mf.predict_proba(Xhr_tr[fva])[:, 1]
    # Fit 5-fold OOF MLP on TRAIN for clean distillation soft targets too!
    tr_oof_mlp = np.zeros((n_tr, 12), dtype=np.float64)
    f_idx = np.zeros(n_tr, dtype=int)
    for fi, (_, fva) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(n_tr), Y_tr[:, 11])):
        f_idx[fva] = fi
    for fi in range(5):
        ftr, fva = f_idx != fi, f_idx == fi
        pv_f, _ = train_coach_mlp(X_highres[tr_sl][ftr], Y_tr[ftr], X_highres[tr_sl][fva], Y_tr[fva], X_highres[te_sl], seeds=(42, 137))
        tr_oof_mlp[fva] = pv_f

    for ci in range(12):
        F_tr = np.hstack([logit(np.clip(tr_oof_hr, 1e-5, 1 - 1e-5)), logit(np.clip(tr_oof_mlp, 1e-5, 1 - 1e-5)), nat[tr_sl]])
        F_va = np.hstack([logit(np.clip(lr_va, 1e-5, 1 - 1e-5)), logit(np.clip(mlp_va_hr, 1e-5, 1 - 1e-5)), nat[va_sl]])
        F_te = np.hstack([logit(np.clip(lr_te, 1e-5, 1 - 1e-5)), logit(np.clip(mlp_te_hr, 1e-5, 1 - 1e-5)), nat[te_sl]])
        gbm = lgb.LGBMClassifier(
            n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0, random_state=42 + ci, verbose=-1, n_jobs=6,
        )
        gbm.fit(F_tr, Y_tr[:, ci])
        lgb_va[:, ci] = gbm.predict_proba(F_va)[:, 1]
        lgb_te[:, ci] = gbm.predict_proba(F_te)[:, 1]

    # Optimal VAL-only convex blend across all 5 Apache-2.0 coaching streams per attribute!
    streams_va = {
        "hr384_336_mlp": mlp_va_hr,
        "all4_mlp": mlp_va_all,
        "hr384_336_lr": lr_va,
        "hr_nat_lgb": lgb_va,
        "ft224_pe_coach": ft_pe_c["val_aux"],
        "ft224_siglip_coach": ft_sig_c["val_aux"],
    }
    streams_te = {
        "hr384_336_mlp": mlp_te_hr,
        "all4_mlp": mlp_te_all,
        "hr384_336_lr": lr_te,
        "hr_nat_lgb": lgb_te,
        "ft224_pe_coach": ft_pe_c["test_aux"],
        "ft224_siglip_coach": ft_sig_c["test_aux"],
    }
    snames = list(streams_va.keys())

    ens_va = np.zeros((n_va, 12), dtype=np.float64)
    ens_te = np.zeros((n_te, 12), dtype=np.float64)
    # Build clean train-only soft targets for distilling our 10-epoch browser student!
    # (Strictly out-of-fold HR384/336 LR + HR384/336 MLP + old SigLIP2-coach train soft targets)
    old_sig_tr = np.load(UP / "unified_browser_pecore/siglip_train_soft_targets.npz")["aux_soft"]
    tr_soft_highres = 0.40 * tr_oof_mlp + 0.30 * tr_oof_hr + 0.30 * old_sig_tr

    weights_map = {}
    tip_report = {}
    for ci, col in enumerate(META_COLS):
        # Optimize log-loss on VAL in probability space (proper scoring rule -> better AP, AUC & calibration!)
        P_v = np.column_stack([streams_va[k][:, ci] for k in snames])
        P_t = np.column_stack([streams_te[k][:, ci] for k in snames])
        yv = Y_va[:, ci].astype(np.float64)

        def nll(w):
            w = np.maximum(w, 0)
            w = w / (w.sum() + 1e-12)
            p = np.clip(P_v @ w, 1e-6, 1 - 1e-6)
            return float(-np.mean(yv * np.log(p) + (1 - yv) * np.log(1 - p)))

        res = minimize(nll, np.ones(len(snames)) / len(snames), bounds=[(0, 1)] * len(snames), method="SLSQP",
                       constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
        w = np.maximum(res.x, 0)
        w /= w.sum()
        weights_map[col] = {k: round(float(v), 4) for k, v in zip(snames, w) if v >= 0.005}
        ens_va[:, ci] = P_v @ w
        ens_te[:, ci] = P_t @ w

    print("\n=== UNTOUCHED TEST PHOTO COACHING SCORECARD (n=1,466) — 384/336 + 3x3 NATIVE TEACHER ===", flush=True)
    aps_7 = []
    recs_7 = []
    precs_7 = []
    for col, bad in WARNING_SPECS:
        ci = META_COLS.index(col)
        yb_va, yb_te = (Y_va[:, ci] == bad).astype(int), (Y_te[:, ci] == bad).astype(int)
        pb_va = ens_va[:, ci] if bad == 1 else (1.0 - ens_va[:, ci])
        pb_te = ens_te[:, ci] if bad == 1 else (1.0 - ens_te[:, ci])
        thr, p_v, r_v = select_thr_val(yb_va, pb_va, floor=0.80)
        ap_te = float(average_precision_score(yb_te, pb_te))
        auc_te = float(roc_auc_score(yb_te, pb_te))
        yh = (pb_te >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(yb_te, yh, labels=[0, 1]).ravel()
        prec_te = float(tp / max(tp + fp, 1))
        rec_te = float(tp / max(tp + fn, 1))
        fpr_te = float(fp / max(fp + tn, 1))
        name_k = col if bad == 1 else f"not_{col}"
        aps_7.append(ap_te)
        recs_7.append(rec_te)
        precs_7.append(prec_te)
        tip_report[name_k] = {
            "ap": round(ap_te, 4), "auc": round(auc_te, 4),
            "val_prec": round(p_v, 4), "val_rec": round(r_v, 4),
            "test_prec": round(prec_te, 4), "test_rec": round(rec_te, 4), "test_fpr": round(fpr_te, 5),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "weights": weights_map[col],
        }
        print(
            f"  {name_k:12s}: AP={ap_te:.4f} | AUC={auc_te:.4f} | Prec={100*prec_te:5.1f}% | Rec={100*rec_te:5.1f}% | FPR={100*fpr_te:4.2f}%",
            flush=True,
        )

    mean_ap = float(np.mean(aps_7))
    mean_rec = float(np.mean(recs_7))
    mean_prec = float(np.mean(precs_7))
    print(f"\n>>> HIGH-RES 384/336 + 3x3 COACHING TEACHER: Mean 7-Tip AP={mean_ap:.4f} | Mean Prec={100*mean_prec:.1f}% | Mean Rec={100*mean_rec:.1f}%", flush=True)

    np.savez_compressed(
        DEST / "highres_coaching_teacher.npz",
        tr_soft_highres=tr_soft_highres.astype(np.float32),
        val_ens=ens_va.astype(np.float32),
        test_ens=ens_te.astype(np.float32),
    )
    rep = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "license": "100% Apache-2.0 (SigLIP2-SO400M-384 + PE-Core-L-14-336 + PE-Core-B + SigLIP2-B + 3x3 native)",
        "mean_7tip_ap": round(mean_ap, 4),
        "mean_7tip_prec": round(mean_prec, 4),
        "mean_7tip_rec": round(mean_rec, 4),
        "tips": tip_report,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (DEST / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"DONE in {rep['elapsed_s']}s -> {DEST / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
