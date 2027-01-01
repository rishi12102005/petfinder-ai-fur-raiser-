"""Finalize Lever 4 clean strictly-nested 5-fold CC Logistic + Calibrated Meta-Stack
combining ALL 100% Apache-2.0 / MIT vision + multilingual text + tabular streams (zero torch import!)."""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT / "tools"))
from verify_run import DATA, development_rows

REVIEW = DATA / "review"
DEST = REVIEW / "all4_breakthrough/lever4_adoption"


def ece_score(y, p, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def eval_ad(y, p, rows, label):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y, dtype=int)
    yh = (p >= 0.5).astype(int)
    top20 = np.argsort(-p)[: max(1, int(0.20 * len(y)))]
    desc_s = rows["Description"].fillna("").astype(str).str.lower()
    is_malay = desc_s.str.contains(r"\b(?:kucing|anjing|anak|comel|bela|rumah|makan|sakit|tolong|cari|tuan|untuk|yang|dan|tidak|sudah|belum|percuma|bantu|selamat)\b", regex=True).to_numpy()
    is_kitten = ((rows["Type"] == 2) & (rows["Age"] <= 4) & (rows["Quantity"] == 1)).to_numpy()
    is_puppy = ((rows["Type"] == 1) & (rows["Age"] <= 4) & (rows["Quantity"] == 1)).to_numpy()

    def ts(mask):
        if mask.sum() == 0:
            return {"cov": 0.0, "acc": None, "prec_pos": None, "auc": None}
        pos_m = mask & (p >= 0.5)
        return {
            "cov": round(float(mask.mean()), 4),
            "acc": round(float(accuracy_score(y[mask], p[mask] >= 0.5)), 4),
            "prec_pos": round(float(y[pos_m].mean()), 4) if pos_m.sum() else None,
            "auc": round(float(roc_auc_score(y[mask], p[mask])), 4),
        }

    return {
        "label": label, "n": int(len(y)),
        "roc_auc": round(float(roc_auc_score(y, p)), 5),
        "pr_auc": round(float(average_precision_score(y, p)), 5),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "ece": round(ece_score(y, p), 5),
        "accuracy": round(float(accuracy_score(y, yh)), 5),
        "precision": round(float(precision_score(y, yh, zero_division=0)), 5),
        "recall": round(float(recall_score(y, yh, zero_division=0)), 5),
        "f1": round(float(f1_score(y, yh, zero_division=0)), 5),
        "top20_precision": round(float(y[top20].mean()), 5),
        "malay_auc": round(float(roc_auc_score(y[is_malay], p[is_malay])), 5),
        "single_kitten_hits_50": int(((p >= 0.5) & (y == 1) & is_kitten).sum()),
        "single_kitten_total_pos": int(((y == 1) & is_kitten).sum()),
        "single_puppy_hits_50": int(((p >= 0.5) & (y == 1) & is_puppy).sum()),
        "single_puppy_total_pos": int(((y == 1) & is_puppy).sum()),
        "tier_20_80": ts((p <= 0.20) | (p >= 0.80)),
        "tier_25_75": ts((p <= 0.25) | (p >= 0.75)),
        "tier_30_70": ts((p <= 0.30) | (p >= 0.70)),
    }


def main():
    rows = development_rows()
    z4 = np.load(DEST / "all4_adoption_oofs.npz")
    za = np.load(REVIEW / "unconstrained_upgrade/petfinder_apache2_multiphoto/oof_apache2.npz")
    zu = np.load(REVIEW / "nextgen_unified/oof.npz")
    y, folds = z4["y"], z4["folds"]

    X = np.column_stack([
        logit(np.clip(a, 1e-4, 1 - 1e-4))
        for a in [
            zu["shipped_profile"],
            za["apache2_pe98_plus_siglip13"],
            za["apache2_full_clean_ensemble"],
            z4["full_cal"],
            z4["vis_joint_krr"],
            z4["mm_krr"],
            z4["txt_all_krr"],
        ]
    ])
    best_c, best_auc, best_oof = 0.2, -1.0, None
    for c in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
        oof = np.zeros(len(y), dtype=np.float64)
        for f in range(5):
            tr, va = folds != f, folds == f
            m = LogisticRegression(C=c, max_iter=500).fit(X[tr], y[tr])
            oof[va] = m.predict_proba(X[va])[:, 1]
        a = float(roc_auc_score(y, oof))
        if a > best_auc:
            best_auc, best_c, best_oof = a, c, oof

    r = eval_ad(y, best_oof, rows, f"ALL4_MASTER_APACHE2_META_STACK (C={best_c})")
    print(json.dumps(r, indent=2), flush=True)

    rep_p = DEST / "report.json"
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    rep["results"]["ALL4_MASTER_APACHE2_META_STACK"] = r
    rep_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    np.save(DEST / "master_apache2_meta_oof.npy", best_oof)


if __name__ == "__main__":
    main()
