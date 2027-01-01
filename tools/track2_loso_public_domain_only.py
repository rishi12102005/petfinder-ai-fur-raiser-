"""Strictly FAQ #772118 Commercial-License-Clean 6-Shelter Public-Domain-ONLY LOSO + Pooled Benchmark.

Excludes Figshare Orange County (CA) and Irvine (CA) which have null/unverified licenses.
Uses ONLY the 6 US municipal open-data shelters (US Government Public Domain):
  - Austin Animal Center (TX)
  - Dallas Animal Services (TX)
  - San Jose Animal Care Center (CA)
  - Long Beach Animal Care Services (CA)
  - Montgomery County Animal Services (MD)
  - Sonoma County (CA)
"""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, accuracy_score

ROOT = Path("D:/petfinder-ai-fur-good")
PARQ = ROOT / "data/review/track2_loso_shelter/unified_8_shelters.parquet"
OUT = ROOT / "data/review/track2_loso_shelter/public_domain_6shelter_report.json"

PUBLIC_DOMAIN_SHELTERS = [
    "Austin Animal Center (TX)",
    "Dallas Animal Services (TX)",
    "San Jose Animal Care Center (CA)",
    "Long Beach Animal Care Services (CA)",
    "Montgomery County Animal Services (MD)",
    "Sonoma County (CA)",
]

CAT_COLS = ["species", "sex_group", "intake_type", "intake_cond", "breed_canon", "color_canon"]
NUM_COLS = [
    "altered", "age_years", "has_name", "is_mixed", "sin_doy", "cos_doy", "dow", "is_weekend",
    "congestion_ratio", "surge_ratio", "sp_share_30", "past_adopt_share_90",
    "past_long_90", "past_sp_long_90", "age_missing", "is_baby", "is_senior", "stay_log",
]

def ece_10(y, p):
    bins = np.linspace(0, 1, 11)
    e = 0.0
    for i in range(10):
        m = (p >= bins[i]) & (p < bins[i+1] if i < 9 else p <= bins[i+1])
        if m.sum() > 0:
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)

def eval_bin(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    sel = (p <= 0.25) | (p >= 0.75)
    return {
        "n": int(len(y)),
        "pos_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece_10": ece_10(y, p),
        "accuracy": float(accuracy_score(y, p >= 0.5)),
        "sel25_cov": float(sel.mean()),
        "sel25_acc": float(accuracy_score(y[sel], p[sel] >= 0.5)) if sel.sum() else None,
    }

def fit_lgb(df_tr, y_tr, df_te, feat_cols, cat_cols):
    m = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=350,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=8,
        verbose=-1,
    )
    m.fit(df_tr[feat_cols], y_tr, categorical_feature=cat_cols)
    return m.predict_proba(df_te[feat_cols])[:, 1]

def main():
    t0 = time.time()
    df = pd.read_parquet(PARQ)
    df = df[df["shelter"].isin(PUBLIC_DOMAIN_SHELTERS)].copy()
    feat_cols = CAT_COLS + NUM_COLS
    for c in CAT_COLS:
        df[c] = df[c].astype(str).astype("category")

    print(f"Public-Domain-ONLY 6 shelters: {len(df):,} stays across {df['shelter'].nunique()} shelters", flush=True)

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "license_compliance": "FAQ #772118 Commercial-Use Clean (US Municipal Public Domain ONLY; Figshare Orange County & Irvine excluded from BOTH train and test)",
        "n_shelters": int(df["shelter"].nunique()),
        "total_stays": int(len(df)),
        "shelter_counts": {k: int(v) for k, v in df["shelter"].value_counts().items()},
        "features_used": feat_cols,
    }

    for task_name, sub_mask, target_col in [
        ("eventual_adoptions_ge_30d", df["is_adopted"] == 1, "long_stay_30"),
        ("all_intake_competing_risk_not_adopted_30d", np.ones(len(df), dtype=bool), "not_adopted_30d"),
    ]:
        sub = df[sub_mask].dropna(subset=[target_col]).copy()
        sub[target_col] = sub[target_col].astype(int)
        per_shelter = {}
        zs_aucs, loc_aucs, pool_aucs = [], [], []
        for sh in PUBLIC_DOMAIN_SHELTERS:
            s_df = sub[sub["shelter"] == sh]
            years = sorted(s_df["year"].dropna().unique())
            test_year = None
            for yr in reversed(years):
                tmp = s_df[s_df["year"] == yr]
                if len(tmp) >= 500 and tmp[target_col].nunique() == 2:
                    test_year = int(yr)
                    break
            if test_year is None:
                continue
            te_df = s_df[s_df["year"] == test_year].copy()
            loc_tr = s_df[s_df["year"] < test_year].copy()
            zs_tr = sub[sub["shelter"] != sh].copy()
            pool_tr = pd.concat([zs_tr, loc_tr], ignore_index=True)

            p_zs = fit_lgb(zs_tr, zs_tr[target_col].to_numpy(), te_df, feat_cols, CAT_COLS)
            p_loc = fit_lgb(loc_tr, loc_tr[target_col].to_numpy(), te_df, feat_cols, CAT_COLS)
            p_pool = fit_lgb(pool_tr, pool_tr[target_col].to_numpy(), te_df, feat_cols, CAT_COLS)

            y_te = te_df[target_col].to_numpy()
            m_zs = eval_bin(y_te, p_zs)
            m_loc = eval_bin(y_te, p_loc)
            m_pool = eval_bin(y_te, p_pool)
            zs_aucs.append(m_zs["roc_auc"])
            loc_aucs.append(m_loc["roc_auc"])
            pool_aucs.append(m_pool["roc_auc"])
            per_shelter[sh] = {
                "test_year": test_year,
                "local_train_n": int(len(loc_tr)),
                "zero_shot_loso_5pd": m_zs,
                "single_shelter_local": m_loc,
                "pooled_6_pd": m_pool,
            }
            print(f"  [{task_name}] {sh:38s} (yr={test_year}, n={len(te_df):5d}) | ZS={m_zs['roc_auc']:.4f} | Local={m_loc['roc_auc']:.4f} | Pool6={m_pool['roc_auc']:.4f}", flush=True)
        out[task_name] = {
            "total_rows": int(len(sub)),
            "mean_zero_shot_loso_auc": float(np.mean(zs_aucs)),
            "mean_single_shelter_local_auc": float(np.mean(loc_aucs)),
            "mean_pooled_6_pd_auc": float(np.mean(pool_aucs)),
            "per_shelter": per_shelter,
        }
    out["elapsed_s"] = round(time.time() - t0, 2)
    OUT.write_text(json.dumps(out, indent=2))
    print(f"DONE in {out['elapsed_s']}s -> {OUT}", flush=True)

if __name__ == "__main__":
    main()
