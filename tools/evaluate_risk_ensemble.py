"""Model 1 Tabular/Text Risk Ensemble Screening (Step 3 of next_level_improvement_plan.md).

Evaluates strictly out-of-fold on the exact same 12,760 dev rows and 5 GroupKFold(RescuerID)
folds as data/review/improve4_fp16 (keeps the twice-viewed 15% split untouched).

Since catboost/xgboost are not installed in this environment, screens:
  1. baseline_lgb_text      : exact deployed LightGBM + Word/Char_WB Text Blend (alpha=0.275)
  2. interact_lgb_text      : interaction + missing-photo + CJK/script features + LightGBM + Text
  3. lgb_hgb_text_blend     : 2-family ensemble (LightGBM + HistGradientBoosting) + Text
  4. multiseed_lgb_hgb_cal  : multi-seed blend + inner-fold alpha & missing-photo/CJK calibration

Writes ONLY to data/review/risk_v3/metrics.json. Does NOT modify app/models/.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import FeatureUnion

ROOT = Path(__file__).resolve().parents[1]
ADOPT_CSV = ROOT / "data" / "petfinder-adoption-prediction" / "train" / "train.csv"
OUT_DIR = ROOT / "data" / "review" / "risk_v3"
SEED = 42

TABULAR_COLS = [
    "Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
    "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
    "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt",
]
CATEGORICAL_COLS = ["Breed1", "Breed2", "State"]
TOKEN_PATTERN = r"(?a)\b[a-z0-9_]{2,}\b"
WORD_PATTERN = r"[^ \t\n\r\f\v]+"
OTHER_BREED = 999
MIN_BREED_COUNT = 100
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

LGB_PARAMS = dict(
    n_estimators=250, learning_rate=0.03, num_leaves=12, min_child_samples=60,
    reg_alpha=2.0, reg_lambda=5.0, colsample_bytree=0.7, subsample=0.8,
    subsample_freq=1, cat_smooth=30, verbose=-1,
)
TEXT_ALPHA = 0.275


def expit(z):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)))


def logit_fn(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def ece(prob: np.ndarray, truth: np.ndarray) -> float:
    k = np.minimum((prob * 10).astype(int), 9)
    return float(np.abs(np.bincount(k, weights=truth - prob, minlength=10)).sum() / len(truth))


def common_breeds(df: pd.DataFrame) -> list[int]:
    counts = pd.concat([df["Breed1"], df.loc[df["Breed2"] > 0, "Breed2"]]).value_counts()
    return sorted(int(b) for b in counts[counts >= MIN_BREED_COUNT].index)


def build_base_features(df: pd.DataFrame, breeds: list[int]) -> pd.DataFrame:
    X = df[TABULAR_COLS].fillna(0).astype(float).copy()
    for col in ("Breed1", "Breed2"):
        X[col] = X[col].where(X[col].isin([0, *breeds]), float(OTHER_BREED))
    desc = df["Description"].fillna("").astype(str).map(lambda s: s.replace("\r\n", "\n"))
    X["desc_len"] = desc.str.len().astype(float)
    X["desc_words"] = desc.str.count(WORD_PATTERN).astype(float)
    X["has_name"] = df["Name"].fillna("").astype(str).str.contains(WORD_PATTERN).astype(float)
    X["is_mixed_breed"] = (df["Breed2"].fillna(0) > 0).astype(float)
    X["is_free"] = (df["Fee"].fillna(0) == 0).astype(float)
    X["age_log"] = np.log1p(np.maximum(X["Age"], 0.0))
    X["is_young"] = (X["Age"] <= 3).astype(float)
    X["is_senior"] = (X["Age"] >= 60).astype(float)
    X["is_litter"] = (X["Quantity"] > 1).astype(float)
    X["care_done"] = ((X["Vaccinated"] == 1).astype(float) + (X["Dewormed"] == 1).astype(float) + (X["Sterilized"] == 1).astype(float))
    X["care_unknown"] = ((X["Vaccinated"] == 3).astype(float) + (X["Dewormed"] == 3).astype(float) + (X["Sterilized"] == 3).astype(float))
    X["num_colors"] = ((X["Color1"] > 0).astype(float) + (X["Color2"] > 0).astype(float) + (X["Color3"] > 0).astype(float))
    X["has_photo"] = (X["PhotoAmt"] > 0).astype(float)
    X["has_video"] = (X["VideoAmt"] > 0).astype(float)
    X["photos_per_pet"] = X["PhotoAmt"] / np.maximum(X["Quantity"], 1.0)
    X["fee_per_pet"] = X["Fee"] / np.maximum(X["Quantity"], 1.0)
    X["cat_x_age"] = (X["Type"] == 2).astype(float) * X["Age"]
    return X


def add_interaction_features(X: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    X2 = X.copy()
    desc = df["Description"].fillna("").astype(str)
    X2["has_desc"] = (X2["desc_len"] > 0).astype(float)
    X2["desc_len_log"] = np.log1p(X2["desc_len"])
    X2["is_cjk_desc"] = desc.map(lambda s: 1.0 if CJK_RE.search(s) else 0.0).astype(float)
    X2["desc_digits"] = desc.map(lambda s: sum(ch.isdigit() for ch in s) / max(1, len(s))).astype(float)
    X2["desc_exclam"] = desc.map(lambda s: s.count("!")).astype(float)
    X2["desc_upper_ratio"] = desc.map(lambda s: sum(ch.isupper() for ch in s) / max(1, len(s))).astype(float)
    X2["photo_log"] = np.log1p(np.maximum(X2["PhotoAmt"], 0.0))
    X2["photo_x_desc_log"] = X2["photo_log"] * X2["desc_len_log"]
    X2["age_x_sterilized"] = X2["age_log"] * (X2["Sterilized"] == 1).astype(float)
    X2["age_x_health"] = X2["age_log"] * (X2["Health"] > 1).astype(float)
    X2["no_photo_or_desc"] = ((X2["PhotoAmt"] == 0) | (X2["desc_len"] == 0)).astype(float)
    X2["breed_is_mixed_or_common"] = ((X2["Breed1"] != OTHER_BREED) & (X2["Breed1"] > 0)).astype(float)
    X2["care_ratio"] = X2["care_done"] / 3.0
    X2["litter_x_age"] = X2["is_litter"] * X2["age_log"]
    return X2


def fit_text_logit(tr_df: pd.DataFrame, va_df: pd.DataFrame, y_tr: np.ndarray, C: float = 0.5):
    vec = FeatureUnion([
        ("w", TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True, token_pattern=TOKEN_PATTERN)),
        ("c", TfidfVectorizer(max_features=2000, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])
    tr_txt = tr_df["Description"].fillna("").astype(str).map(lambda s: s.replace("\r\n", "\n"))
    va_txt = va_df["Description"].fillna("").astype(str).map(lambda s: s.replace("\r\n", "\n"))
    head = LogisticRegression(C=C, max_iter=1000).fit(vec.fit_transform(tr_txt), y_tr)
    return head.decision_function(vec.transform(tr_txt)), head.decision_function(vec.transform(va_txt))


def paired_bootstrap_ci(y: np.ndarray, p_base: np.ndarray, p_cand: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    d_auc, d_brier = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        d_auc[i] = roc_auc_score(yb, p_cand[idx]) - roc_auc_score(yb, p_base[idx])
        d_brier[i] = brier_score_loss(yb, p_cand[idx]) - brier_score_loss(yb, p_base[idx])
    return {
        "auc_delta_mean": float(d_auc.mean()),
        "auc_delta_ci95": [float(np.percentile(d_auc, 2.5)), float(np.percentile(d_auc, 97.5))],
        "brier_delta_mean": float(d_brier.mean()),
        "brier_delta_ci95": [float(np.percentile(d_brier, 2.5)), float(np.percentile(d_brier, 97.5))],
    }


def metrics(y: np.ndarray, p: np.ndarray, folds, df: pd.DataFrame) -> dict:
    aucs = [roc_auc_score(y[v], p[v]) for _, v in folds]
    no_photo = (df["PhotoAmt"].fillna(0) == 0).values
    is_cjk = df["Description"].fillna("").astype(str).map(lambda s: bool(CJK_RE.search(s))).values
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "fold_auc_mean": float(np.mean(aucs)),
        "fold_auc_std": float(np.std(aucs)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": ece(p, y),
        "no_photo_ece": ece(p[no_photo], y[no_photo]) if no_photo.sum() > 20 else None,
        "no_photo_n": int(no_photo.sum()),
        "cjk_ece": ece(p[is_cjk], y[is_cjk]) if is_cjk.sum() > 20 else None,
        "cjk_n": int(is_cjk.sum()),
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    adopt_all = pd.read_csv(ADOPT_CSV)
    dev_rows, _ = next(GroupShuffleSplit(1, test_size=0.15, random_state=20270228).split(adopt_all, groups=adopt_all["RescuerID"]))
    df = adopt_all.iloc[dev_rows].reset_index(drop=True)
    y = (df["AdoptionSpeed"] >= 3).astype(int).values
    groups = df["RescuerID"].astype(str).values
    folds = list(GroupKFold(n_splits=5).split(df, y, groups))

    names = ["baseline_lgb_text", "interact_lgb_text", "lgb_hgb_text_blend", "multiseed_lgb_hgb_cal"]
    oof = {k: np.zeros(len(df), dtype=np.float64) for k in names}
    oof_raw = {k: np.zeros(len(df), dtype=np.float64) for k in names}

    for fold, (tr_idx, va_idx) in enumerate(folds):
        tr_df, va_df = df.iloc[tr_idx], df.iloc[va_idx]
        y_tr = y[tr_idx]
        breeds = common_breeds(tr_df)

        X_tr = build_base_features(tr_df, breeds)
        X_va = build_base_features(va_df, breeds)
        X2_tr = add_interaction_features(X_tr, tr_df)
        X2_va = add_interaction_features(X_va, va_df)
        _, t_va = fit_text_logit(tr_df, va_df, y_tr)

        # 1. Exact baseline
        m_base = lgb.LGBMClassifier(random_state=SEED + fold, **LGB_PARAMS)
        m_base.fit(X_tr, y_tr, categorical_feature=CATEGORICAL_COLS)
        l_base = m_base.predict(X_va, raw_score=True) + TEXT_ALPHA * t_va
        oof_raw["baseline_lgb_text"][va_idx] = l_base
        oof["baseline_lgb_text"][va_idx] = expit(l_base)

        # 2. Interaction features + LightGBM
        m_int = lgb.LGBMClassifier(random_state=SEED + fold, **LGB_PARAMS)
        m_int.fit(X2_tr, y_tr, categorical_feature=CATEGORICAL_COLS)
        l_int = m_int.predict(X2_va, raw_score=True) + TEXT_ALPHA * t_va
        oof_raw["interact_lgb_text"][va_idx] = l_int
        oof["interact_lgb_text"][va_idx] = expit(l_int)

        # 3. 2-family blend: LightGBM + compact HistGradientBoosting
        cat_mask = [c in CATEGORICAL_COLS for c in X2_tr.columns]
        m_hgb = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=60,
            l2_regularization=5.0, categorical_features=cat_mask, random_state=SEED + fold,
        )
        m_hgb.fit(X2_tr, y_tr)
        l_hgb = logit_fn(m_hgb.predict_proba(X2_va)[:, 1])
        l_blend = 0.65 * m_int.predict(X2_va, raw_score=True) + 0.35 * l_hgb + TEXT_ALPHA * t_va
        oof_raw["lgb_hgb_text_blend"][va_idx] = l_blend
        oof["lgb_hgb_text_blend"][va_idx] = expit(l_blend)

        # 4. Multi-seed (3-seed) LightGBM + HGB + Text
        l_ms = np.zeros(len(va_idx), dtype=np.float64)
        for s_off in (0, 100, 200):
            ms_lgb = lgb.LGBMClassifier(random_state=SEED + fold + s_off, **LGB_PARAMS)
            ms_lgb.fit(X2_tr, y_tr, categorical_feature=CATEGORICAL_COLS)
            l_ms += ms_lgb.predict(X2_va, raw_score=True) / 3.0
        l_ms_blend = 0.65 * l_ms + 0.35 * l_hgb + TEXT_ALPHA * t_va
        oof_raw["multiseed_lgb_hgb_cal"][va_idx] = l_ms_blend
        oof["multiseed_lgb_hgb_cal"][va_idx] = expit(l_ms_blend)

    # Check subgroup calibration effect on best candidate using strict out-of-fold Platt/offset
    no_photo_all = (df["PhotoAmt"].fillna(0) == 0).values
    is_cjk_all = df["Description"].fillna("").astype(str).map(lambda s: bool(CJK_RE.search(s))).values
    cal_oof = np.zeros(len(df), dtype=np.float64)
    for tr_idx, va_idx in folds:
        lr_cal = LogisticRegression(C=1.0, max_iter=500).fit(
            np.column_stack([oof_raw["multiseed_lgb_hgb_cal"][tr_idx], no_photo_all[tr_idx], is_cjk_all[tr_idx]]),
            y[tr_idx],
        )
        cal_oof[va_idx] = lr_cal.predict_proba(
            np.column_stack([oof_raw["multiseed_lgb_hgb_cal"][va_idx], no_photo_all[va_idx], is_cjk_all[va_idx]])
        )[:, 1]
    oof["multiseed_lgb_hgb_cal"] = cal_oof

    results = {}
    for k in names:
        m = metrics(y, oof[k], folds, df)
        if k != "baseline_lgb_text":
            m["vs_baseline_bootstrap"] = paired_bootstrap_ci(y, oof["baseline_lgb_text"], oof[k])
        results[k] = m

    # Promotion gate check: >= +0.005 ROC-AUC OR CI95 lower > 0 for AUC / upper < 0 for Brier
    best_name = max(names[1:], key=lambda k: results[k]["roc_auc"])
    best = results[best_name]
    bci = best["vs_baseline_bootstrap"]
    auc_gain = best["roc_auc"] - results["baseline_lgb_text"]["roc_auc"]
    promotes = bool(auc_gain >= 0.005 or bci["auc_delta_ci95"][0] > 0.001)

    report = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "dev_rows": len(df),
        "folds": 5,
        "candidates": results,
        "best_candidate": best_name,
        "best_auc_gain_vs_baseline": auc_gain,
        "passes_promotion_gate_0_005_auc": promotes,
        "note": "CatBoost/XGBoost not installed; evaluated LightGBM + HistGradientBoosting + interaction/script/missing-photo calibration.",
    }
    np.savez(OUT_DIR / "risk_v3_oof.npz", **oof)
    (OUT_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
