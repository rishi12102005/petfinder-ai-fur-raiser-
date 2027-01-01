"""Screen a name-plus-description text head against the current grouped-CV baseline.

This is an experiment only: it writes predictions and metrics under data/review and
never changes the deployed model. A clean, independent evaluation is still required
before promotion because the existing grouped folds have informed earlier work.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")

import nbformat
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "review" / "name_text_challenger"


def main() -> None:
    os.chdir(ROOT / "notebooks")
    cells = nbformat.read("petfinder_fundraising_model.ipynb", as_version=4).cells
    code = [cell.source for cell in cells if cell.cell_type == "code"]
    ctx: dict = {}
    for block in code[:3]:
        exec(block, ctx)
    # Load the deployed risk recipe and shared text helpers without running notebook exports.
    exec(code[3].split("names = [")[0], ctx)

    df, y, groups = ctx["adopt_df"], ctx["y_adopt"], ctx["groups"]
    params = dict(ctx["LGB_PARAMS"], n_jobs=3)
    pred_base = np.zeros(len(df), dtype=float)
    pred_name = np.zeros(len(df), dtype=float)
    fold_rows = []

    for fold, (tr, va) in enumerate(GroupKFold(n_splits=5).split(df, y, groups)):
        assert not set(groups[tr]).intersection(groups[va])
        train, valid = df.iloc[tr], df.iloc[va]
        breeds = ctx["common_breeds"](train)
        xtr, _ = ctx["build_adoption_features"](train, breeds=breeds, text=False)
        xva, _ = ctx["build_adoption_features"](valid, breeds=breeds, text=False)
        tree = ctx["lgb"].LGBMClassifier(**params, random_state=ctx["SEED"] + fold)
        tree.fit(xtr, y[tr], categorical_feature=ctx["CATEGORICAL_COLS"])
        tree_train_logit = tree.predict(xtr, raw_score=True)
        tree_valid_logit = tree.predict(xva, raw_score=True)

        text_train = train["Description"].fillna("").astype(str).map(ctx["normalize_text"])
        text_valid = valid["Description"].fillna("").astype(str).map(ctx["normalize_text"])
        text_train_named = (
            "petname " + train["Name"].fillna("").astype(str) + " description " + text_train
        )
        text_valid_named = (
            "petname " + valid["Name"].fillna("").astype(str) + " description " + text_valid
        )

        def fit_head(train_text, valid_text):
            vec = FeatureUnion([
                ("w", TfidfVectorizer(max_features=2000, ngram_range=(1, 2),
                                      sublinear_tf=True, token_pattern=ctx["TOKEN_PATTERN"])),
                ("c", TfidfVectorizer(max_features=2000, analyzer="char_wb", ngram_range=(3, 5),
                                      sublinear_tf=True)),
            ])
            train_matrix = vec.fit_transform(train_text)
            valid_matrix = vec.transform(valid_text)
            head = LogisticRegression(C=0.5, max_iter=1000)
            head.fit(train_matrix, y[tr])
            return (head.decision_function(train_matrix), head.decision_function(valid_matrix))

        # Match the current head's alpha without using validation labels.
        dtr, dva = fit_head(text_train, text_valid)
        ntr, nva = fit_head(text_train_named, text_valid_named)
        alpha = ctx["TEXT_ALPHA"]
        # The deployed blend uses tree raw scores plus text logits before sigmoid.
        from scipy.special import expit

        base = expit(tree_valid_logit + alpha * dva)
        named = expit(tree_valid_logit + alpha * nva)
        pred_base[va], pred_name[va] = base, named
        fold_rows.append({
            "fold": fold,
            "n": int(len(va)),
            "rescuers": int(len(set(groups[va]))),
            "baseline_auc": float(roc_auc_score(y[va], base)),
            "name_auc": float(roc_auc_score(y[va], named)),
            "delta_auc": float(roc_auc_score(y[va], named) - roc_auc_score(y[va], base)),
        })
        print(f"fold {fold + 1}: base={fold_rows[-1]['baseline_auc']:.5f} "
              f"name={fold_rows[-1]['name_auc']:.5f} "
              f"delta={fold_rows[-1]['delta_auc']:+.5f}", flush=True)

    # Paired nonparametric bootstrap: sample rescuers, retaining every row for each draw.
    unique_groups, group_idx = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(group_idx == i) for i in range(len(unique_groups))]
    rng = np.random.default_rng(20261219)
    delta_draws = []
    for _ in range(1000):
        selected = rng.integers(0, len(members), size=len(members))
        rows = np.concatenate([members[i] for i in selected])
        if np.unique(y[rows]).size == 2:
            delta_draws.append(roc_auc_score(y[rows], pred_name[rows]) -
                               roc_auc_score(y[rows], pred_base[rows]))

    result = {
        "candidate": "TF-IDF over pet name + description",
        "split": "5-fold GroupKFold by RescuerID, same development cohort as prior work",
        "fresh_holdout_available": False,
        "baseline": {
            "auc": float(roc_auc_score(y, pred_base)),
            "average_precision": float(average_precision_score(y, pred_base)),
            "brier": float(brier_score_loss(y, pred_base)),
        },
        "candidate_metrics": {
            "auc": float(roc_auc_score(y, pred_name)),
            "average_precision": float(average_precision_score(y, pred_name)),
            "brier": float(brier_score_loss(y, pred_name)),
        },
        "delta_auc": float(roc_auc_score(y, pred_name) - roc_auc_score(y, pred_base)),
        "paired_rescuer_bootstrap_delta_auc_95pct": [
            float(np.quantile(delta_draws, 0.025)), float(np.quantile(delta_draws, 0.975))
        ],
        "paired_rescuer_bootstrap_draws": int(len(delta_draws)),
        "folds": fold_rows,
        "promotion_status": "screen only; existing folds are not an untouched final holdout",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "predictions.npz", y=y, groups=groups,
                        baseline=pred_base, candidate=pred_name)
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
