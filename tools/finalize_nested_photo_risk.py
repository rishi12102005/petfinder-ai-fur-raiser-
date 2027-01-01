"""Recompute app-realistic metrics from a completed nested photo-risk run.

The photo estimate is optional in the prototype. This script uses the profile-only
probability when a listing has no first-photo file, and also scores the currently
shipped risk-head coefficients on the nested OOF inputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data" / "review" / "nested_photo_risk"


def score(y, p):
    bins = np.minimum((p * 10).astype(int), 9)
    return {
        "auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece_10": float(np.abs(np.bincount(bins, weights=y - p)).sum() / len(y)),
    }


def bootstrap_delta(y, groups, base, candidate, seed=20261219, draws=1000):
    unique, group_idx = np.unique(groups, return_inverse=True)
    rows_per_group = [np.flatnonzero(group_idx == i) for i in range(len(unique))]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        chosen = rng.integers(0, len(unique), size=len(unique))
        rows = np.concatenate([rows_per_group[i] for i in chosen])
        if np.unique(y[rows]).size == 2:
            values.append(roc_auc_score(y[rows], candidate[rows]) -
                          roc_auc_score(y[rows], base[rows]))
    return [float(np.quantile(values, .025)), float(np.quantile(values, .975))]


def main():
    raw = pd.read_csv(ROOT / "data/petfinder-adoption-prediction/train/train.csv")
    dev_idx, _ = next(GroupShuffleSplit(n_splits=1, test_size=.15,
                                        random_state=20270228).split(raw, groups=raw.RescuerID))
    df = raw.iloc[dev_idx].reset_index(drop=True)
    target = (df.AdoptionSpeed.to_numpy() >= 3).astype(np.int8)
    groups = df.RescuerID.astype(str).to_numpy()
    saved = np.load(RUN / "nested_oof.npz")
    if not np.array_equal(saved["y"], target) or len(saved["profile"]) != len(groups):
        raise ValueError("Nested OOF file does not align with the current rescuer development cohort")
    profile = saved["profile"].astype(float)
    stack_key = "photo_stack" if "photo_stack" in saved.files else "photo_informed"
    nested_stacked = saved[stack_key].astype(float)

    # Rebuild the exact image availability mask used by the notebook's photo branch.
    image_dir = ROOT / "data/petfinder-adoption-prediction/train_images"
    first_photo_ids = {p.stem[:-2] for p in image_dir.glob("*-1.jpg")}
    has_photo = df.PetID.isin(first_photo_ids).to_numpy()
    system = np.where(has_photo, nested_stacked, profile)

    # Evaluate the shipped head without changing its coefficients.
    metadata = json.loads((ROOT / "app/models/photo_model.json").read_text(encoding="utf-8"))
    head = metadata["risk_head"]
    shifts = np.zeros(len(df), dtype=float)
    for fold in range(5):
        part = np.load(RUN / f"outer_{fold}_validation.npz")
        shifts[part["rows"]] = part["photo_shift"]
    shift = np.clip(shifts, head["low"], head["high"])
    current_head = expit(
        head["intercept"]
        + head["coef_profile"] * logit(np.clip(profile, 1e-6, 1 - 1e-6))
        + head["coef_photo"] * shift
    )
    current_system = np.where(has_photo, current_head, profile)

    type_values = df.Type.to_numpy()
    slice_masks = {
        "dogs": type_values == 1,
        "cats": type_values == 2,
        "has_first_photo": has_photo,
        "no_first_photo": ~has_photo,
    }
    slices = {}
    for label, mask in slice_masks.items():
        if mask.any() and np.unique(target[mask]).size == 2:
            candidate = current_head[mask] if label == "has_first_photo" else current_system[mask]
            baseline = profile[mask]
            slices[label] = {"n": int(mask.sum()), "profile": score(target[mask], baseline),
                             "candidate": score(target[mask], candidate),
                             "delta_auc": float(roc_auc_score(target[mask], candidate)
                                                - roc_auc_score(target[mask], baseline))}

    report = {
        "validation": "nested 5x4 GroupKFold by RescuerID; existing app head scored on outer-fold photo shifts",
        "cohort_rows": int(len(df)),
        "cohort_rescuers": int(len(np.unique(groups))),
        "target": "AdoptionSpeed >= 3",
        "photo_rows": int(has_photo.sum()),
        "profile_only": score(target, profile),
        "nested_stack_with_profile_fallback": score(target, system),
        "nested_stack_auc_delta_95pct": bootstrap_delta(target, groups, profile, system),
        "existing_app_head_with_profile_fallback": score(target, current_system),
        "existing_app_head_auc_delta_95pct": bootstrap_delta(target, groups, profile, current_system),
        "slices": slices,
        "promotion_gate": {
            "minimum_auc_gain": .005,
            "cluster_interval_lower_above_zero": True,
            "overall_ece_max": .015,
            "funding_goals_and_sponsor_order": "profile-only",
        },
        "notes": [
            "Outer folds are held out by rescuer. Inner folds generate the stacker training features.",
            "Rows without a first photo use profile risk, matching app fallback behavior.",
            "Subgroup calibration should be reported with the overall result; it is not implied by overall ECE.",
        ],
    }
    (RUN / "final_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
