"""Evaluate profile vs. photo-informed adoption risk with nested rescuer folds.

The notebook's original meta-learner folds use base OOF predictions whose underlying
models may have trained on the meta-validation fold. This runner prevents that: for
each outer fold, it rebuilds profile and photo features using only outer-training
rescuers, then scores the untouched outer rescuers. It is intentionally expensive.

Run from the repository root:
    python tools/evaluate_nested_photo_risk.py

Intermediate predictions are checkpointed under data/review/nested_photo_risk/ so
an interrupted run can resume without repeating completed base-model fits.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")

import nbformat
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "review" / "nested_photo_risk"
OUT.mkdir(parents=True, exist_ok=True)
os.environ["PETFINDER_RUN_DIR"] = str(OUT)

OUTER_FOLDS = 5
INNER_FOLDS = 4
SEED = 20261219


def notebook_context():
    """Load notebook preparation and photo helpers without exporting app artifacts."""
    os.chdir(ROOT / "notebooks")
    cells = nbformat.read("petfinder_fundraising_model.ipynb", as_version=4).cells
    code = [cell.source for cell in cells if cell.cell_type == "code"]
    ctx: dict = {}
    for block in code[:3]:
        exec(block, ctx)
    # Definitions up to (but not including) the original model-screen loop.
    exec(code[3].split("names = [")[0], ctx)
    # Prepare Pawpularity images and their independent metadata without fitting its baselines.
    exec(code[9].split("oof_mean =")[0], ctx)
    # Build the image cache, frozen encodings, and reusable distillation functions only.
    exec(code[10].split("oof_net = np.zeros")[0], ctx)
    os.chdir(ROOT)
    return ctx


def score_bundle(ctx, train_rows: np.ndarray, valid_rows: np.ndarray, seed: int):
    """Fit photo student on train_rows and return risk shifts for held-out valid_rows."""
    net, centre = ctx["fit_distilled_student"](ctx["paw_idx_all"], train_rows, seed)
    output = np.zeros(len(ctx["adopt_df"]), dtype=np.float64)
    photo_rows = ctx["photo_row"]
    use = np.isin(photo_rows, valid_rows) & ctx["is_first"]
    photo_indices = np.flatnonzero(use)
    if len(photo_indices):
        raw = ctx["photo_logits"](net, ctx["U_img"], photo_indices)[:, ctx["RISK_OUT"]]
        output[photo_rows[photo_indices]] = raw - centre
    return output


def probability_from_blend(ctx, train_rows: np.ndarray, y: np.ndarray,
                           valid_rows: np.ndarray, seed: int) -> np.ndarray:
    fit = ctx["fit_blend"](ctx["adopt_df"].iloc[train_rows], y[train_rows], seed)
    raw = fit(ctx["adopt_df"].iloc[valid_rows])
    return expit(raw)


def cached_prediction(path: Path, valid_rows: np.ndarray):
    if not path.exists():
        return None
    data = np.load(path)
    if not np.array_equal(data["rows"], valid_rows):
        raise ValueError(f"Cached split does not match current split: {path}")
    return data["profile"], data["photo_shift"]


def fit_photo_stack(train_profile: np.ndarray, train_shift: np.ndarray, y_train: np.ndarray,
                    valid_profile: np.ndarray, valid_shift: np.ndarray):
    """Fit only on outer-training OOF features; return probability for outer validation."""
    nonzero = train_shift != 0
    if nonzero.any():
        low, high = np.percentile(train_shift[nonzero], [1, 99])
        train_shift = np.clip(train_shift, low, high)
        valid_shift = np.clip(valid_shift, low, high)
    else:
        train_shift = np.zeros_like(train_shift)
        valid_shift = np.zeros_like(valid_shift)
    x_train = np.column_stack([logit(np.clip(train_profile, 1e-6, 1 - 1e-6)), train_shift])
    x_valid = np.column_stack([logit(np.clip(valid_profile, 1e-6, 1 - 1e-6)), valid_shift])
    model = LogisticRegression(C=1e6, max_iter=2000)
    model.fit(x_train, y_train)
    return model.predict_proba(x_valid)[:, 1]


def ece(prob, truth):
    bins = np.minimum((prob * 10).astype(int), 9)
    return float(np.abs(np.bincount(bins, weights=truth - prob)).sum() / len(truth))


def metrics(y, profile, with_photo):
    return {
        "profile": {
            "auc": float(roc_auc_score(y, profile)),
            "average_precision": float(average_precision_score(y, profile)),
            "brier": float(brier_score_loss(y, profile)),
            "ece_10": ece(profile, y),
        },
        "system_with_photo_fallback": {
            "auc": float(roc_auc_score(y, with_photo)),
            "average_precision": float(average_precision_score(y, with_photo)),
            "brier": float(brier_score_loss(y, with_photo)),
            "ece_10": ece(with_photo, y),
        },
        "delta_auc": float(roc_auc_score(y, with_photo) - roc_auc_score(y, profile)),
    }


def main():
    ctx = notebook_context()
    df = ctx["adopt_df"]
    y = ctx["y_adopt"]
    groups = ctx["groups"]
    has_first_photo = np.zeros(len(df), dtype=bool)
    has_first_photo[ctx["photo_row"][ctx["is_first"]]] = True
    ctx["paw_idx_all"] = np.arange(len(ctx["paw_df"]))
    profile_oof = np.zeros(len(df), dtype=np.float64)
    photo_oof = np.zeros(len(df), dtype=np.float64)
    system_oof = np.zeros(len(df), dtype=np.float64)
    fold_reports = []

    outer = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    for outer_id, (outer_train, outer_valid) in enumerate(outer.split(df, y, groups)):
        train_groups = set(groups[outer_train])
        valid_groups = set(groups[outer_valid])
        assert not train_groups & valid_groups
        inner_profile = np.zeros(len(outer_train), dtype=np.float64)
        inner_shift = np.zeros(len(outer_train), dtype=np.float64)
        inner = GroupKFold(n_splits=INNER_FOLDS, shuffle=True,
                           random_state=SEED + outer_id + 1)

        for inner_id, (inner_train_pos, inner_valid_pos) in enumerate(
                inner.split(outer_train, y[outer_train], groups[outer_train])):
            inner_train = outer_train[inner_train_pos]
            inner_valid = outer_train[inner_valid_pos]
            assert not set(groups[inner_train]) & set(groups[inner_valid])
            assert not set(groups[inner_train]) & valid_groups
            assert not set(groups[inner_valid]) & valid_groups
            checkpoint = OUT / f"outer_{outer_id}_inner_{inner_id}.npz"
            cached = cached_prediction(checkpoint, inner_valid)
            if cached is None:
                profile = probability_from_blend(ctx, inner_train, y, inner_valid,
                                                 SEED + outer_id * 100 + inner_id)
                all_shifts = score_bundle(ctx, inner_train, inner_valid,
                                          SEED + outer_id * 100 + inner_id)
                shift = all_shifts[inner_valid]
                np.savez_compressed(checkpoint, rows=inner_valid, profile=profile,
                                     photo_shift=shift)
            else:
                profile, shift = cached
            inner_profile[inner_valid_pos] = profile
            inner_shift[inner_valid_pos] = shift
            print(f"outer {outer_id + 1}/{OUTER_FOLDS} inner {inner_id + 1}/{INNER_FOLDS} complete",
                  flush=True)

        outer_checkpoint = OUT / f"outer_{outer_id}_validation.npz"
        cached = cached_prediction(outer_checkpoint, outer_valid)
        if cached is None:
            profile_valid = probability_from_blend(ctx, outer_train, y, outer_valid,
                                                   SEED + outer_id + 5000)
            all_shifts = score_bundle(ctx, outer_train, outer_valid, SEED + outer_id + 5000)
            shift_valid = all_shifts[outer_valid]
            np.savez_compressed(outer_checkpoint, rows=outer_valid, profile=profile_valid,
                                photo_shift=shift_valid)
        else:
            profile_valid, shift_valid = cached
        profile_oof[outer_valid] = profile_valid
        photo_oof[outer_valid] = fit_photo_stack(
            inner_profile, inner_shift, y[outer_train], profile_valid, shift_valid)
        system_valid = np.where(has_first_photo[outer_valid], photo_oof[outer_valid], profile_valid)
        system_oof[outer_valid] = system_valid
        report = metrics(y[outer_valid], profile_valid, system_valid)
        fold_reports.append({"fold": outer_id, "n": int(len(outer_valid)),
                             "rescuers": int(len(valid_groups)), **report})
        np.savez_compressed(OUT / "partial_oof.npz", profile=profile_oof,
                            photo_stack=photo_oof, system_with_fallback=system_oof,
                            complete_folds=np.array(outer_id + 1))
        print(json.dumps(fold_reports[-1]), flush=True)

    unique, group_idx = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(group_idx == i) for i in range(len(unique))]
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(1000):
        selected = rng.integers(0, len(members), size=len(members))
        rows = np.concatenate([members[i] for i in selected])
        if np.unique(y[rows]).size == 2:
            draws.append(roc_auc_score(y[rows], system_oof[rows]) -
                         roc_auc_score(y[rows], profile_oof[rows]))
    type_values = df.Type.to_numpy()
    slices = {}
    for name, mask in {
        "dogs": type_values == 1,
        "cats": type_values == 2,
        "has_first_photo": has_first_photo,
        "no_first_photo": ~has_first_photo,
    }.items():
        rows = np.flatnonzero(mask)
        if name == "has_first_photo":
            slice_prediction = photo_oof[rows]
        else:
            slice_prediction = system_oof[rows]
        if len(rows) and np.unique(y[rows]).size == 2:
            slices[name] = {"n": int(len(rows)),
                            **metrics(y[rows], profile_oof[rows], slice_prediction)}
    report = {
        "validation": "nested 5x4 GroupKFold by RescuerID",
        "cohort_rows": int(len(df)),
        "cohort_rescuers": int(len(unique)),
        "target": "AdoptionSpeed >= 3",
        "metrics": metrics(y, profile_oof, system_oof),
        "slices": slices,
        "paired_rescuer_bootstrap_auc_delta_95pct": [
            float(np.quantile(draws, .025)), float(np.quantile(draws, .975))
        ],
        "bootstrap_draws": len(draws),
        "folds": fold_reports,
        "promotion_gate": {
            "minimum_auc_gain": 0.005,
            "lower_ci_above_zero": True,
            "calibration_ece_max": 0.015,
            "status": "review metrics and app parity before deciding",
        },
        "decision_policy": "use photo-informed estimate only with a first photo; otherwise profile risk; goals and sponsor ordering remain profile-based",
    }
    np.savez_compressed(OUT / "nested_oof.npz", y=y, groups=np.asarray(groups, dtype=str),
                        profile=profile_oof, photo_stack=photo_oof,
                        system_with_fallback=system_oof)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    cache = ctx.get("CACHE")
    if cache and Path(cache).resolve().parent == OUT.resolve():
        shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted; completed fold predictions remain checkpointed in data/review/nested_photo_risk.",
              file=sys.stderr)
        raise
