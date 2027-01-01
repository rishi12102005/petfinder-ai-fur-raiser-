"""Decide whether a retrained photo model replaces the shipped improve4_fp16 network.

The rules below were committed before the first unified_v4 training run. Two arms are tried (with and without
external tip photos), so intervals are 97.5% instead of 95%. Draws resample whole photo groups or rescuers.

Usage: python tools/gate_photo_arm.py data/review/unified_v4/no_external data/review/unified_v4/external
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "data/review/improve4_fp16"
RISK_MARGIN = -0.003       # photo-risk ROC-AUC: the whole interval must stay above this
TIP_PRECISION = 0.80       # with cut-offs chosen on other folds; a tip below this is switched off
MAX_ONNX_BYTES = 6_500_000
EXTERNAL_MIN_AP_GAIN = 0.01  # external photos must earn their place: the notebook has to fetch them
DRAWS = 1000
TAILS = [1.25, 98.75]
FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]
CORE4 = ["Blur", "Occlusion", "Info", "Collage"]


def predictions(folder, n):
    pred, groups = np.full((n, 13), np.nan), np.full(n, -1)
    for i in range(5):
        part = np.load(folder / f"split_{i}.npz")
        pred[part["idx"]], groups[part["idx"]] = part["pred"], part["groups"]
    assert np.isfinite(pred).all() and (groups >= 0).all()
    return pred, groups


def group_weights(groups, seed=20261222):
    """Row weights for each draw of whole groups with replacement."""
    _, code = np.unique(groups, return_inverse=True)
    k = code.max() + 1
    rng = np.random.default_rng(seed)
    for _ in range(DRAWS):
        yield np.bincount(rng.integers(0, k, k), minlength=k)[code]


def interval(draws):
    return np.percentile(draws, TAILS).round(5).tolist()


def core4_ap(flags, pred, w=None):
    return float(np.mean([average_precision_score(flags[f], pred[:, 1 + FLAGS.index(f)], sample_weight=w) for f in CORE4]))


def main():
    paw = pd.read_csv(ROOT / "data/petfinder-pawpularity-score/train.csv")
    y = paw.Pawpularity.to_numpy(float)
    source = pd.read_csv(ROOT / "data/petfinder-adoption-prediction/train/train.csv")
    dev, _ = next(GroupShuffleSplit(1, test_size=0.15, random_state=20270228).split(source, groups=source.RescuerID))
    risk_y = (source.iloc[dev].AdoptionSpeed >= 3).to_numpy(int)
    rescuers = source.iloc[dev].RescuerID.astype(str).to_numpy()
    base, groups = predictions(BASELINE, len(y))
    base_risk = np.load(BASELINE / "photo_risk.npz")["with_photo"]
    rmse = lambda p, w=None: float(np.sqrt(np.average((np.clip(p[:, 0] * 100, 1, 100) - y) ** 2, weights=w)))
    report = {"baseline": {"rmse": rmse(base), "photo_risk_auc": roc_auc_score(risk_y, base_risk), "core4_ap": core4_ap(paw, base)}}
    arms = {}
    for folder in map(Path, sys.argv[1:]):
        folder = ROOT / folder
        saved = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        assert not saved["smoke"], "a smoke run cannot be promoted"
        pred, own_groups = predictions(folder, len(y))
        assert np.array_equal(groups, own_groups), "folds must match the baseline"
        risk = np.load(folder / "photo_risk.npz")["with_photo"]
        d_rmse = [rmse(pred, w) - rmse(base, w) for w in group_weights(groups)]
        d_risk = [roc_auc_score(risk_y, risk, sample_weight=w) - roc_auc_score(risk_y, base_risk, sample_weight=w)
                  for w in group_weights(rescuers)]
        meta = json.loads((folder / "models/photo_model.json").read_text(encoding="utf-8"))
        shipped = [t["precision"] for t in meta["tips"]] + ([meta["blur_calibrator"]["precision"]] if "blur_calibrator" in meta else [])
        rules = {
            "rmse_interval_below_zero": interval(d_rmse)[1] < 0,
            "photo_risk_not_worse": interval(d_risk)[0] > RISK_MARGIN,
            "every_shown_tip_precise": len(shipped) > 0 and min(shipped) >= TIP_PRECISION,
            "size": (folder / "models/photo_model.onnx").stat().st_size <= MAX_ONNX_BYTES,
        }
        arms[folder.name] = pred
        report[folder.name] = {
            "rmse": rmse(pred), "rmse_change": rmse(pred) - rmse(base), "rmse_interval": interval(d_rmse),
            "photo_risk_auc": roc_auc_score(risk_y, risk), "photo_risk_interval": interval(d_risk),
            "core4_ap": core4_ap(paw, pred), "tips": saved["in_domain_tips_pawpularity_oof"]["tips"],
            "rules": rules, "passes": all(rules.values()),
        }
    if {"external", "no_external"} <= set(arms):
        gain = [core4_ap(paw, arms["external"], w) - core4_ap(paw, arms["no_external"], w) for w in group_weights(groups)]
        point = core4_ap(paw, arms["external"]) - core4_ap(paw, arms["no_external"])
        report["external_over_no_external"] = {"core4_ap_gain": point, "interval": interval(gain),
                                               "clearly_better": point >= EXTERNAL_MIN_AP_GAIN and interval(gain)[0] > 0}
        passing = [a for a in ("no_external", "external") if report[a]["passes"]]
        if len(passing) == 2:
            passing = ["external" if report["external_over_no_external"]["clearly_better"] else "no_external"]
        report["decision"] = passing[0] if passing else "keep improve4_fp16"
    print(json.dumps(report, indent=2, default=lambda v: v.item()))


if __name__ == "__main__":
    main()
