"""In-domain Pawpularity-only threshold & blur_calibrator (logit + lap_center50) diagnostic.

Strictly read-only on data/review/verified_photo_tips_v2/{val,test}_predictions.npz.
Eliminates cross-domain threshold contamination from Kwentar Blur scenes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
PAW_IMG_DIR = ROOT / "data" / "petfinder-pawpularity-score" / "train"
RUN_DIR = ROOT / "data" / "review" / "verified_photo_tips_v2"
OUT_JSON = RUN_DIR / "paw_in_domain_calibration.json"

TARGETS = ["Blur", "Occlusion", "Info", "Collage", "Near", "Face", "Eyes", "Truncated"]
WARNING_SPECS = [
    ("Blur", "Blur", 1),
    ("Occlusion", "Occlusion", 1),
    ("Info", "Info", 1),
    ("Collage", "Collage", 1),
    ("not_Near", "Near", 0),
    ("not_Face", "Face", 0),
    ("not_Eyes", "Eyes", 0),
]
PRECISION_FLOOR = 0.80


def lap_center50(path: Path) -> float:
    with Image.open(path) as src:
        rgb = np.asarray(ImageOps.exif_transpose(src).convert("RGB"), dtype=np.float64)
    h, w, _ = rgb.shape
    y0, x0 = h // 4, w // 4
    crop = rgb[y0 : h - y0, x0 : w - x0]
    if crop.shape[0] < 3 or crop.shape[1] < 3:
        return 0.0
    luma = (0.299 * crop[..., 0] + 0.587 * crop[..., 1] + 0.114 * crop[..., 2]) / 255.0
    lap = (
        luma[:-2, 1:-1] + luma[2:, 1:-1] + luma[1:-1, :-2] + luma[1:-1, 2:] - 4.0 * luma[1:-1, 1:-1]
    )
    return float(np.log1p(np.var(lap) * 1e4))


def best_threshold(y: np.ndarray, p: np.ndarray, floor: float = PRECISION_FLOOR) -> dict:
    prec, rec, th = precision_recall_curve(y, p)
    valid = np.where(prec[:-1] >= floor)[0]
    if len(valid) == 0:
        return {"enabled": False, "threshold": None, "val_precision": None, "val_recall": None}
    idx = valid[int(np.argmax(rec[valid]))]
    return {
        "enabled": True,
        "threshold": float(th[idx]),
        "val_precision": float(prec[idx]),
        "val_recall": float(rec[idx]),
    }


def eval_at(y: np.ndarray, p: np.ndarray, thr: float | None) -> dict:
    ap = float(average_precision_score(y, p))
    if thr is None:
        return {"ap": ap, "enabled": False}
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    prec = float(tp / (tp + fp)) if (tp + fp) else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0
    return {
        "ap": ap,
        "enabled": True,
        "threshold": float(thr),
        "precision": prec,
        "recall": rec,
        "fpr": fpr,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main():
    val = np.load(RUN_DIR / "val_predictions.npz", allow_pickle=True)
    test = np.load(RUN_DIR / "test_predictions.npz", allow_pickle=True)
    mixed_metrics = json.loads((RUN_DIR / "metrics.json").read_text(encoding="utf-8"))

    v_paw = val["source"] == "pawpularity"
    t_paw = test["source"] == "pawpularity"

    report = {
        "classification": "pawpularity_only_in_domain_calibration",
        "val_paw_n": int(v_paw.sum()),
        "test_paw_n": int(t_paw.sum()),
        "precision_floor": PRECISION_FLOOR,
        "targets": {},
    }

    for warn_name, tgt_name, bad_val in WARNING_SPECS:
        j = TARGETS.index(tgt_name)
        yv = val["targets"][v_paw, j].astype(int)
        pv = val["probs"][v_paw, j].astype(np.float64)
        yt = test["targets"][t_paw, j].astype(int)
        pt = test["probs"][t_paw, j].astype(np.float64)
        if bad_val == 0:
            yv, pv = 1 - yv, 1.0 - pv
            yt, pt = 1 - yt, 1.0 - pt

        mixed_thr = mixed_metrics["inner_val_thresholds"][warn_name]["threshold"]
        paw_sel = best_threshold(yv, pv, PRECISION_FLOOR)
        report["targets"][warn_name] = {
            "mixed_val_threshold_test": eval_at(yt, pt, mixed_thr),
            "paw_only_val_selection": paw_sel,
            "paw_only_threshold_test": eval_at(yt, pt, paw_sel["threshold"]),
        }

    # Blur logit + native center-50% Laplacian sharpness calibrator fitted strictly on Pawpularity val rows
    v_ids = val["sample_id"][v_paw]
    t_ids = test["sample_id"][t_paw]
    v_lap = np.array([lap_center50(PAW_IMG_DIR / f"{str(sid).removeprefix('paw_')}.jpg") for sid in v_ids], dtype=np.float64)
    t_lap = np.array([lap_center50(PAW_IMG_DIR / f"{str(sid).removeprefix('paw_')}.jpg") for sid in t_ids], dtype=np.float64)

    j_blur = TARGETS.index("Blur")
    yv = val["targets"][v_paw, j_blur].astype(int)
    yt = test["targets"][t_paw, j_blur].astype(int)
    lv = np.log(np.clip(val["probs"][v_paw, j_blur], 1e-6, 1 - 1e-6) / (1 - np.clip(val["probs"][v_paw, j_blur], 1e-6, 1 - 1e-6)))
    lt = np.log(np.clip(test["probs"][t_paw, j_blur], 1e-6, 1 - 1e-6) / (1 - np.clip(test["probs"][t_paw, j_blur], 1e-6, 1 - 1e-6)))

    clf = LogisticRegression(C=1.0, max_iter=500)
    clf.fit(np.column_stack([lv, v_lap]), yv)
    cal_val_p = clf.predict_proba(np.column_stack([lv, v_lap]))[:, 1]
    cal_test_p = clf.predict_proba(np.column_stack([lt, t_lap]))[:, 1]
    cal_sel = best_threshold(yv, cal_val_p, PRECISION_FLOOR)
    cal_sel_70 = best_threshold(yv, cal_val_p, 0.70)

    report["blur_calibrator_logit_plus_lap"] = {
        "intercept": float(clf.intercept_[0]),
        "coef_logit": float(clf.coef_[0, 0]),
        "coef_lap": float(clf.coef_[0, 1]),
        "val_ap": float(average_precision_score(yv, cal_val_p)),
        "test_ap_raw_logit": float(average_precision_score(yt, test["probs"][t_paw, j_blur])),
        "test_ap_calibrated": float(average_precision_score(yt, cal_test_p)),
        "at_precision_0_80": {
            "val_selection": cal_sel,
            "test_eval": eval_at(yt, cal_test_p, cal_sel["threshold"]),
        },
        "at_precision_0_70": {
            "val_selection": cal_sel_70,
            "test_eval": eval_at(yt, cal_test_p, cal_sel_70["threshold"]),
        },
    }

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
