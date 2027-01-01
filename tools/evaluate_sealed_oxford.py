"""Single-use sealed evaluation script for the 600-group Oxford-IIIT Pet human-labeled set.

Compares the completed photo_tip_repair_v1 fold ensembles (control_raw vs external_blur_pretrain)
in float32 with zero training or threshold tuning on the sealed set.

Usage:
  python tools/evaluate_sealed_oxford.py --verify-only
  python tools/evaluate_sealed_oxford.py --labels data/external/oxford_iiit_pet_v1/sealed_600_adjudicated.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score, confusion_matrix
from torch import nn
from torchvision.models import mobilenet_v3_large

ROOT = Path(__file__).resolve().parents[1]
OXFORD_DIR = ROOT / "data" / "external" / "oxford_iiit_pet_v1"
REPAIR_DIR = ROOT / "data" / "review" / "photo_tip_repair_v1"
CKPT_DIR = REPAIR_DIR / "checkpoints"
METRICS_JSON = REPAIR_DIR / "metrics.json"
OUT_JSON = REPAIR_DIR / "sealed_oxford_evaluation.json"

TARGETS = ("Blur", "Occlusion", "Info", "Collage")
CSV_COLS = ("blur", "occlusion", "info", "collage")
MIN_CLASS_SUPPORT = 30
PRECISION_FLOOR = 0.80
BOOTSTRAP_REPS = 1000
SEED = 20261220
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_split_and_checkpoints() -> dict:
    pilot = pd.read_csv(OXFORD_DIR / "pilot_200_groups_template.csv", dtype={"image_id": str})
    sealed = pd.read_csv(OXFORD_DIR / "sealed_600_groups_template.csv", dtype={"image_id": str})
    pilot_groups = set(pilot["external_near_duplicate_group"].astype(str))
    sealed_groups = set(sealed["external_near_duplicate_group"].astype(str))
    overlap = sorted(pilot_groups & sealed_groups)
    if overlap:
        raise ValueError(f"Pilot/sealed group overlap detected: {overlap[:5]}")

    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    ckpts = {
        "control_raw": [CKPT_DIR / f"control_raw_fold{i}.pt" for i in (1, 2, 3)],
        "external_blur_pretrain": [CKPT_DIR / f"external_blur_pretrain_fold{i}.pt" for i in (1, 2, 3)],
    }
    hashes = {}
    for recipe, paths in ckpts.items():
        hashes[recipe] = {}
        for p in paths:
            if not p.is_file():
                raise FileNotFoundError(f"Missing checkpoint: {p}")
            hashes[recipe][p.name] = sha256(p)

    return {
        "pilot_rows": len(pilot),
        "pilot_unique_groups": len(pilot_groups),
        "sealed_rows": len(sealed),
        "sealed_unique_groups": len(sealed_groups),
        "pilot_sealed_overlap": len(overlap),
        "checkpoint_sha256": hashes,
        "metrics_thresholds": {
            r: {t: float(metrics["results"][r]["per_label"][t]["threshold"]) for t in TARGETS}
            for r in ("control_raw", "external_blur_pretrain")
        },
    }


def load_model(ckpt_path: Path, device: torch.device) -> nn.Module:
    model = mobilenet_v3_large(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(TARGETS))
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def preprocess(path: Path, normalize: bool) -> np.ndarray:
    with Image.open(path) as src:
        img = ImageOps.exif_transpose(src).convert("RGB").resize((224, 224), Image.Resampling.BOX)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    chw = arr.transpose(2, 0, 1)
    if normalize:
        chw = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return chw


@torch.no_grad()
def predict_ensemble(df: pd.DataFrame, ckpts: list[Path], normalize: bool, device: torch.device) -> np.ndarray:
    batch = np.stack([preprocess(OXFORD_DIR / r.image_relpath, normalize) for r in df.itertuples()])
    x = torch.from_numpy(batch).to(device=device, dtype=torch.float32)
    probs_sum = np.zeros((len(df), len(TARGETS)), dtype=np.float32)
    for ckpt in ckpts:
        model = load_model(ckpt, device)
        out = []
        for s in range(0, len(x), 32):
            logits = model(x[s : s + 32]).float()
            out.append(torch.sigmoid(logits).cpu().numpy().astype(np.float32))
        probs_sum += np.concatenate(out, axis=0)
    probs = (probs_sum / len(ckpts)).astype(np.float32)
    if not np.isfinite(probs).all():
        raise ValueError("Non-finite probabilities produced during sealed evaluation")
    return probs


def group_bootstrap_diff_ci(y: np.ndarray, p_new: np.ndarray, p_base: np.ndarray, groups: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    uniq = np.unique(groups)
    idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
    diffs = []
    for _ in range(BOOTSTRAP_REPS):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in draw])
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(float(average_precision_score(y[idx], p_new[idx]) - average_precision_score(y[idx], p_base[idx])))
    if len(diffs) < 100:
        return [float("nan"), float("nan")]
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def evaluate_labels(labels_path: Path, verify_info: dict) -> dict:
    df = pd.read_csv(labels_path, dtype={"image_id": str})
    sealed_ref = pd.read_csv(OXFORD_DIR / "sealed_600_groups_template.csv", dtype={"image_id": str})
    if set(df["image_id"]) != set(sealed_ref["image_id"]):
        raise ValueError("Labels CSV image_id set does not match sealed_600_groups_template.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preds = {
        "control_raw": predict_ensemble(
            df, [CKPT_DIR / f"control_raw_fold{i}.pt" for i in (1, 2, 3)], normalize=False, device=device
        ),
        "external_blur_pretrain": predict_ensemble(
            df, [CKPT_DIR / f"external_blur_pretrain_fold{i}.pt" for i in (1, 2, 3)], normalize=True, device=device
        ),
    }

    groups = df["external_near_duplicate_group"].astype(str).to_numpy()
    report = {
        "classification": "sealed_oxford_600_single_evaluation",
        "labels_file": str(labels_path),
        "device": str(device),
        "n_rows": len(df),
        "n_groups": int(len(np.unique(groups))),
        "per_label": {},
    }

    for j, (label, col) in enumerate(zip(TARGETS, CSV_COLS)):
        raw_col = df[col].astype(str).str.strip()
        valid = raw_col.isin({"0", "1"})
        y = raw_col[valid].astype(int).to_numpy()
        g = groups[valid.to_numpy()]
        pos_groups = int(len(np.unique(g[y == 1])))
        neg_groups = int(len(np.unique(g[y == 0])))
        if pos_groups < MIN_CLASS_SUPPORT or neg_groups < MIN_CLASS_SUPPORT:
            report["per_label"][label] = {
                "status": "inconclusive",
                "reason": f"insufficient group support (pos={pos_groups}, neg={neg_groups}, required>={MIN_CLASS_SUPPORT})",
            }
            continue

        entry = {"status": "evaluated", "pos_groups": pos_groups, "neg_groups": neg_groups}
        for recipe in ("control_raw", "external_blur_pretrain"):
            p = preds[recipe][valid.to_numpy(), j]
            thr = verify_info["metrics_thresholds"][recipe][label]
            yhat = (p >= thr).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
            prec = float(tp / (tp + fp)) if (tp + fp) else 0.0
            rec = float(tp / (tp + fn)) if (tp + fn) else 0.0
            fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0
            entry[recipe] = {
                "ap": float(average_precision_score(y, p)),
                "threshold": thr,
                "precision": prec,
                "recall": rec,
                "fpr": fpr,
                "disable_auto_warning": prec < PRECISION_FLOOR,
                "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            }

        entry["paired_ap_diff_ci_95"] = group_bootstrap_diff_ci(
            y,
            preds["external_blur_pretrain"][valid.to_numpy(), j],
            preds["control_raw"][valid.to_numpy(), j],
            g,
        )
        report["per_label"][label] = entry

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true", help="Verify splits and checkpoint hashes only.")
    parser.add_argument("--labels", type=Path, help="Path to adjudicated sealed_600 CSV with 0/1 labels.")
    args = parser.parse_args()

    info = verify_split_and_checkpoints()
    if args.verify_only or not args.labels:
        print(json.dumps({"status": "ready_awaiting_human_labels", **info}, indent=2))
        return

    report = evaluate_labels(args.labels, info)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
