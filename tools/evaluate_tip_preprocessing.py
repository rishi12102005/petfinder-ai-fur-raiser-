"""Exploratory matched real-only preprocessing ablation for the four photo-tip labels.

Uses the exact group/inner splits and fit seeds from the synthetic-quality nested run, changing
only image preprocessing to the pretrained MobileNetV3 ImageNet transform. Outer predictions are
reported as exploratory because these photos have already been evaluated in the prior study.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

import train_synthetic_quality_nested_cv as base

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "review" / "synthetic_quality_v2_nested"
base.OUT = ROOT / "data" / "review" / "photo_tip_preprocess_v1"
base.RECIPES = ("real_only",)
TRANSFORM = base.MobileNet_V3_Large_Weights.DEFAULT.transforms()


class ImageNetPhotoDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        path = ROOT / str(row["image_path"])
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            x = TRANSFORM(image)
        y = torch.as_tensor([float(row[c]) for c in base.TARGETS], dtype=torch.float32)
        return x, y, float(row["sample_weight"])


def main() -> None:
    if base.OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {base.OUT}")
    base.PhotoDataset = ImageNetPhotoDataset
    base.OUT.mkdir(parents=True)
    (base.OUT / "checkpoints").mkdir()
    real, synthetic = base.load_inputs()
    groups = real.near_duplicate_group.astype(str).to_numpy()
    y = real[base.TARGETS].to_numpy(dtype=np.int64)
    oof = np.full((len(real), len(base.TARGETS)), np.nan, dtype=np.float32)
    fold_id = np.full(len(real), -1, dtype=np.int8)
    initial_state = base.make_initial_state()
    fold_results = []
    for fold, (train_ix, test_ix) in enumerate(GroupKFold(n_splits=base.FOLDS).split(real, groups=groups), 1):
        outer_train, outer_test = real.iloc[train_ix].copy(), real.iloc[test_ix].copy()
        inner_split = GroupShuffleSplit(n_splits=1, test_size=base.INNER_VALIDATION_FRACTION,
                                        random_state=20261220 + fold)
        inner_train_ix, inner_val_ix = next(inner_split.split(outer_train, groups=outer_train.near_duplicate_group))
        inner_train, inner_val = outer_train.iloc[inner_train_ix].copy(), outer_train.iloc[inner_val_ix].copy()
        fit_seed = 20261230 + fold
        result, truth, pred = base.train_one("real_only", fold, initial_state, inner_train,
                                             inner_val, outer_test, synthetic, fit_seed)
        if not np.array_equal(truth, y[test_ix]) or np.isfinite(oof[test_ix]).any():
            raise ValueError("Outer-fold prediction alignment failed")
        oof[test_ix], fold_id[test_ix] = pred, fold
        fold_results.append({"fold": fold, "fit_seed": fit_seed, **result})
        print(json.dumps({"fold_complete": fold, "outer_macro_ap": result["outer_macro_ap"]}), flush=True)
    if np.isnan(oof).any() or (fold_id < 1).any():
        raise ValueError("Incomplete outer-fold predictions")
    old = np.load(SOURCE / "oof_predictions.npz", allow_pickle=False)
    if not np.array_equal(old["ids"], np.asarray(real.Id, dtype="U")):
        raise ValueError("Prior baseline ID order does not match")
    baseline = old["real_only"]
    old_ap = {label: float(average_precision_score(y[:, i], baseline[:, i])) for i, label in enumerate(base.TARGETS)}
    new_ap = {label: float(average_precision_score(y[:, i], oof[:, i])) for i, label in enumerate(base.TARGETS)}
    report = {
        "status": "exploratory; prior OOF rows were already inspected",
        "change": "torchvision MobileNetV3-Large ImageNet transform: resize short side 232, center crop 224, RGB mean/std normalization",
        "control": "matched real-only auxiliary head with the previous raw [0,1] 224x224 BOX transform",
        "same_group_splits_and_fit_seeds": True,
        "outer_test_used_for_selection": False,
        "baseline_pooled_oof_ap": old_ap,
        "imagenet_transform_pooled_oof_ap": new_ap,
        "per_label_delta": {label: new_ap[label] - old_ap[label] for label in base.TARGETS},
        "baseline_macro_ap": float(np.mean(list(old_ap.values()))),
        "imagenet_transform_macro_ap": float(np.mean(list(new_ap.values()))),
        "macro_ap_delta": float(np.mean(list(new_ap.values())) - np.mean(list(old_ap.values()))),
        "folds": fold_results,
        "interpretation": "A gain is a lead for a future independent evaluation, not a promotion result; the same outer photos were used in the previous synthetic study.",
    }
    np.savez_compressed(base.OUT / "oof_predictions.npz", ids=np.asarray(real.Id, dtype="U"),
                        groups=np.asarray(groups, dtype="U"), fold=fold_id, truth=y, imagenet_transform=oof)
    (base.OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"baseline_macro_ap": report["baseline_macro_ap"],
                      "imagenet_transform_macro_ap": report["imagenet_transform_macro_ap"],
                      "macro_ap_delta": report["macro_ap_delta"],
                      "per_label_delta": report["per_label_delta"]}, indent=2))


if __name__ == "__main__":
    main()
