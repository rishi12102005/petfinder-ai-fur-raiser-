"""Select a generic-domain threshold on validation and score untouched tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v3_small

import train_external_blur_transfer as exp

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data" / "review" / "external_blur_transfer_v1"
MANIFEST = ROOT / "data" / "external" / "kwentar_blur_v1" / "processed_v1" / "manifest.csv"
OUT = RUN / "threshold_analysis.json"


def select_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    # Deterministic tie break: choose the highest threshold among equal F1 values.
    best = np.flatnonzero(np.isclose(f1, np.max(f1)))
    return float(np.max(thresholds[best]))


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    frame = pd.read_csv(MANIFEST, dtype={"scene_id": str})
    test = frame[frame.split == "test"].copy()
    pool = frame[frame.split == "train"].copy()
    splitter = exp.GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=exp.SEED)
    _, val_ix = next(splitter.split(pool, groups=pool.scene_id))
    val = pool.iloc[val_ix].copy()
    val_loader = DataLoader(exp.BlurDataset(val), batch_size=exp.BATCH * 2, shuffle=False, num_workers=2)
    test_loader = DataLoader(exp.BlurDataset(test), batch_size=exp.BATCH * 2, shuffle=False, num_workers=2)
    state = torch.load(RUN / "generic_blur_mobilenet_v3_small.pt", map_location="cpu", weights_only=True)
    model = mobilenet_v3_small(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    model.load_state_dict(state["state_dict"], strict=True)
    model.to(exp.DEVICE)
    vy, vp = exp.predict(model, val_loader)
    threshold = select_f1_threshold(vy, vp)
    ty, tp = exp.predict(model, test_loader)
    test_default = exp.metrics(ty, tp, threshold=0.5)
    test_calibrated = exp.metrics(ty, tp, threshold=threshold)

    import train_synthetic_quality_nested_cv as pet_training
    pet, _ = pet_training.load_inputs()
    pet_rows = pd.DataFrame({
        "image_path": pet.Id.map(lambda value: (ROOT / "data" / "petfinder-pawpularity-score" /
                                                 "train" / f"{value}.jpg").relative_to(ROOT).as_posix()),
        "blur_target": pet.Blur.astype(int),
    })
    pet_loader = DataLoader(exp.BlurDataset(pet_rows), batch_size=exp.BATCH * 2,
                             shuffle=False, num_workers=2)
    py, pp = exp.predict(model, pet_loader)
    pet_default = exp.metrics(py, pp, threshold=0.5)
    pet_calibrated = exp.metrics(py, pp, threshold=threshold)
    report = {
        "threshold_source": "generic-domain validation only; no test or Pawpularity labels used for selection",
        "validation_rows": len(val),
        "selected_threshold_max_validation_f1": threshold,
        "generic_heldout_test": {"default_0_5": test_default, "validation_calibrated": test_calibrated},
        "pet_zero_shot_transfer": {"default_0_5": pet_default, "generic_validation_calibrated": pet_calibrated,
                                   "note": "diagnostic over existing Pawpularity rows; not a fresh independent benchmark"},
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
