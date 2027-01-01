"""Fit a research-only photo-tip model on all verified real training labels.

Epoch count is fixed to the median selected epoch from the completed nested grouped
real-only experiment. This creates a candidate for later fresh evaluation; it does
not report in-sample accuracy or change the app model.
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import train_synthetic_quality_nested_cv as nested

ROOT = Path(__file__).resolve().parents[1]
SOURCE_METRICS = ROOT / "data" / "review" / "synthetic_quality_v2_nested" / "metrics.json"
OUT = ROOT / "data" / "review" / "full_real_tip_candidate_v1"
SEED = 20261220


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite candidate run: {OUT}")
    if not SOURCE_METRICS.is_file():
        raise FileNotFoundError(SOURCE_METRICS)
    metrics = json.loads(SOURCE_METRICS.read_text(encoding="utf-8"))
    if metrics.get("outer_test_used_for_selection") is not False:
        raise ValueError("Nested experiment does not document outer-fold isolation")
    fold_epochs = [int(fold["fits"]["real_only"]["best_epoch"]) for fold in metrics["folds"]]
    epochs = int(statistics.median(fold_epochs))
    if epochs < 1:
        raise ValueError(f"Invalid selected epoch count: {epochs}")

    real, _synthetic = nested.load_inputs()
    if real.Id.duplicated().any() or real[nested.TARGETS].isna().any().any():
        raise ValueError("Real training labels contain duplicate IDs or missing targets")
    labels = real[nested.TARGETS].to_numpy(dtype=np.int64)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Real training targets must be binary")
    if len(real) != 9912 or real.near_duplicate_group.isna().any():
        raise ValueError("Unexpected real training row count or missing group lineage")

    seed_everything(SEED)
    real = real.copy()
    real["sample_weight"] = 1.0
    real["is_synthetic"] = False
    real = real.sample(frac=1, random_state=SEED).reset_index(drop=True)
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(nested.PhotoDataset(real), batch_size=nested.BATCH, shuffle=True,
                        num_workers=2, pin_memory=nested.DEVICE.type == "cuda", generator=generator)
    initial = nested.make_initial_state()
    model = nested.make_model(initial)
    positives = labels.sum(axis=0).astype(np.float64)
    pos_weight = torch.as_tensor((len(labels) - positives) / np.maximum(positives, 1),
                                 dtype=torch.float32, device=nested.DEVICE)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=nested.DEVICE.type == "cuda")
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y, weight in loader:
            x = x.to(nested.DEVICE, non_blocking=True)
            y = y.to(nested.DEVICE, non_blocking=True)
            weight = weight.to(nested.DEVICE, non_blocking=True).view(-1, 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=nested.DEVICE.type, enabled=nested.DEVICE.type == "cuda"):
                loss = (loss_fn(model(x), y) * weight).mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        row = {"epoch": epoch, "mean_weighted_bce": float(np.mean(losses))}
        history.append(row)
        print(json.dumps(row), flush=True)

    OUT.mkdir(parents=True)
    checkpoint = OUT / "photo_tip_candidate.pt"
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "targets": nested.TARGETS, "input_size": [224, 224], "input_range": [0, 1],
                "architecture": "torchvision.mobilenet_v3_large", "seed": SEED,
                "epochs": epochs}, checkpoint)
    report = {
        "candidate": "full_real_tip_candidate_v1",
        "status": "research_candidate_not_promoted",
        "trained_utc": datetime.now(timezone.utc).isoformat(),
        "training_rows": len(real),
        "training_groups": int(real.near_duplicate_group.nunique()),
        "targets": nested.TARGETS,
        "positive_counts": {name: int(positives[i]) for i, name in enumerate(nested.TARGETS)},
        "negative_counts": {name: int(len(real) - positives[i]) for i, name in enumerate(nested.TARGETS)},
        "data_sources": {
            "real": "data/training_v2/real/tables/pawpularity_train.csv and PetFinder Pawpularity train photos",
            "synthetic": "excluded from selected fit because nested grouped OOF experiments showed lower macro AP",
            "oxford_iiit_pet": "excluded: no human photo-tip targets; official test split remains reserved",
            "vizwiz": "excluded: zero domestic pet rows eligible in metadata audit",
        },
        "epoch_selection": {
            "method": "median best epoch from three real-only outer folds; all outer test folds remained evaluation-only",
            "fold_best_epochs": fold_epochs,
            "fixed_full_data_epochs": epochs,
        },
        "optimizer": "AdamW(lr=2e-4, weight_decay=1e-4)",
        "loss": "BCEWithLogitsLoss with positive class weights, mean over four targets and rows",
        "batch_size": nested.BATCH,
        "seed": SEED,
        "device": str(nested.DEVICE),
        "normalization": "RGB uint8 resized to 224x224 with BOX, converted to [0,1]; no ImageNet normalization",
        "epoch_history": history,
        "elapsed_seconds": time.perf_counter() - started,
        "checkpoint": checkpoint.name,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": sha256(checkpoint),
        "evaluation": "No in-sample metric reported. Fresh performance evaluation requires newly human-labeled independent photos.",
        "app_model_changed": False,
    }
    (OUT / "training_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"epoch_history"}}, indent=2))


if __name__ == "__main__":
    main()
