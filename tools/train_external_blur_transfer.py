"""Train/evaluate a generic blur model and test zero-shot transfer to pet Blur labels.

The Kaggle source's paired scenes are split by scene ID. The Pawpularity labels are
never used for training or threshold tuning in this script; that transfer result is
reported separately from the held-out generic-source test.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "external" / "kwentar_blur_v1" / "processed_v1" / "manifest.csv"
OUT = ROOT / "data" / "review" / "external_blur_transfer_v1"
SEED = 20261220
BATCH = 32
MAX_EPOCHS = 8
PATIENCE = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class BlurDataset(Dataset):
    def __init__(self, rows: pd.DataFrame):
        self.rows = rows.reset_index(drop=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        path = ROOT / str(row.image_path)
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB").resize((224, 224), Image.Resampling.BOX)
            x = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1).float().div_(255)
        return x, torch.tensor(float(row.blur_target), dtype=torch.float32)


def predict(model, loader):
    model.eval()
    probs, labels = [], []
    with torch.inference_mode():
        for x, y in loader:
            with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                logits = model(x.to(DEVICE, non_blocking=True)).squeeze(1)
            probs.extend(torch.sigmoid(logits).float().cpu().numpy().tolist())
            labels.extend(y.numpy().astype(np.int64).tolist())
    return np.asarray(labels, dtype=np.int64), np.asarray(probs, dtype=np.float64)


def metrics(y, p, threshold=0.5):
    pred = (p >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    return {
        "n": int(len(y)), "positive": int(np.sum(y)), "negative": int(len(y) - np.sum(y)),
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "threshold": threshold,
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite run {OUT}")
    frame = pd.read_csv(MANIFEST, dtype={"scene_id": str})
    needed = {"scene_id", "condition", "blur_target", "image_path", "split", "sha256"}
    if not needed.issubset(frame.columns):
        raise ValueError(f"Manifest columns missing: {sorted(needed - set(frame.columns))}")
    if frame.image_path.duplicated().any() or frame.sha256.duplicated().any():
        raise ValueError("Duplicate images/hashes in cleaned source manifest")
    if not frame.image_path.map(lambda p: (ROOT / p).is_file()).all():
        raise FileNotFoundError("A manifest image is missing")
    test = frame[frame.split == "test"].copy()
    pool = frame[frame.split == "train"].copy()
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    fit_idx, val_idx = next(split.split(pool, groups=pool.scene_id))
    train = pool.iloc[fit_idx].copy()
    val = pool.iloc[val_idx].copy()
    group_sets = [set(train.scene_id), set(val.scene_id), set(test.scene_id)]
    if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Scene triplets cross train/validation/test")

    seed_all(SEED)
    train_loader = DataLoader(BlurDataset(train), batch_size=BATCH, shuffle=True, num_workers=2,
                              pin_memory=DEVICE.type == "cuda", generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(BlurDataset(val), batch_size=BATCH * 2, shuffle=False, num_workers=2,
                            pin_memory=DEVICE.type == "cuda")
    test_loader = DataLoader(BlurDataset(test), batch_size=BATCH * 2, shuffle=False, num_workers=2,
                             pin_memory=DEVICE.type == "cuda")
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, 1)
    model.to(DEVICE)
    train_y = train.blur_target.to_numpy(dtype=np.int64)
    positives = int(train_y.sum())
    negatives = int(len(train_y) - positives)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives / max(positives, 1), device=DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    best_ap, stale, best_state, best_epoch = -1.0, 0, None, 0
    history = []
    start_time = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        losses = []
        for x, y in train_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = loss_fn(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        vy, vp = predict(model, val_loader)
        ap = float(average_precision_score(vy, vp))
        row = {"epoch": epoch, "train_bce": float(np.mean(losses)), "validation_ap": ap,
               "validation_roc_auc": float(roc_auc_score(vy, vp))}
        history.append(row)
        print(json.dumps(row), flush=True)
        if ap > best_ap + 1e-6:
            best_ap, best_epoch, stale = ap, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    if best_state is None:
        raise RuntimeError("No best checkpoint")
    model.load_state_dict(best_state)
    test_y, test_p = predict(model, test_loader)
    generic_test = metrics(test_y, test_p)
    generic_test["by_condition_score_summary"] = {}
    test_with_p = test.assign(probability=test_p)
    for condition, part in test_with_p.groupby("condition"):
        generic_test["by_condition_score_summary"][condition] = {
            "n": len(part), "mean_blur_probability": float(part.probability.mean()),
            "median_blur_probability": float(part.probability.median()),
            "predicted_blur_rate_at_0_5": float((part.probability >= 0.5).mean()),
        }

    # Zero-shot transfer: this model never sees any Pawpularity image or label during fitting.
    # The pet labels are only used once here for a descriptive cross-domain score, with no threshold tuning.
    try:
        import train_synthetic_quality_nested_cv as pet_training
        pet, _ = pet_training.load_inputs()
        pet_loader = DataLoader(BlurDataset(pd.DataFrame({
            "image_path": pet.Id.map(lambda value: (ROOT / "data" / "petfinder-pawpularity-score" /
                                                     "train" / f"{value}.jpg").relative_to(ROOT).as_posix()),
            "blur_target": pet.Blur.astype(int),
        })), batch_size=BATCH * 2, shuffle=False, num_workers=2, pin_memory=DEVICE.type == "cuda")
        pet_y, pet_p = predict(model, pet_loader)
        pet_transfer = metrics(pet_y, pet_p)
        pet_transfer["interpretation"] = "zero-shot cross-domain diagnostic; not a fresh independent holdout, no Paw labels used for fitting or threshold tuning"
    except Exception as exc:
        pet_transfer = {"error": f"{type(exc).__name__}: {exc}"}

    OUT.mkdir(parents=True)
    checkpoint = OUT / "generic_blur_mobilenet_v3_small.pt"
    torch.save({"state_dict": best_state, "architecture": "torchvision.mobilenet_v3_small",
                "class": ["sharp", "blurred"], "input_size": [224, 224], "input_range": [0, 1],
                "best_epoch": best_epoch, "seed": SEED}, checkpoint)
    report = {
        "run": "external_blur_transfer_v1",
        "status": "research_only_not_promoted",
        "trained_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Kaggle kwentar/blur-dataset CC0-1.0",
        "source_manifest": "data/external/kwentar_blur_v1/processed_v1/manifest.csv",
        "split": "scene_id grouped; 20% source scenes held out for test; validation split grouped within training pool",
        "rows": {"train": len(train), "validation": len(val), "test": len(test)},
        "scene_groups": {"train": len(group_sets[0]), "validation": len(group_sets[1]), "test": len(group_sets[2])},
        "training_labels": {"sharp": int((train.blur_target == 0).sum()), "blurred": int((train.blur_target == 1).sum())},
        "preprocessing": "EXIF transpose, RGB, 224x224 BOX resize, float [0,1]",
        "training": {"architecture": "MobileNetV3-Small ImageNet pretrained", "optimizer": "AdamW lr=2e-4 weight_decay=1e-4",
                     "loss": "weighted BCEWithLogitsLoss", "batch_size": BATCH, "selected_epoch": best_epoch,
                     "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "seed": SEED, "device": str(DEVICE),
                     "elapsed_seconds": time.perf_counter() - start_time, "history": history},
        "heldout_generic_source_test": generic_test,
        "zero_shot_pet_blur_transfer": pet_transfer,
        "limitations": ["Kaggle labels are generic sharp/defocus/motion-blur conditions, not Pawpularity pet-face blur semantics.",
                        "This is only a generic Blur auxiliary model; it does not predict Occlusion, Info, or Collage.",
                        "The zero-shot Pawpularity transfer diagnostic is not a fresh external pet-photo test and was not used for model selection."],
        "checkpoint": checkpoint.name,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": sha256(checkpoint),
        "app_model_changed": False,
    }
    (OUT / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"training"}}, indent=2))


if __name__ == "__main__":
    main()
