"""Paired real-only vs synthetic-augmented retake-tip experiments, isolated from app exports."""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TRAINING = DATA / "training_v2"
SYNTH = TRAINING / "synthetic_quality_v1"
OUT = DATA / "review" / "synthetic_quality_v1"
TARGETS = ["Blur", "Occlusion", "Info", "Collage"]
MAX_EPOCHS = 8
PATIENCE = 2
BATCH = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def source_partition(source_id: str, split_seed: int) -> str:
    value = int(hashlib.sha256(f"holdout:{split_seed}:{source_id}".encode()).hexdigest()[:8], 16) % 5
    return "validation" if value == 0 else "train"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class PhotoDataset(Dataset):
    def __init__(self, records, image_root: Path, label_columns: list[str], synthetic: bool = False):
        self.records = records.reset_index(drop=True)
        self.image_root = image_root
        self.label_columns = label_columns
        self.synthetic = synthetic

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records.iloc[index]
        path = (self.image_root / row["image_path"]) if self.synthetic else (ROOT / row["image_path"])
        with Image.open(path) as source:
            img = ImageOps.exif_transpose(source).convert("RGB")
            img = img.resize((224, 224), Image.Resampling.BOX)
            x = np.asarray(img, dtype=np.uint8).copy()
        x = torch.from_numpy(x).permute(2, 0, 1).float().div_(255.0)
        y = torch.as_tensor([float(row[c]) for c in self.label_columns], dtype=torch.float32)
        weight = float(row.get("sample_weight", 1.0))
        return x, y, weight


def load_data(split_seed: int):
    paw = pd.read_csv(DATA / "processed" / "cleaned_v1" / "pawpularity_train.csv")
    if paw.Id.duplicated().any():
        raise ValueError("Duplicate real Pawpularity IDs")
    image_root = DATA / "petfinder-pawpularity-score" / "train"
    paths = {p.stem: p for p in image_root.glob("*.jpg")}
    if set(paw.Id) != set(paths):
        raise ValueError("Real Pawpularity rows and images do not have a one-to-one ID match")
    groups_path = TRAINING / "real" / "near_duplicate_groups.csv"
    groups = pd.read_csv(groups_path, dtype={"Id": str, "near_duplicate_group": str})
    if groups.Id.duplicated().any() or set(groups.Id) != set(paw.Id.astype(str)):
        raise ValueError("Near-duplicate groups do not align one-to-one with real Pawpularity IDs")
    group_of = dict(zip(groups.Id, groups.near_duplicate_group))
    paw["source_group"] = paw.Id.astype(str).map(group_of)
    paw["partition"] = paw.source_group.map(lambda x: source_partition(str(x), split_seed))
    real_train = paw[paw.partition == "train"].copy()
    real_val = paw[paw.partition == "validation"].copy()
    if set(real_train.Id) & set(real_val.Id):
        raise ValueError("Real source group leakage across train/validation")

    manifest = pd.read_csv(SYNTH / "manifest.csv", keep_default_na=False, low_memory=False)
    if manifest.output_sha256.duplicated().any() or manifest.output_sha256.isna().any():
        raise ValueError("Synthetic manifest has missing/duplicate output hashes")
    synthetic = manifest.copy()
    synthetic["source_group"] = synthetic.source_id.astype(str).map(group_of)
    if synthetic.source_group.isna().any():
        raise ValueError("A synthetic source is absent from the real near-duplicate group manifest")
    synthetic["partition"] = synthetic.source_group.map(lambda x: source_partition(str(x), split_seed))
    for source_id, group in synthetic.groupby("source_id"):
        if group.partition.nunique() != 1 or set(group.condition) != {"clean", "blur", "occlusion", "info_overlay", "collage"}:
            raise ValueError(f"Synthetic source family is incomplete or split: {source_id}")
    if synthetic.groupby("source_group").partition.nunique().max() != 1 or paw.groupby("source_group").partition.nunique().max() != 1:
        raise ValueError("Near-duplicate source group crosses train/validation")
    return paw, real_train, real_val, synthetic


def make_model(initial_state):
    model = mobilenet_v3_large(weights=None if initial_state is not None else MobileNet_V3_Large_Weights.DEFAULT)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(TARGETS))
    if initial_state is not None:
        model.load_state_dict(initial_state)
    return model.to(DEVICE)


def train_fit(name, paw, real_train, real_val, synthetic, initial_state, split_seed):
    start = time.perf_counter()
    use_synthetic = name == "synthetic_augmented"
    train_real = real_train.copy()
    train_real["image_path"] = train_real.Id.map(lambda x: (DATA / "petfinder-pawpularity-score" / "train" / f"{x}.jpg").relative_to(ROOT).as_posix())
    train_real["sample_weight"] = 1.0
    val_real = real_val.copy()
    val_real["image_path"] = val_real.Id.map(lambda x: (DATA / "petfinder-pawpularity-score" / "train" / f"{x}.jpg").relative_to(ROOT).as_posix())
    val_real["sample_weight"] = 1.0

    synthetic_train = synthetic[synthetic.partition == "train"].copy() if use_synthetic else synthetic.iloc[0:0].copy()
    if len(synthetic_train):
        synthetic_train = synthetic_train.rename(columns={"blur_target": "Blur", "occlusion_target": "Occlusion",
            "info_target": "Info", "collage_target": "Collage"})
        synthetic_train["sample_weight"] = 0.2
        fit = pd.concat([train_real, synthetic_train], ignore_index=True, sort=False)
    else:
        fit = train_real
    if set(fit.source_group.dropna().astype(str)) & set(real_val.source_group.astype(str)):
        raise ValueError("A real or synthetic near-duplicate group leaked into validation")
    fit = fit.sample(frac=1, random_state=split_seed).reset_index(drop=True)
    train_ds = PhotoDataset(fit, SYNTH / "images", TARGETS, synthetic=True) if use_synthetic else PhotoDataset(fit, ROOT, TARGETS)
    # Mixed real/synthetic rows need a source-aware path loader.
    if use_synthetic:
        train_ds = MixedPhotoDataset(fit, SYNTH, TARGETS)
    val_ds = PhotoDataset(val_real, ROOT, TARGETS)
    generator = torch.Generator().manual_seed(split_seed)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=2,
                              pin_memory=DEVICE.type == "cuda", generator=generator)
    val_loader = DataLoader(val_ds, batch_size=BATCH * 2, shuffle=False, num_workers=2,
                            pin_memory=DEVICE.type == "cuda")
    synthetic_val = synthetic[synthetic.partition == "validation"].copy()
    synthetic_val = synthetic_val.rename(columns={"blur_target": "Blur", "occlusion_target": "Occlusion",
        "info_target": "Info", "collage_target": "Collage"})
    synthetic_val_ds = MixedPhotoDataset(synthetic_val, SYNTH, TARGETS)
    synthetic_val_loader = DataLoader(synthetic_val_ds, batch_size=BATCH * 2, shuffle=False, num_workers=2,
                                      pin_memory=DEVICE.type == "cuda")
    model = make_model(initial_state)
    pos = torch.as_tensor((len(train_real) - train_real[TARGETS].sum().to_numpy()) /
                          np.maximum(train_real[TARGETS].sum().to_numpy(), 1), dtype=torch.float32, device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos, reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    best_ap = -1.0
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        losses = []
        for x, y, weight in train_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            weight = weight.to(DEVICE, non_blocking=True).view(-1, 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                logits = model(x)
                loss = (loss_fn(logits, y) * weight).mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        prob = predict(model, val_loader)
        truth = val_real[TARGETS].to_numpy(dtype=np.int64)
        per_ap = [average_precision_score(truth[:, i], prob[:, i]) for i in range(len(TARGETS))]
        macro_ap = float(np.mean(per_ap))
        epoch_stats = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_macro_ap": macro_ap,
                       "validation_ap_by_target": dict(zip(TARGETS, map(float, per_ap)))}
        history.append(epoch_stats)
        print(json.dumps({"fit": name, **epoch_stats}), flush=True)
        if macro_ap > best_ap + 1e-5:
            best_ap, best_epoch, stale = macro_ap, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    prob = predict(model, val_loader)
    truth = val_real[TARGETS].to_numpy(dtype=np.int64)
    synthetic_prob = predict(model, synthetic_val_loader)
    synthetic_condition_ap = {label: float(average_precision_score(
        (synthetic_val.condition == condition).to_numpy(dtype=np.int64), synthetic_prob[:, i]))
        for i, (label, condition) in enumerate(zip(TARGETS, ("blur", "occlusion", "info_overlay", "collage")))}
    per_label = {}
    for i, label in enumerate(TARGETS):
        per_label[label] = {"average_precision": float(average_precision_score(truth[:, i], prob[:, i])),
                            "precision_at_0_5": float(precision_score(truth[:, i], prob[:, i] >= .5, zero_division=0)),
                            "recall_at_0_5": float(recall_score(truth[:, i], prob[:, i] >= .5, zero_division=0)),
                            "f1_at_0_5": float(f1_score(truth[:, i], prob[:, i] >= .5, zero_division=0))}
    checkpoint = OUT / f"{name}_split_{split_seed}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, checkpoint)
    result = {"fit": name, "split_seed": split_seed, "train_real_rows": len(train_real),
              "train_synthetic_rows": len(synthetic_train), "heldout_real_rows": len(real_val),
              "train_source_groups": int(train_real.source_group.nunique()),
              "heldout_source_groups": int(real_val.source_group.nunique()),
              "best_epoch": best_epoch, "best_macro_ap": best_ap, "per_label": per_label,
              "synthetic_heldout_condition_ap": synthetic_condition_ap,
              "epochs": history, "checkpoint": str(checkpoint.relative_to(ROOT)),
              "elapsed_seconds": time.perf_counter() - start, "device": str(DEVICE)}
    return result, truth, prob


class MixedPhotoDataset(Dataset):
    def __init__(self, frame, synthetic_images: Path, targets):
        self.frame = frame.reset_index(drop=True)
        self.synthetic_images = synthetic_images
        self.targets = targets

    def __len__(self): return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        if pd.notna(row.get("source_id")):
            path = self.synthetic_images / str(row["image_path"])
        else:
            path = ROOT / str(row["image_path"])
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB").resize((224, 224), Image.Resampling.BOX)
            x = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1).float().div_(255)
        y = torch.as_tensor([float(row[c]) for c in self.targets], dtype=torch.float32)
        return x, y, float(row.get("sample_weight", 1.0))


@torch.no_grad()
def predict(model, loader):
    model.eval()
    values = []
    for x, _, _ in loader:
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            values.append(torch.sigmoid(model(x.to(DEVICE, non_blocking=True))).float().cpu().numpy())
    return np.concatenate(values)


def paired_bootstrap(truth, a, b, groups, seed, draws=1000):
    rng = np.random.default_rng(seed)
    values = []
    unique, group_index = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    members = [np.flatnonzero(group_index == i) for i in range(len(unique))]
    for _ in range(draws):
        chosen = rng.integers(0, len(unique), len(unique))
        idx = np.concatenate([members[i] for i in chosen])
        if all(np.unique(truth[idx, j]).size == 2 for j in range(truth.shape[1])):
            ap_a = np.mean([average_precision_score(truth[idx, j], a[idx, j]) for j in range(truth.shape[1])])
            ap_b = np.mean([average_precision_score(truth[idx, j], b[idx, j]) for j in range(truth.shape[1])])
            values.append(ap_b - ap_a)
    return [float(np.quantile(values, .025)), float(np.quantile(values, .975))]


def run_pair(paw, real_train, real_val, synthetic, seed, init_state):
    baseline, truth, p0 = train_fit("real_only", paw, real_train, real_val, synthetic, init_state, seed)
    augmented, truth2, p1 = train_fit("synthetic_augmented", paw, real_train, real_val, synthetic, init_state, seed)
    if not np.array_equal(truth, truth2):
        raise ValueError("Paired model fits did not score the same real validation rows")
    ap0 = np.array([baseline["per_label"][k]["average_precision"] for k in TARGETS])
    ap1 = np.array([augmented["per_label"][k]["average_precision"] for k in TARGETS])
    delta = ap1 - ap0
    ci = paired_bootstrap(truth, p0, p1, real_val.source_group.to_numpy(), seed)
    result = {"split_seed": seed, "baseline": baseline, "synthetic_augmented": augmented,
              "delta_ap_by_target": dict(zip(TARGETS, map(float, delta))),
              "macro_ap_delta": float(delta.mean()), "paired_source_group_bootstrap_95pct": ci,
              "improved_targets": int(np.sum(delta > 0)),
              "round_2_gate_pass": bool(delta.mean() >= .02 and np.sum(delta > 0) >= 3 and ci[0] > 0
                                          and np.all(delta >= -.02))}
    return result


def main():
    if not (SYNTH / "integrity_report.json").is_file():
        raise FileNotFoundError("Build data/training_v2/synthetic_quality_v1 first")
    seed_everything(20261220)
    paw, real_train, real_val, synthetic = load_data(20261220)
    if len(real_val) < 1500:
        raise ValueError("Held-out real evaluation split is too small")
    weights = MobileNet_V3_Large_Weights.DEFAULT
    initial_model = mobilenet_v3_large(weights=weights)
    initial_model.classifier[-1] = nn.Linear(initial_model.classifier[-1].in_features, len(TARGETS))
    initial_state = {k: v.detach().cpu().clone() for k, v in initial_model.state_dict().items()}
    del initial_model
    first = run_pair(paw, real_train, real_val, synthetic, 20261220, initial_state)
    rounds = [first]
    if first["round_2_gate_pass"]:
        # A second fixed grouped split is a confirmation, never used to retune transformations.
        _, real_train2, real_val2, synthetic2 = load_data(20261221)
        seed_everything(20261221)
        confirm = run_pair(paw, real_train2, real_val2, synthetic2, 20261221, initial_state)
        confirm["confirmation_gate_pass"] = bool(confirm["macro_ap_delta"] >= .01
            and confirm["paired_source_group_bootstrap_95pct"][0] > 0 and confirm["improved_targets"] >= 3)
        rounds.append(confirm)
    report = {"task": "four real retake-tip labels: Blur, Occlusion, Info, Collage",
              "synthetic_targets_are_not_adoption_or_pawpularity_scores": True,
              "device": str(DEVICE), "batch_size": BATCH, "max_epochs": MAX_EPOCHS,
              "patience": PATIENCE, "rounds": rounds,
              "decision": ("confirmation passed; research candidate only, browser export gate still required"
                           if len(rounds) == 2 and rounds[-1].get("confirmation_gate_pass") else
                           "no-go; keep current app model unchanged"),
              "notes": ["Metrics are on real held-out image groups with source variants kept together.",
                        "Paired bootstrap resamples held-out near-duplicate source groups; it is a screening interval, not a fresh external test.",
                        "This auxiliary classifier does not train adoption risk or Pawpularity score targets."]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
