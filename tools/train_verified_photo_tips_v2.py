"""Train and evaluate MobileNetV3-Large on verified_photo_tips_v2 with strict group isolation."""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "data" / "processed" / "verified_photo_tips_v2"
OUT_DIR = ROOT / "data" / "review" / "verified_photo_tips_v2"

TARGETS = ["Blur", "Occlusion", "Info", "Collage", "Near", "Face", "Eyes", "Truncated"]
CORE_4_TARGETS = ["Blur", "Occlusion", "Info", "Collage"]
# Warning definitions: (output_name, source_target, bad_value)
WARNING_SPECS = [
    ("Blur", "Blur", 1),
    ("Occlusion", "Occlusion", 1),
    ("Info", "Info", 1),
    ("Collage", "Collage", 1),
    ("not_Near", "Near", 0),
    ("not_Face", "Face", 0),
    ("not_Eyes", "Eyes", 0),
    ("Truncated", "Truncated", 1),
]

SEED = 20261220
BATCH_SIZE = 32
MAX_EPOCHS = 12
PATIENCE = 3
LR = 3e-4
WEIGHT_DECAY = 1e-4
PRECISION_FLOOR = 0.80
BOOTSTRAP_REPS = 1000

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class VerifiedTipsDataset(Dataset):
    """Dataset yielding ImageNet-normalized 224x224 RGB tensors, float32 targets, and valid masks."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self.paths = [ROOT / str(p) for p in frame["image_path"]]
        raw = frame[TARGETS].to_numpy(dtype=np.float32)
        self.mask = (~np.isnan(raw)).astype(np.float32)
        self.targets = np.nan_to_num(raw, nan=0.0).astype(np.float32)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as src:
            img = ImageOps.exif_transpose(src).convert("RGB").resize((224, 224), Image.Resampling.BOX)
            arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        return (
            torch.from_numpy(arr.copy()),
            torch.from_numpy(self.targets[idx].copy()),
            torch.from_numpy(self.mask[idx].copy()),
        )


def make_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_large(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def predict_probs_float32(model: nn.Module, loader: DataLoader) -> np.ndarray:
    """Evaluate model probabilities strictly in float32 without autocast."""
    model.eval()
    chunks = []
    with torch.inference_mode():
        for x, _, _ in loader:
            logits = model(x.to(DEVICE, dtype=torch.float32, non_blocking=True)).float()
            probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)
            if not np.isfinite(probs).all():
                raise ValueError("Non-finite predictions detected during float32 evaluation")
            chunks.append(probs)
    return np.vstack(chunks)


def to_warning_arrays(
    y_raw: np.ndarray, mask: np.ndarray, probs: np.ndarray, target_idx: int, bad_value: int
) -> tuple[np.ndarray, np.ndarray]:
    valid = mask[:, target_idx] > 0.5
    y = y_raw[valid, target_idx].astype(np.int64)
    p = probs[valid, target_idx].astype(np.float32)
    if bad_value == 0:
        y = 1 - y
        p = 1.0 - p
    return y, p


def select_thresholds_inner_val(
    y_raw: np.ndarray, mask: np.ndarray, probs: np.ndarray
) -> dict[str, dict]:
    """Select threshold maximizing recall subject to precision >= 0.80 on inner validation."""
    out = {}
    for warn_name, tgt_name, bad_val in WARNING_SPECS:
        j = TARGETS.index(tgt_name)
        y_bad, p_bad = to_warning_arrays(y_raw, mask, probs, j, bad_val)
        ap = float(average_precision_score(y_bad, p_bad))
        prec, rec, th = precision_recall_curve(y_bad, p_bad)
        valid = np.where(prec[:-1] >= PRECISION_FLOOR)[0]
        if len(valid) == 0:
            out[warn_name] = {
                "target": tgt_name,
                "bad_value": bad_val,
                "val_n": int(len(y_bad)),
                "val_pos": int(y_bad.sum()),
                "val_ap": ap,
                "enabled": False,
                "threshold": None,
                "val_precision": None,
                "val_recall": None,
            }
        else:
            best_idx = valid[int(np.argmax(rec[valid]))]
            out[warn_name] = {
                "target": tgt_name,
                "bad_value": bad_val,
                "val_n": int(len(y_bad)),
                "val_pos": int(y_bad.sum()),
                "val_ap": ap,
                "enabled": True,
                "threshold": float(th[best_idx]),
                "val_precision": float(prec[best_idx]),
                "val_recall": float(rec[best_idx]),
            }
    return out


def compute_eval_metrics(
    y_raw: np.ndarray, mask: np.ndarray, probs: np.ndarray, thresholds: dict[str, dict]
) -> dict:
    per_label = {}
    for warn_name, tgt_name, bad_val in WARNING_SPECS:
        j = TARGETS.index(tgt_name)
        y_bad, p_bad = to_warning_arrays(y_raw, mask, probs, j, bad_val)
        ap = float(average_precision_score(y_bad, p_bad))
        th_info = thresholds[warn_name]
        if th_info["enabled"]:
            th = float(th_info["threshold"])
            pred = (p_bad >= th).astype(np.int64)
            tn, fp, fn, tp = confusion_matrix(y_bad, pred, labels=[0, 1]).ravel().tolist()
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            fpr = fp / max(fp + tn, 1)
        else:
            th, tn, fp, fn, tp, prec, rec, fpr = None, None, None, None, None, None, None, None

        per_label[warn_name] = {
            "target": tgt_name,
            "bad_value": bad_val,
            "n": int(len(y_bad)),
            "positives": int(y_bad.sum()),
            "negatives": int(len(y_bad) - y_bad.sum()),
            "ap": ap,
            "enabled": th is not None,
            "threshold": th,
            "precision": prec,
            "recall": rec,
            "fpr": fpr,
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        }

    macro_ap_all8 = float(np.mean([per_label[w]["ap"] for w, _, _ in WARNING_SPECS]))
    macro_ap_core4 = float(np.mean([per_label[c]["ap"] for c in CORE_4_TARGETS]))
    return {
        "macro_ap": macro_ap_all8,
        "core_4_macro_ap": macro_ap_core4,
        "per_label": per_label,
    }


def group_bootstrap_ci(
    y_raw: np.ndarray, mask: np.ndarray, probs: np.ndarray, groups: np.ndarray
) -> dict[str, list[float]]:
    """1,000-resample group-bootstrap 95% CIs for per-label AP and macro AP."""
    uniq = np.unique(groups)
    grp_to_idx = [np.where(groups == g)[0] for g in uniq]
    rng = np.random.default_rng(SEED + 999)
    n_g = len(uniq)
    vals: dict[str, list[float]] = {w: [] for w, _, _ in WARNING_SPECS}
    vals["macro_ap"] = []
    vals["core_4_macro_ap"] = []

    for _ in range(BOOTSTRAP_REPS):
        chosen = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([grp_to_idx[c] for c in chosen])
        yb, mb, pb = y_raw[idx], mask[idx], probs[idx]
        aps = {}
        ok = True
        for warn_name, tgt_name, bad_val in WARNING_SPECS:
            j = TARGETS.index(tgt_name)
            y_sub, p_sub = to_warning_arrays(yb, mb, pb, j, bad_val)
            pos = int(y_sub.sum())
            if pos == 0 or pos == len(y_sub):
                ok = False
                break
            aps[warn_name] = float(average_precision_score(y_sub, p_sub))
        if not ok:
            continue
        for warn_name, _, _ in WARNING_SPECS:
            vals[warn_name].append(aps[warn_name])
        vals["macro_ap"].append(float(np.mean([aps[w] for w, _, _ in WARNING_SPECS])))
        vals["core_4_macro_ap"].append(float(np.mean([aps[c] for c in CORE_4_TARGETS])))

    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()}


def load_and_verify_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(MANIFEST_DIR / "train_manifest.csv", dtype={"sample_id": str, "group_id": str, "sha256": str})
    val_df = pd.read_csv(MANIFEST_DIR / "val_manifest.csv", dtype={"sample_id": str, "group_id": str, "sha256": str})
    test_df = pd.read_csv(MANIFEST_DIR / "test_manifest.csv", dtype={"sample_id": str, "group_id": str, "sha256": str})

    splits = [("train", train_df), ("val", val_df), ("test", test_df)]
    for name, df in splits:
        if df["image_path"].isna().any() or df["group_id"].isna().any() or df["sha256"].isna().any():
            raise ValueError(f"{name} manifest has missing required fields")
        if not df["image_path"].map(lambda p: (ROOT / str(p)).is_file()).all():
            raise FileNotFoundError(f"{name} manifest references missing image file")

    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            n1, d1 = splits[i]
            n2, d2 = splits[j]
            grp_overlap = set(d1["group_id"]) & set(d2["group_id"])
            sha_overlap = set(d1["sha256"]) & set(d2["sha256"])
            if grp_overlap:
                raise AssertionError(f"Group leakage between {n1} and {n2}: {len(grp_overlap)} groups")
            if sha_overlap:
                raise AssertionError(f"SHA-256 leakage between {n1} and {n2}: {len(sha_overlap)} hashes")

    return train_df, val_df, test_df


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {OUT_DIR}")

    train_df, val_df, test_df = load_and_verify_splits()
    OUT_DIR.mkdir(parents=True)
    ckpt_dir = OUT_DIR / "checkpoints"
    ckpt_dir.mkdir()

    seed_all(SEED)
    train_ds = VerifiedTipsDataset(train_df)
    val_ds = VerifiedTipsDataset(val_df)
    test_ds = VerifiedTipsDataset(test_df)

    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=g,
        num_workers=2, pin_memory=(DEVICE.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE * 2, shuffle=False,
        num_workers=2, pin_memory=(DEVICE.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE * 2, shuffle=False,
        num_workers=2, pin_memory=(DEVICE.type == "cuda"),
    )

    model = make_model(len(TARGETS), pretrained=True).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_score = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        batch_losses = []
        for x, y, m in train_loader:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            m = m.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda")):
                logits = model(x)
                elem_loss = loss_fn(logits, y) * m
                loss = elem_loss.sum() / torch.clamp(m.sum(), min=1.0)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_losses.append(float(loss.detach().cpu()))

        val_probs = predict_probs_float32(model, val_loader)
        val_aps = {}
        for warn_name, tgt_name, bad_val in WARNING_SPECS:
            j = TARGETS.index(tgt_name)
            yb, pb = to_warning_arrays(val_ds.targets, val_ds.mask, val_probs, j, bad_val)
            val_aps[warn_name] = float(average_precision_score(yb, pb))
        val_macro_all8 = float(np.mean(list(val_aps.values())))
        val_macro_core4 = float(np.mean([val_aps[c] for c in CORE_4_TARGETS]))

        ep_rec = {
            "epoch": epoch,
            "train_masked_bce": float(np.mean(batch_losses)),
            "val_macro_ap_all8": val_macro_all8,
            "val_macro_ap_core4": val_macro_core4,
            "val_per_label_ap": val_aps,
        }
        history.append(ep_rec)
        print(json.dumps(ep_rec), flush=True)

        if val_macro_all8 > best_score:
            best_score = val_macro_all8
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break

    elapsed_sec = time.perf_counter() - t0
    ckpt_path = ckpt_dir / "mobilenet_v3_large_best.pt"
    torch.save(best_state, ckpt_path)
    ckpt_sha256 = file_sha256(ckpt_path)

    best_model = make_model(len(TARGETS), pretrained=False).to(DEVICE)
    best_model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))

    val_probs = predict_probs_float32(best_model, val_loader)
    test_probs = predict_probs_float32(best_model, test_loader)

    thresholds = select_thresholds_inner_val(val_ds.targets, val_ds.mask, val_probs)
    test_metrics = compute_eval_metrics(test_ds.targets, test_ds.mask, test_probs, thresholds)
    test_ci_95 = group_bootstrap_ci(
        test_ds.targets, test_ds.mask, test_probs, test_df["group_id"].to_numpy()
    )

    # Also compute in-domain Pawpularity-only test metrics (only for targets labeled in Pawpularity)
    paw_mask_rows = (test_df["source"] == "pawpularity").to_numpy()
    paw_targets = [w for w in WARNING_SPECS if w[0] != "Truncated"]
    paw_per_label = {}
    for warn_name, tgt_name, bad_val in paw_targets:
        j = TARGETS.index(tgt_name)
        y_bad, p_bad = to_warning_arrays(
            test_ds.targets[paw_mask_rows], test_ds.mask[paw_mask_rows], test_probs[paw_mask_rows], j, bad_val
        )
        ap = float(average_precision_score(y_bad, p_bad))
        th_info = thresholds[warn_name]
        if th_info["enabled"]:
            th = float(th_info["threshold"])
            pred = (p_bad >= th).astype(np.int64)
            tn, fp, fn, tp = confusion_matrix(y_bad, pred, labels=[0, 1]).ravel().tolist()
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            fpr = fp / max(fp + tn, 1)
        else:
            th, tn, fp, fn, tp, prec, rec, fpr = None, None, None, None, None, None, None, None
        paw_per_label[warn_name] = {
            "n": int(len(y_bad)),
            "positives": int(y_bad.sum()),
            "ap": ap,
            "enabled": th is not None,
            "threshold": th,
            "precision": prec,
            "recall": rec,
            "fpr": fpr,
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        }
    paw_macro_ap = float(np.mean([paw_per_label[w[0]]["ap"] for w in paw_targets]))
    paw_core4_macro_ap = float(np.mean([paw_per_label[c]["ap"] for c in CORE_4_TARGETS]))

    np.savez_compressed(
        OUT_DIR / "val_predictions.npz",
        sample_id=np.asarray(val_df["sample_id"], dtype="U"),
        group_id=np.asarray(val_df["group_id"], dtype="U"),
        source=np.asarray(val_df["source"], dtype="U"),
        targets=val_ds.targets,
        mask=val_ds.mask,
        probs=val_probs,
    )
    np.savez_compressed(
        OUT_DIR / "test_predictions.npz",
        sample_id=np.asarray(test_df["sample_id"], dtype="U"),
        group_id=np.asarray(test_df["group_id"], dtype="U"),
        source=np.asarray(test_df["source"], dtype="U"),
        targets=test_ds.targets,
        mask=test_ds.mask,
        probs=test_probs,
    )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": "torchvision.mobilenet_v3_large",
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "seed": SEED,
        "hyperparams": {
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "precision_floor": PRECISION_FLOOR,
            "bootstrap_reps": BOOTSTRAP_REPS,
        },
        "split_counts": {
            "train_rows": int(len(train_df)),
            "train_groups": int(train_df["group_id"].nunique()),
            "val_rows": int(len(val_df)),
            "val_groups": int(val_df["group_id"].nunique()),
            "test_rows": int(len(test_df)),
            "test_groups": int(test_df["group_id"].nunique()),
        },
        "strict_group_isolation_verified": True,
        "eval_dtype": "float32",
        "best_epoch": best_epoch,
        "best_val_macro_ap_all8": best_score,
        "elapsed_seconds": round(elapsed_sec, 2),
        "app_model_promoted": False,
        "checkpoints": {
            "mobilenet_v3_large_best": {
                "path": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
                "sha256": ckpt_sha256,
                "size_bytes": int(ckpt_path.stat().st_size),
            }
        },
        "inner_val_thresholds": thresholds,
        "test_metrics": {
            **test_metrics,
            "ci_95": test_ci_95,
        },
        "test_pawpularity_subset": {
            "rows": int(paw_mask_rows.sum()),
            "groups": int(test_df.loc[paw_mask_rows, "group_id"].nunique()),
            "macro_ap_all7": paw_macro_ap,
            "core_4_macro_ap": paw_core4_macro_ap,
            "per_label": paw_per_label,
        },
        "epoch_history": history,
    }
    metrics_path = OUT_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {metrics_path} (best_epoch={best_epoch}, test_macro_ap={test_metrics['macro_ap']:.4f})", flush=True)


if __name__ == "__main__":
    main()
