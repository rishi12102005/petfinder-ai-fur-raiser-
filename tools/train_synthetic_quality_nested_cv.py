"""Unbiased outer-fold comparison of real-only and low-weight synthetic tip training."""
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
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REAL = DATA / "training_v2" / "real"
SYNTH = DATA / "training_v2" / "synthetic_quality_v1"
OUT = DATA / "review" / "synthetic_quality_v2_nested"
TARGETS = ["Blur", "Occlusion", "Info", "Collage"]
FOLDS = 3
INNER_VALIDATION_FRACTION = 0.12
MAX_EPOCHS = 8
PATIENCE = 2
BATCH = 32
SYNTH_BROAD_WEIGHT = 0.05
SYNTH_BLUR_WEIGHT = 0.20
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RECIPES = ("real_only", "broad_synthetic_low_weight", "blur_only_low_weight")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class PhotoDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        root = SYNTH if bool(row["is_synthetic"]) else ROOT
        path = root / str(row["image_path"])
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB").resize((224, 224), Image.Resampling.BOX)
            x = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1).float().div_(255)
        y = torch.as_tensor([float(row[c]) for c in TARGETS], dtype=torch.float32)
        return x, y, float(row["sample_weight"])


def load_inputs():
    real = pd.read_csv(REAL / "tables" / "pawpularity_train.csv", dtype={"Id": str})
    groups = pd.read_csv(REAL / "near_duplicate_groups.csv",
                         dtype={"Id": str, "near_duplicate_group": str})
    if real.Id.duplicated().any() or groups.Id.duplicated().any() or set(real.Id) != set(groups.Id):
        raise ValueError("Real training IDs do not match the near-duplicate group manifest")
    real = real.merge(groups[["Id", "near_duplicate_group"]], on="Id", how="left", validate="one_to_one")
    if real.near_duplicate_group.isna().any():
        raise ValueError("Missing real near-duplicate group")
    real["image_path"] = real.Id.map(lambda value:
        (DATA / "petfinder-pawpularity-score" / "train" / f"{value}.jpg").relative_to(ROOT).as_posix())
    real["is_synthetic"] = False
    real["sample_weight"] = 1.0
    synthetic = pd.read_csv(SYNTH / "manifest.csv", keep_default_na=False, low_memory=False)
    if synthetic.output_sha256.duplicated().any():
        raise ValueError("Synthetic image hash duplicate found")
    if synthetic.source_group.isna().any() or set(synthetic.source_group) - set(groups.near_duplicate_group):
        raise ValueError("Synthetic source group does not align with real groups")
    synthetic = synthetic.rename(columns={"blur_target": "Blur", "occlusion_target": "Occlusion",
        "info_target": "Info", "collage_target": "Collage"})
    synthetic["is_synthetic"] = True
    if synthetic.groupby("source_group").source_id.nunique().max() < 1:
        raise ValueError("Malformed synthetic source grouping")
    return real, synthetic


def make_initial_state() -> dict[str, torch.Tensor]:
    seed_everything(20261220)
    model = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(TARGETS))
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def make_model(initial_state: dict[str, torch.Tensor]) -> nn.Module:
    model = mobilenet_v3_large(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(TARGETS))
    model.load_state_dict(initial_state)
    return model.to(DEVICE)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader) -> np.ndarray:
    model.eval()
    out = []
    for x, _, _ in loader:
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            out.append(torch.sigmoid(model(x.to(DEVICE, non_blocking=True))).float().cpu().numpy())
    return np.concatenate(out, axis=0)


def best_inner_thresholds(y: np.ndarray, p: np.ndarray) -> list[float]:
    thresholds = []
    for column in range(y.shape[1]):
        precision, recall, th = precision_recall_curve(y[:, column], p[:, column])
        if len(th) == 0:
            thresholds.append(0.5)
            continue
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        thresholds.append(float(th[int(np.nanargmax(f1))]))
    return thresholds


def make_frame(real_rows: pd.DataFrame, synthetic_rows: pd.DataFrame | None,
               recipe: str) -> pd.DataFrame:
    base = real_rows.copy()
    base["sample_weight"] = 1.0
    base["is_synthetic"] = False
    frames = [base]
    if recipe != "real_only":
        if synthetic_rows is None or synthetic_rows.empty:
            raise ValueError(f"Recipe {recipe} was given no synthetic training rows")
        selected = synthetic_rows.copy()
        if recipe == "broad_synthetic_low_weight":
            selected = selected[selected.condition.isin(["blur", "occlusion", "info_overlay", "collage"])].copy()
            selected["sample_weight"] = SYNTH_BROAD_WEIGHT
        elif recipe == "blur_only_low_weight":
            selected = selected[selected.condition == "blur"].copy()
            selected["sample_weight"] = SYNTH_BLUR_WEIGHT
        else:
            raise ValueError(f"Unknown recipe: {recipe}")
        selected["is_synthetic"] = True
        frames.append(selected)
    fit = pd.concat(frames, ignore_index=True, sort=False)
    return fit


def train_one(recipe: str, fold: int, initial_state, real_train, inner_val, outer_test,
              synthetic, fit_seed: int) -> tuple[dict, np.ndarray, np.ndarray]:
    start = time.perf_counter()
    seed_everything(fit_seed)
    source_train_groups = set(real_train.near_duplicate_group.astype(str))
    source_val_groups = set(inner_val.near_duplicate_group.astype(str))
    source_test_groups = set(outer_test.near_duplicate_group.astype(str))
    if source_train_groups & source_val_groups or source_train_groups & source_test_groups or source_val_groups & source_test_groups:
        raise ValueError("Near-duplicate groups overlap between inner train, inner validation, and outer test")
    syn_train = synthetic[synthetic.source_group.astype(str).isin(source_train_groups)].copy()
    syn_val_overlap = synthetic[synthetic.source_group.astype(str).isin(source_val_groups | source_test_groups)]
    if syn_val_overlap.empty is False and recipe != "real_only":
        # Held-out derivatives exist in the dataset but must never enter this recipe's training rows.
        assert not set(syn_train.source_group.astype(str)) & (source_val_groups | source_test_groups)
    fit_frame = make_frame(real_train, syn_train, recipe)
    if set(fit_frame.near_duplicate_group.dropna().astype(str)) & (source_val_groups | source_test_groups):
        raise ValueError("Synthetic or real group leaked into validation/test fit data")
    fit_frame = fit_frame.sample(frac=1, random_state=fit_seed).reset_index(drop=True)
    inner_val = inner_val.copy()
    outer_test = outer_test.copy()
    inner_val["sample_weight"] = 1.0
    outer_test["sample_weight"] = 1.0
    inner_val["is_synthetic"] = False
    outer_test["is_synthetic"] = False
    train_gen = torch.Generator().manual_seed(fit_seed)
    train_loader = DataLoader(PhotoDataset(fit_frame), batch_size=BATCH, shuffle=True, num_workers=2,
                              pin_memory=DEVICE.type == "cuda", generator=train_gen)
    inner_loader = DataLoader(PhotoDataset(inner_val), batch_size=BATCH * 2, shuffle=False, num_workers=2,
                              pin_memory=DEVICE.type == "cuda")
    outer_loader = DataLoader(PhotoDataset(outer_test), batch_size=BATCH * 2, shuffle=False, num_workers=2,
                              pin_memory=DEVICE.type == "cuda")
    model = make_model(initial_state)
    positives = real_train[TARGETS].sum().to_numpy(dtype=np.float64)
    pos_weight = torch.as_tensor((len(real_train) - positives) / np.maximum(positives, 1),
                                 dtype=torch.float32, device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    best_inner_ap, best_epoch, stale, best_state = -1.0, 0, 0, None
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        losses = []
        for x, y, weight in train_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            weight = weight.to(DEVICE, non_blocking=True).view(-1, 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = (loss_fn(model(x), y) * weight).mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        inner_pred = predict(model, inner_loader)
        inner_true = inner_val[TARGETS].to_numpy(dtype=np.int64)
        inner_ap = float(np.mean([average_precision_score(inner_true[:, j], inner_pred[:, j])
                                  for j in range(len(TARGETS))]))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "inner_real_macro_ap": inner_ap})
        print(json.dumps({"fold": fold, "recipe": recipe, **history[-1]}), flush=True)
        if inner_ap > best_inner_ap + 1e-5:
            best_inner_ap, best_epoch, stale = inner_ap, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    if best_state is None:
        raise RuntimeError(f"No checkpoint was produced for {recipe} fold {fold}")
    model.load_state_dict(best_state)
    # Outer-fold output is first and only evaluated after model/epoch selection is complete.
    outer_pred = predict(model, outer_loader)
    outer_true = outer_test[TARGETS].to_numpy(dtype=np.int64)
    inner_pred = predict(model, inner_loader)
    thresholds = best_inner_thresholds(inner_true, inner_pred)
    per_label = {}
    for j, label in enumerate(TARGETS):
        y, p = outer_true[:, j], outer_pred[:, j]
        pred = p >= thresholds[j]
        per_label[label] = {"average_precision": float(average_precision_score(y, p)),
                            "threshold_inner_f1": thresholds[j],
                            "precision_at_inner_threshold": float(precision_score(y, pred, zero_division=0)),
                            "recall_at_inner_threshold": float(recall_score(y, pred, zero_division=0)),
                            "f1_at_inner_threshold": float(f1_score(y, pred, zero_division=0))}
    checkpoint = OUT / "checkpoints" / f"fold{fold}_{recipe}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, checkpoint)
    result = {"fold": fold, "recipe": recipe, "fit_seed": fit_seed,
              "real_train_rows": len(real_train), "inner_validation_rows": len(inner_val),
              "outer_test_rows": len(outer_test), "synthetic_train_rows": int(fit_frame.is_synthetic.sum()),
              "train_source_groups": len(source_train_groups), "inner_validation_groups": len(source_val_groups),
              "outer_test_groups": len(source_test_groups), "best_epoch": best_epoch,
              "best_inner_macro_ap": best_inner_ap, "outer_per_label": per_label,
              "outer_macro_ap": float(np.mean([v["average_precision"] for v in per_label.values()])),
              "epoch_history": history, "checkpoint": str(checkpoint.relative_to(ROOT)),
              "checkpoint_sha256": sha256(checkpoint), "elapsed_seconds": time.perf_counter() - start}
    return result, outer_true, outer_pred


def macro_ap(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([average_precision_score(y[:, j], p[:, j]) for j in range(y.shape[1])]))


def paired_group_bootstrap(y, base, candidate, groups, seed=20261220, draws=1000):
    rng = np.random.default_rng(seed)
    unique, group_ix = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    members = [np.flatnonzero(group_ix == i) for i in range(len(unique))]
    deltas = []
    for _ in range(draws):
        chosen = rng.integers(0, len(unique), len(unique))
        rows = np.concatenate([members[i] for i in chosen])
        if all(np.unique(y[rows, j]).size == 2 for j in range(y.shape[1])):
            deltas.append(macro_ap(y[rows], candidate[rows]) - macro_ap(y[rows], base[rows]))
    return [float(np.quantile(deltas, .025)), float(np.quantile(deltas, .975))]


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite nested experiment: {OUT}")
    real, synthetic = load_inputs()
    groups = real.near_duplicate_group.astype(str).to_numpy()
    y = real[TARGETS].to_numpy(dtype=np.int64)
    if np.any(~np.isin(y, [0, 1])):
        raise ValueError("Invalid real tip labels")
    if len(set(groups)) < FOLDS:
        raise ValueError("Not enough source groups for outer validation")
    initial_state = make_initial_state()
    OUT.mkdir(parents=True)
    np.savez_compressed(OUT / "initial_state.npz", **{k: v.numpy() for k, v in initial_state.items()})
    oof = {recipe: np.full((len(real), len(TARGETS)), np.nan, dtype=np.float32) for recipe in RECIPES}
    fold_id = np.full(len(real), -1, dtype=np.int8)
    fold_reports = []
    split_records = []
    outer = GroupKFold(n_splits=FOLDS)
    for fold, (outer_train_ix, outer_test_ix) in enumerate(outer.split(real, groups=groups), 1):
        outer_train = real.iloc[outer_train_ix].copy()
        outer_test = real.iloc[outer_test_ix].copy()
        inner_split = GroupShuffleSplit(n_splits=1, test_size=INNER_VALIDATION_FRACTION,
                                        random_state=20261220 + fold)
        inner_train_rel, inner_val_rel = next(inner_split.split(outer_train, groups=outer_train.near_duplicate_group))
        inner_train = outer_train.iloc[inner_train_rel].copy()
        inner_val = outer_train.iloc[inner_val_rel].copy()
        train_groups = set(inner_train.near_duplicate_group.astype(str))
        val_groups = set(inner_val.near_duplicate_group.astype(str))
        test_groups = set(outer_test.near_duplicate_group.astype(str))
        if train_groups & val_groups or train_groups & test_groups or val_groups & test_groups:
            raise ValueError(f"Fold {fold} has near-duplicate group leakage")
        fit_seed = 20261230 + fold
        fold_id[outer_test_ix] = fold
        for ix in outer_train_ix:
            split_records.append({"Id": real.iloc[ix].Id, "group": groups[ix], "outer_fold": fold,
                                  "role": "inner_train" if real.iloc[ix].near_duplicate_group in train_groups else "inner_stop"})
        for ix in outer_test_ix:
            split_records.append({"Id": real.iloc[ix].Id, "group": groups[ix], "outer_fold": fold, "role": "outer_test"})
        fold_result = {"fold": fold, "inner_seed": 20261220 + fold, "fit_seed": fit_seed,
                       "outer_train_rows": len(outer_train), "inner_train_rows": len(inner_train),
                       "inner_validation_rows": len(inner_val), "outer_test_rows": len(outer_test),
                       "fits": {}}
        for recipe in RECIPES:
            seed_everything(fit_seed)
            result, truth, pred = train_one(recipe, fold, initial_state, inner_train, inner_val,
                                            outer_test, synthetic, fit_seed)
            if not np.array_equal(truth, y[outer_test_ix]):
                raise ValueError("Outer test labels changed between recipes")
            if np.any(np.isfinite(oof[recipe][outer_test_ix])):
                raise ValueError("An outer validation row was evaluated twice")
            oof[recipe][outer_test_ix] = pred
            fold_result["fits"][recipe] = result
        fold_reports.append(fold_result)
        print(json.dumps({"outer_fold_complete": fold, "n": len(outer_test),
                          "macro_ap": {recipe: fold_result["fits"][recipe]["outer_macro_ap"] for recipe in RECIPES}}, indent=2), flush=True)
    if np.any(fold_id < 0) or any(np.isnan(v).any() for v in oof.values()):
        raise ValueError("OOF predictions are incomplete")
    baseline = oof["real_only"]
    summaries = {}
    for recipe in RECIPES:
        summaries[recipe] = {"pooled_oof_macro_ap": macro_ap(y, oof[recipe]),
            "per_label_ap": {label: float(average_precision_score(y[:, j], oof[recipe][:, j]))
                             for j, label in enumerate(TARGETS)}}
    comparisons = {}
    for candidate in RECIPES[1:]:
        delta = summaries[candidate]["pooled_oof_macro_ap"] - summaries["real_only"]["pooled_oof_macro_ap"]
        per_label_delta = {label: summaries[candidate]["per_label_ap"][label] -
                           summaries["real_only"]["per_label_ap"][label] for label in TARGETS}
        fold_deltas = [fold["fits"][candidate]["outer_macro_ap"] - fold["fits"]["real_only"]["outer_macro_ap"]
                       for fold in fold_reports]
        ci = paired_group_bootstrap(y, baseline, oof[candidate], groups, seed=20261220)
        gate = bool(delta >= .02 and ci[0] > 0 and sum(v > 0 for v in fold_deltas) >= 2
                    and min(per_label_delta.values()) >= -.02)
        comparisons[candidate] = {"pooled_macro_ap_delta": float(delta), "per_label_ap_delta": per_label_delta,
            "fold_macro_ap_deltas": list(map(float, fold_deltas)), "paired_group_bootstrap_95pct": ci,
            "outer_folds_improved": int(sum(v > 0 for v in fold_deltas)), "promotion_metric_gate_pass": gate}
    np.savez_compressed(OUT / "oof_predictions.npz", ids=real.Id.to_numpy(dtype=str), groups=groups,
                        fold=fold_id, truth=y, **{key: value for key, value in oof.items()})
    pd.DataFrame(split_records).to_csv(OUT / "split_lineage.csv", index=False)
    report = {"task": "four real retake-tip labels: Blur, Occlusion, Info, Collage",
        "validation": "3-fold GroupKFold by thumbnail-cosine near-duplicate group; inner group split selects epoch/threshold",
        "outer_test_used_for_selection": False, "rng_reset_for_each_fit": True,
        "synthetic_targets_are_not_adoption_or_pawpularity_scores": True,
        "synthetic_source_rows": int(synthetic.source_id.nunique()), "synthetic_weight_broad": SYNTH_BROAD_WEIGHT,
        "synthetic_weight_blur_only": SYNTH_BLUR_WEIGHT, "folds": fold_reports, "summaries": summaries,
        "comparisons_vs_real_only": comparisons,
        "decision": ("metric gate passed; shared-app-model/payload/parity gates still required"
                     if any(v["promotion_metric_gate_pass"] for v in comparisons.values())
                     else "no-go; keep current app model unchanged"),
        "device": str(DEVICE), "batch_size": BATCH, "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE, "inner_validation_fraction": INNER_VALIDATION_FRACTION,
        "notes": ["Only outer-fold real images contribute to final OOF metrics.",
                  "Synthetic held-out condition accuracy is not used for promotion.",
                  "This is an auxiliary four-tip head, not the deployed multi-task model."]}
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summaries": summaries, "comparisons_vs_real_only": comparisons,
                      "decision": report["decision"]}, indent=2))


if __name__ == "__main__":
    main()
