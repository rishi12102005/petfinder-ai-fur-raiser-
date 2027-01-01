"""Controlled photo-tip repair experiment: overlap audit, Oxford 200/600 split, and <=12-fit MobileNetV3-Large evaluation."""
from __future__ import annotations

import csv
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
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PAW_CSV = DATA / "petfinder-pawpularity-score" / "train.csv"
PAW_IMG_DIR = DATA / "petfinder-pawpularity-score" / "train"
BLUR_MANIFEST = DATA / "external" / "kwentar_blur_v1" / "processed_v1" / "manifest.csv"
OXFORD_DIR = DATA / "external" / "oxford_iiit_pet_v1"
PRIOR_LINEAGE = DATA / "review" / "synthetic_quality_v2_nested" / "split_lineage.csv"
OUT = DATA / "review" / "photo_tip_repair_v1"

TARGETS = ["Blur", "Occlusion", "Info", "Collage"]
FOLDS = 3
INNER_VAL_FRAC = 0.12
MAX_EPOCHS = 8
PATIENCE = 2
BATCH_SIZE = 32
LR = 3e-4
WEIGHT_DECAY = 1e-4
SEED = 20261220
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


def thumb_vec(path: Path) -> np.ndarray:
    with Image.open(path) as src:
        img = ImageOps.exif_transpose(src).convert("RGB").resize((224, 224), Image.Resampling.BOX)
        v = np.asarray(img, dtype=np.float32)[::14, ::14].mean(axis=2).reshape(-1)
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def audit_overlaps_and_prepare_oxford(paw_df: pd.DataFrame, blur_df: pd.DataFrame) -> tuple[dict, pd.Series]:
    """Check exact SHA-256 and perceptual (>0.97) overlap across Pawpularity, Oxford, and Kaggle Blur."""
    ox_tpl = pd.read_csv(OXFORD_DIR / "fresh_test_label_template.csv", dtype={"image_id": str})
    ox_grp = pd.read_csv(OXFORD_DIR / "fresh_test_near_duplicate_groups.csv", dtype={"image_id": str})
    ox_df = ox_tpl.merge(ox_grp, on="image_id", how="inner")
    if len(ox_df) != len(ox_tpl):
        raise ValueError("Oxford template/group join mismatch")

    records = []
    for r in paw_df.itertuples():
        p = PAW_IMG_DIR / f"{r.Id}.jpg"
        records.append(("paw", str(r.Id), p))
    for r in blur_df.itertuples():
        records.append(("blur", f"{r.scene_id}_{r.condition}", ROOT / str(r.image_path)))
    for r in ox_df.itertuples():
        records.append(("oxford", str(r.image_id), OXFORD_DIR / str(r.image_relpath)))

    hashes = {}
    exact_cross = []
    vecs = []
    for ds, item_id, path in records:
        if not path.is_file():
            raise FileNotFoundError(f"Missing image: {path}")
        d = file_sha256(path)
        if d in hashes and hashes[d][0] != ds:
            exact_cross.append({"a": hashes[d], "b": [ds, item_id], "sha256": d})
        hashes.setdefault(d, [ds, item_id])
        vecs.append(thumb_vec(path))

    mat = np.stack(vecs)
    n_paw = len(paw_df)
    n_blur = len(blur_df)
    paw_mat = mat[:n_paw]
    blur_mat = mat[n_paw : n_paw + n_blur]
    ox_mat = mat[n_paw + n_blur :]

    def cross_hits(a_mat, a_ids, b_mat, b_ids, a_name, b_name):
        hits = []
        for s in range(0, len(a_mat), 256):
            sims = a_mat[s : s + 256] @ b_mat.T
            rr, cc = np.where(sims > 0.97)
            for r, c in zip(rr, cc):
                hits.append({a_name: a_ids[s + int(r)], b_name: b_ids[int(c)], "cosine": float(sims[r, c])})
        return hits

    paw_blur_hits = cross_hits(paw_mat, paw_df.Id.tolist(), blur_mat, blur_df.scene_id.tolist(), "paw_id", "blur_scene")
    paw_ox_hits = cross_hits(paw_mat, paw_df.Id.tolist(), ox_mat, ox_df.image_id.tolist(), "paw_id", "oxford_id")
    blur_ox_hits = cross_hits(blur_mat, blur_df.scene_id.tolist(), ox_mat, ox_df.image_id.tolist(), "blur_scene", "oxford_id")

    # Build Pawpularity near-duplicate groups (merge any >0.97 pairs)
    parent = np.arange(n_paw, dtype=np.int32)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    internal_pairs = 0
    for s in range(0, n_paw, 256):
        sims = paw_mat[s : s + 256] @ paw_mat.T
        rr, cc = np.where(sims > 0.97)
        for r, c in zip(rr, cc):
            a, b = s + int(r), int(c)
            if b > a:
                union(a, b)
                internal_pairs += 1

    roots = [find(i) for i in range(n_paw)]
    paw_ids = paw_df.Id.tolist()
    root_name = {rt: min(paw_ids[i] for i, v in enumerate(roots) if v == rt) for rt in set(roots)}
    paw_groups = pd.Series([root_name[v] for v in roots], index=paw_df.index, name="group")

    # Generate disjoint 200-group Oxford pilot and 600-group Oxford sealed templates
    unique_ox = ox_df.sort_values(["external_near_duplicate_group", "image_id"]).drop_duplicates(
        "external_near_duplicate_group"
    )
    rng = random.Random(SEED + 77)
    ox_groups_shuffled = unique_ox.to_dict(orient="records")
    rng.shuffle(ox_groups_shuffled)
    pilot_rows = ox_groups_shuffled[:200]
    sealed_rows = ox_groups_shuffled[200:800]
    assert not ({r["external_near_duplicate_group"] for r in pilot_rows} & {r["external_near_duplicate_group"] for r in sealed_rows})

    fields = ["image_id", "image_relpath", "species_code", "breed_index",
              "blur", "occlusion", "info", "collage", "uncertain", "confidence", "notes"]
    for prefix, subset in [("pilot_200", pilot_rows), ("sealed_600", sealed_rows)]:
        for rater in (1, 2):
            out_csv = OXFORD_DIR / f"{prefix}_rater{rater}_template.csv"
            if not out_csv.exists():
                rows_r = subset.copy()
                random.Random(SEED + rater * 100 + len(subset)).shuffle(rows_r)
                with out_csv.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    for row in rows_r:
                        w.writerow({k: row[k] for k in fields[:4]})

    audit = {
        "paw_rows": int(n_paw),
        "paw_unique_groups": int(paw_groups.nunique()),
        "paw_internal_near_dup_pairs": int(internal_pairs),
        "blur_rows": int(n_blur),
        "oxford_test_rows": int(len(ox_df)),
        "oxford_unique_groups": int(len(unique_ox)),
        "exact_cross_dataset_overlaps": exact_cross,
        "perceptual_paw_blur_overlaps": paw_blur_hits,
        "perceptual_paw_oxford_overlaps": paw_ox_hits,
        "perceptual_blur_oxford_overlaps": blur_ox_hits,
        "oxford_pilot_groups": len(pilot_rows),
        "oxford_sealed_groups": len(sealed_rows),
        "quarantined_rows": 0,
    }
    return audit, paw_groups


class PetDataset(Dataset):
    def __init__(self, paths: list[Path], targets: np.ndarray, normalize: bool):
        self.paths = paths
        self.targets = targets.astype(np.float32)
        self.normalize = normalize

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as src:
            img = ImageOps.exif_transpose(src).convert("RGB").resize((224, 224), Image.Resampling.BOX)
            arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        if self.normalize:
            arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(arr.copy()), torch.from_numpy(self.targets[idx].copy())


def make_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_large(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def predict_probs(model: nn.Module, loader: DataLoader) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.inference_mode():
        for x, _ in loader:
            with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                logits = model(x.to(DEVICE, non_blocking=True))
            probs = torch.sigmoid(logits.float()).cpu().numpy().astype(np.float32)
            if not np.isfinite(probs).all():
                raise ValueError("Non-finite predictions detected")
            chunks.append(probs)
    return np.vstack(chunks)


def train_model(
    init_state_dict: dict,
    train_ds: Dataset,
    val_ds: Dataset,
    fit_seed: int,
    num_classes: int,
    ckpt_path: Path,
) -> tuple[nn.Module, dict]:
    seed_all(fit_seed)
    model = make_model(num_classes, pretrained=False).to(DEVICE)
    model.load_state_dict(init_state_dict, strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(fit_seed)
    tr_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=g, num_workers=0)
    va_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    best_score = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    val_y = val_ds.targets

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for x, y in tr_loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = loss_fn(model(x.to(DEVICE, non_blocking=True)), y.to(DEVICE, non_blocking=True))
            loss.backward()
            opt.step()

        va_p = predict_probs(model, va_loader)
        aps = [float(average_precision_score(val_y[:, j], va_p[:, j])) for j in range(num_classes)]
        macro_ap = float(np.mean(aps))
        if macro_ap > best_score:
            best_score = macro_ap
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break

    torch.save(best_state, ckpt_path)
    reloaded = make_model(num_classes, pretrained=False).to(DEVICE)
    reloaded.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    return reloaded, {"best_epoch": best_epoch, "inner_val_macro_ap": best_score, "ckpt_sha256": file_sha256(ckpt_path)}


def select_thresholds_inner_val(y_val: np.ndarray, p_val: np.ndarray) -> dict[str, dict]:
    """Select threshold maximizing recall subject to precision >= 0.80 on inner validation."""
    out = {}
    for j, name in enumerate(TARGETS):
        prec, rec, th = precision_recall_curve(y_val[:, j], p_val[:, j])
        # prec/rec have len = len(th) + 1
        valid = np.where(prec[:-1] >= 0.80)[0]
        if len(valid) == 0:
            out[name] = {"enabled": False, "threshold": None, "val_precision": None, "val_recall": None}
        else:
            best_idx = valid[int(np.argmax(rec[valid]))]
            out[name] = {
                "enabled": True,
                "threshold": float(th[best_idx]),
                "val_precision": float(prec[best_idx]),
                "val_recall": float(rec[best_idx]),
            }
    return out


def compute_full_metrics(y: np.ndarray, p: np.ndarray, thresholds: list[dict[str, dict]]) -> dict:
    per_label = {}
    for j, name in enumerate(TARGETS):
        ap = float(average_precision_score(y[:, j], p[:, j]))
        # Use median enabled threshold across folds, or disable if any fold couldn't support 0.80
        ths = [t[name]["threshold"] for t in thresholds if t[name]["enabled"]]
        if len(ths) == len(thresholds):
            th = float(np.median(ths))
            pred = (p[:, j] >= th).astype(np.int64)
            tn, fp, fn, tp = confusion_matrix(y[:, j], pred, labels=[0, 1]).ravel().tolist()
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            fpr = fp / max(fp + tn, 1)
        else:
            th, tn, fp, fn, tp, prec, rec, fpr = None, None, None, None, None, None, None, None
        per_label[name] = {
            "ap": ap,
            "enabled": th is not None,
            "threshold": th,
            "precision": prec,
            "recall": rec,
            "fpr": fpr,
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        }
    return {
        "macro_ap": float(np.mean([per_label[n]["ap"] for n in TARGETS])),
        "per_label": per_label,
    }


def group_bootstrap_ci(y: np.ndarray, p: np.ndarray, groups: np.ndarray, p_ref: np.ndarray | None = None) -> dict:
    """95% CI by resampling whole near-duplicate groups."""
    uniq = np.unique(groups)
    grp_to_idx = [np.where(groups == g)[0] for g in uniq]
    rng = np.random.default_rng(SEED + 999)
    n_g = len(uniq)
    vals = {t: [] for t in TARGETS + ["macro_ap"]}
    diffs = {t: [] for t in TARGETS + ["macro_ap"]}

    for _ in range(BOOTSTRAP_REPS):
        chosen = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([grp_to_idx[c] for c in chosen])
        yb, pb = y[idx], p[idx]
        aps = [float(average_precision_score(yb[:, j], pb[:, j])) for j in range(len(TARGETS))]
        for j, t in enumerate(TARGETS):
            vals[t].append(aps[j])
        vals["macro_ap"].append(float(np.mean(aps)))
        if p_ref is not None:
            pr = p_ref[idx]
            raps = [float(average_precision_score(yb[:, j], pr[:, j])) for j in range(len(TARGETS))]
            for j, t in enumerate(TARGETS):
                diffs[t].append(aps[j] - raps[j])
            diffs["macro_ap"].append(float(np.mean(aps) - np.mean(raps)))

    out = {"ci_95": {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()}}
    if p_ref is not None:
        out["diff_vs_control_ci_95"] = {
            k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in diffs.items()
        }
    return out


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)
    (OUT / "checkpoints").mkdir()

    paw_df = pd.read_csv(PAW_CSV, dtype={"Id": str})
    blur_df = pd.read_csv(BLUR_MANIFEST, dtype={"scene_id": str})

    audit, paw_groups = audit_overlaps_and_prepare_oxford(paw_df, blur_df)
    (OUT / "overlap_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    # Fit counter (strictly <= 12)
    fit_count = 0

    # --- Fit 0 (1/12): Generic Kaggle Blur pretraining (normalized MobileNetV3-Large) ---
    seed_all(SEED)
    blur_init = make_model(1, pretrained=True).state_dict()
    blur_pool = blur_df[blur_df.split == "train"].copy()
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    b_tr_idx, b_va_idx = next(gss.split(blur_pool, groups=blur_pool.scene_id))
    b_tr = blur_pool.iloc[b_tr_idx]
    b_va = blur_pool.iloc[b_va_idx]
    assert not (set(b_tr.scene_id) & set(b_va.scene_id))

    b_tr_ds = PetDataset([ROOT / p for p in b_tr.image_path], b_tr[["blur_target"]].to_numpy(dtype=np.float32), normalize=True)
    b_va_ds = PetDataset([ROOT / p for p in b_va.image_path], b_va[["blur_target"]].to_numpy(dtype=np.float32), normalize=True)
    blur_model, blur_info = train_model(
        blur_init, b_tr_ds, b_va_ds, SEED, 1, OUT / "checkpoints" / "fit0_kaggle_blur.pt"
    )
    fit_count += 1

    # Prepare pretrained 4-target init from Fit 0 (replace binary head with fresh seeded 4-target head)
    seed_all(SEED)
    pet_base_model = make_model(len(TARGETS), pretrained=True)
    pet_base_state = {k: v.clone() for k, v in pet_base_model.state_dict().items()}

    blur_backbone_state = {
        k: v.clone() for k, v in blur_model.state_dict().items() if not k.startswith("classifier.3.")
    }
    ext_init_state = {k: v.clone() for k, v in pet_base_state.items()}
    ext_init_state.update(blur_backbone_state)

    # --- 3 Grouped Folds on Pawpularity (9 fits: Control, Norm-Only, External-Pretrained) ---
    paw_paths = [PAW_IMG_DIR / f"{pid}.jpg" for pid in paw_df.Id]
    y_paw = paw_df[TARGETS].to_numpy(dtype=np.float32)
    groups_arr = paw_groups.to_numpy()
    gkf = GroupKFold(n_splits=FOLDS)
    splits = list(gkf.split(paw_df, groups=groups_arr))

    recipes = {
        "control_raw": {"normalize": False, "init": pet_base_state},
        "norm_only": {"normalize": True, "init": pet_base_state},
        "external_blur_pretrain": {"normalize": True, "init": ext_init_state},
    }

    oof_preds = {r: np.full((len(paw_df), len(TARGETS)), np.nan, dtype=np.float32) for r in recipes}
    fold_ids = np.full(len(paw_df), -1, dtype=np.int8)
    fold_thresholds = {r: [] for r in recipes}
    fit_records = [{"fit": 0, "name": "kaggle_blur_pretrain", **blur_info}]

    for fold, (tr_idx, te_idx) in enumerate(splits, 1):
        tr_groups = groups_arr[tr_idx]
        te_groups = groups_arr[te_idx]
        assert not (set(tr_groups) & set(te_groups)), "Outer group leakage!"
        inner_split = GroupShuffleSplit(n_splits=1, test_size=INNER_VAL_FRAC, random_state=SEED + fold)
        in_tr_rel, in_va_rel = next(inner_split.split(tr_idx, groups=tr_groups))
        in_tr_idx, in_va_idx = tr_idx[in_tr_rel], tr_idx[in_va_rel]
        assert not (set(groups_arr[in_tr_idx]) & set(groups_arr[in_va_idx])), "Inner group leakage!"
        fold_ids[te_idx] = fold
        fit_seed = SEED + 100 + fold

        for rname, rcfg in recipes.items():
            tr_ds = PetDataset([paw_paths[i] for i in in_tr_idx], y_paw[in_tr_idx], rcfg["normalize"])
            va_ds = PetDataset([paw_paths[i] for i in in_va_idx], y_paw[in_va_idx], rcfg["normalize"])
            te_ds = PetDataset([paw_paths[i] for i in te_idx], y_paw[te_idx], rcfg["normalize"])

            ckpt = OUT / "checkpoints" / f"{rname}_fold{fold}.pt"
            model, finfo = train_model(rcfg["init"], tr_ds, va_ds, fit_seed, len(TARGETS), ckpt)
            fit_count += 1

            va_p = predict_probs(model, DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False))
            te_p = predict_probs(model, DataLoader(te_ds, batch_size=BATCH_SIZE, shuffle=False))
            oof_preds[rname][te_idx] = te_p

            ths = select_thresholds_inner_val(y_paw[in_va_idx], va_p)
            fold_thresholds[rname].append(ths)
            fit_records.append({"fit": fit_count - 1, "recipe": rname, "fold": fold, "fit_seed": fit_seed, **finfo})

    assert fit_count == 10
    for rname in recipes:
        assert not np.isnan(oof_preds[rname]).any()

    np.savez_compressed(
        OUT / "oof_predictions.npz",
        ids=np.asarray(paw_df.Id, dtype="U"),
        groups=np.asarray(groups_arr, dtype="U"),
        fold=fold_ids,
        truth=y_paw.astype(np.int64),
        **oof_preds,
    )

    ctrl_m = compute_full_metrics(y_paw.astype(np.int64), oof_preds["control_raw"], fold_thresholds["control_raw"])
    ctrl_ci = group_bootstrap_ci(y_paw.astype(np.int64), oof_preds["control_raw"], groups_arr)
    results = {"control_raw": {**ctrl_m, **ctrl_ci}}

    gate_winners = []
    for rname in ("norm_only", "external_blur_pretrain"):
        m = compute_full_metrics(y_paw.astype(np.int64), oof_preds[rname], fold_thresholds[rname])
        ci = group_bootstrap_ci(y_paw.astype(np.int64), oof_preds[rname], groups_arr, oof_preds["control_raw"])
        blur_gain = m["per_label"]["Blur"]["ap"] - ctrl_m["per_label"]["Blur"]["ap"]
        macro_gain = m["macro_ap"] - ctrl_m["macro_ap"]
        other_losses = [m["per_label"][t]["ap"] - ctrl_m["per_label"][t]["ap"] for t in ("Occlusion", "Info", "Collage")]
        passes = (blur_gain >= 0.02) and (macro_gain >= 0.0) and all(d >= -0.01 for d in other_losses)
        results[rname] = {
            **m, **ci,
            "blur_ap_gain": blur_gain,
            "macro_ap_gain": macro_gain,
            "passes_dev_gate": passes,
        }
        if passes:
            gate_winners.append((rname, blur_gain))

    # Conditional Fits 11 & 12 only if a challenger passes the dev gate
    full_dev_fits = []
    if gate_winners:
        best_challenger = max(gate_winners, key=lambda x: x[1])[0]
        gss_full = GroupShuffleSplit(n_splits=1, test_size=INNER_VAL_FRAC, random_state=SEED + 500)
        f_tr_idx, f_va_idx = next(gss_full.split(paw_df, groups=groups_arr))
        for rname in ("control_raw", best_challenger):
            rcfg = recipes[rname]
            tr_ds = PetDataset([paw_paths[i] for i in f_tr_idx], y_paw[f_tr_idx], rcfg["normalize"])
            va_ds = PetDataset([paw_paths[i] for i in f_va_idx], y_paw[f_va_idx], rcfg["normalize"])
            ckpt = OUT / "checkpoints" / f"full_dev_{rname}.pt"
            _, finfo = train_model(rcfg["init"], tr_ds, va_ds, SEED + 600, len(TARGETS), ckpt)
            fit_count += 1
            full_dev_fits.append({"recipe": rname, **finfo})

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "exploratory (Pawpularity folds were previously examined; Oxford human labels pending)",
        "device": str(DEVICE),
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "total_fits": fit_count,
        "max_fits_allowed": 12,
        "dev_gate_passed_by": [w[0] for w in gate_winners],
        "app_model_promoted": False,
        "results": results,
        "fits": fit_records,
        "full_dev_fits": full_dev_fits,
    }
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "total_fits": fit_count,
        "dev_gate_passed_by": summary["dev_gate_passed_by"],
        "control_raw": {k: results["control_raw"]["per_label"][k]["ap"] for k in TARGETS} | {"macro_ap": results["control_raw"]["macro_ap"]},
        "norm_only": {k: results["norm_only"]["per_label"][k]["ap"] for k in TARGETS} | {"macro_ap": results["norm_only"]["macro_ap"]},
        "external_blur_pretrain": {k: results["external_blur_pretrain"]["per_label"][k]["ap"] for k in TARGETS} | {"macro_ap": results["external_blur_pretrain"]["macro_ap"]},
    }, indent=2))


if __name__ == "__main__":
    main()
