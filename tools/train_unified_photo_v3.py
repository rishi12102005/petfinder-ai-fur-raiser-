"""Unified 15-output MobileNetV3-Large student (Step 2 of next_level_improvement_plan.md).

Combines:
  - Frozen DINOv2-base + SigLIP2-base-patch16-224 teacher distillation (out-of-fold soft targets
    for Pawpularity, 12 photo flags, and PhotoRisk) + train-only cosine feature-projection loss
    (960-d MobileNetV3-Large -> 1536-d teacher space; discarded at ONNX export).
  - Verified multi-source masked tip supervision from data/processed/verified_photo_tips_v2/:
      * Pawpularity (9,912 images): all 12 flags + Pawpularity score
      * Open Images V7 Dog/Cat (1,864 images): Occlusion + auxiliary Truncated head
      * Kwentar Blur v1 (1,050 images): Blur (TRAINING ONLY; never used for threshold/calibration)
  - Dev PetFinder Adoption Prediction first photos (~12,760 listings, RescuerID-grouped):
      * Cross-fitted PhotoRisk head on the exact same 5 GroupKFold(RescuerID) folds as Model 1.
  - Strictly in-domain Pawpularity-only threshold selection & Blur calibrator (logit + lap_center50).
  - Non-pet-augmented OutOfRange Mahalanobis distance baked into ExportNet (15th output).
  - FP16-storage ONNX export (<= 6.5 MB gate) preserving exact app/src/photo.js contract.

Usage: python tools/train_unified_photo_v3.py --out data/review/unified_v4/no_external [--external] [--smoke]

Photos go through tools/photo_preprocess.py, the same input as the app. The first unified_v3 run used a private
centre crop here instead, so its scores did not describe the app. Folds, groups and pixel baselines come from
data/review/improve4_fp16, so every comparison is paired. Writes only to --out and a shared cache beside it.
Does NOT modify app/models/. tools/gate_photo_arm.py decides on promotion.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import warnings

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
import torch
from torch import nn
from torchvision.models import mobilenet_v3_large
from transformers import AutoModel
from transformers.utils import logging as hf_logging

from photo_preprocess import PHOTO_PREPROCESS_ID, PHOTO_SIZE, lap_center50, load_rgb, photo_input

warnings.filterwarnings("ignore", message="IProgress not found")
hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"
PAW_CSV = DATA_ROOT / "petfinder-pawpularity-score" / "train.csv"
PAW_IMG_DIR = DATA_ROOT / "petfinder-pawpularity-score" / "train"
ADOPT_CSV = DATA_ROOT / "petfinder-adoption-prediction" / "train" / "train.csv"
ADOPT_IMG_DIR = DATA_ROOT / "petfinder-adoption-prediction" / "train_images"
EXT_MANIFEST = DATA_ROOT / "processed" / "verified_photo_tips_v2" / "all_manifest.csv"
BASELINE = DATA_ROOT / "review" / "improve4_fp16"  # folds, groups, profile risk and pixel baselines

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_FOLDS = 5

# Exact output order matching app/models/photo_model.json
FLAG_NAMES = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]
CORE4 = ["Blur", "Occlusion", "Info", "Collage"]
RISK_OUT = 1 + len(FLAG_NAMES)  # index 13
BLUR_OUT = 1 + FLAG_NAMES.index("Blur")  # index 12
OCC_OUT = 1 + FLAG_NAMES.index("Occlusion")  # index 10
INFO_OUT = 1 + FLAG_NAMES.index("Info")  # index 11
COL_OUT = 1 + FLAG_NAMES.index("Collage")  # index 8

TIP_SPECS = [
    ("Eyes", 0, "The pet's eyes are not clearly visible: photograph at eye level, facing the camera."),
    ("Face", 0, "The pet's face is not clearly visible: get a front or three-quarter view."),
    ("Near", 0, "The pet is small in the frame: move closer or crop tighter."),
    ("Occlusion", 1, "Something is blocking part of the pet: clear hands, cages or objects from view."),
    ("Collage", 1, "This looks like a collage: use a single photo."),
    ("Info", 1, "Text or labels cover the photo: upload a clean picture and put details in the description."),
]
BLUR_ADVICE = "The photo looks blurry: retake it in bright light with the camera held steady."

ENCODERS = {
    "facebook/dinov2-base": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "google/siglip2-base-patch16-224": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}

# Hyperparameters
EPOCHS = 12
BATCH = 96
LR = 1.0e-3
REAL_SHARE = 0.30
PHOTO_PENALTY = 3000.0
RISK_PENALTY = 10000.0
COS_WEIGHT = 0.35
TRUNC_WEIGHT = 0.08
KWENTAR_BLUR_WEIGHT = 0.18
OID_OCC_WEIGHT = 0.18
PAW_CORE_WEIGHT = 0.18
PAW_OTHER_TIP_WEIGHT = 0.06
PAW_BLUR_WEIGHT = 0.30
BLUR_POS_WEIGHT = 3.0


def expit(z):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)))


def logit_fn(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def made_up_pictures(n: int = 240, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        kind = i % 5
        if kind == 0:
            img = rng.integers(0, 256, (PHOTO_SIZE, PHOTO_SIZE, 3))
        elif kind == 1:
            g = np.linspace(0, 255, PHOTO_SIZE)
            img = np.stack([np.tile(g, (PHOTO_SIZE, 1)), np.tile(g[:, None], (1, PHOTO_SIZE)), np.full((PHOTO_SIZE, PHOTO_SIZE), rng.integers(0, 256))], 2)
        elif kind == 2:
            img = np.full((PHOTO_SIZE, PHOTO_SIZE, 3), rng.integers(0, 256, 3))
        elif kind == 3:
            img = np.full((PHOTO_SIZE, PHOTO_SIZE, 3), 250)
            for y in range(10, PHOTO_SIZE - 10, 12):
                ends = rng.integers(20, PHOTO_SIZE - 10)
                img[y : y + 5, 10:ends] = rng.integers(0, 60, (5, ends - 10, 1))
        else:
            img = np.full((PHOTO_SIZE, PHOTO_SIZE, 3), 240)
            for _ in range(6):
                y, x = rng.integers(0, PHOTO_SIZE - 40, 2)
                img[y : y + rng.integers(20, 80), x : x + rng.integers(20, 120)] = rng.integers(0, 256, 3)
        out.append(np.ascontiguousarray(img, dtype=np.uint8))
    return np.stack(out)


def encode_images_batch(paths: list[Path], cache_npy: Path, compute_lap: bool = False):
    """Photos as the app sees them, read from disk as needed. Built once, in separate processes."""
    cache_npy = cache_npy.with_name(f"{cache_npy.stem}.{PHOTO_PREPROCESS_ID}.npy")
    wanted = json.dumps([str(p) for p in paths])
    listing = cache_npy.with_suffix(".json")
    if not (cache_npy.exists() and listing.read_text(encoding="utf-8") == wanted):
        cache_npy.unlink(missing_ok=True)
        listing.write_text(wanted, encoding="utf-8")
        subprocess.run([sys.executable, str(ROOT / "tools" / "photo_preprocess.py"), str(listing), str(cache_npy)], check=True)
    imgs = np.load(cache_npy, mmap_mode="r")
    assert len(imgs) == len(paths)
    return imgs, (np.load(cache_npy.with_suffix(".lap.npy")) if compute_lap else None)


@torch.no_grad()
def embed_with_teachers(imgs: np.ndarray, cache_npy: Path) -> np.ndarray:
    cache_npy = cache_npy.with_name(f"{cache_npy.stem}.{PHOTO_PREPROCESS_ID}.npy")
    if cache_npy.exists():
        return np.load(cache_npy)
    parts = []
    for repo, (mean, std) in ENCODERS.items():
        print(f"  embedding {len(imgs)} images with {repo} ...", flush=True)
        net = AutoModel.from_pretrained(repo, local_files_only=True)
        net = getattr(net, "vision_model", net).to(DEVICE).eval()
        m, s = (torch.tensor(v, device=DEVICE).view(1, 3, 1, 1) for v in (mean, std))
        rows = []
        for i in range(0, len(imgs), 128):
            x = torch.from_numpy(np.array(imgs[i : i + 128])).to(DEVICE).permute(0, 3, 1, 2).float() / 255.0
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                out = net(pixel_values=(x - m) / s).pooler_output.float().cpu().numpy()
            rows.append(out)
        e = np.concatenate(rows, axis=0)
        e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
        parts.append(e)
        del net
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    emb = np.hstack(parts).astype(np.float32)
    np.save(cache_npy, emb)
    return emb


def fit_heads(F: np.ndarray, labels: np.ndarray, penalty: float, score: np.ndarray | None = None, ridge: float = 3.0):
    mu, sd = F.mean(0), F.std(0) + 1e-6
    X = torch.tensor((F - mu) / sd, device=DEVICE)
    X1 = torch.cat([X, torch.ones(len(X), 1, device=DEVICE)], 1)
    L2 = penalty * torch.eye(X1.shape[1], device=DEVICE)
    L2[-1, -1] = 0.0
    W = []
    for t in torch.tensor(np.asarray(labels, np.float32), device=DEVICE).T:
        w = torch.zeros(X1.shape[1], device=DEVICE)
        for _ in range(8):
            p = torch.sigmoid(X1 @ w)
            H = (X1 * (p * (1.0 - p) + 1e-6)[:, None]).T @ X1 + L2
            g = X1.T @ (p - t) + L2 @ w
            w = w - torch.linalg.solve(H, g)
        W.append(w)
    W = torch.stack(W, 1)
    gamma = 1.0 / (2.0 * X.shape[1])
    kr, mid = None, 0.0
    if score is not None:
        mid = float(np.mean(score))
        K = torch.exp(-gamma * torch.cdist(X, X) ** 2)
        K.diagonal().add_(ridge)
        kr = torch.linalg.solve(K, torch.tensor((score - mid).astype(np.float32), device=DEVICE))

    def apply(G: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(G), 4000):
            q = torch.tensor((G[i : i + 4000] - mu) / sd, device=DEVICE)
            r = torch.sigmoid(q @ W[:-1] + W[-1])
            if kr is not None:
                s = torch.exp(-gamma * torch.cdist(q, X) ** 2) @ kr + mid
                r = torch.cat([s.clamp(0.01, 1.0)[:, None], r], 1)
            out.append(r.cpu().numpy())
        return np.concatenate(out, axis=0)

    return apply


def cross_label(F, owner, other, penalty, labels, score=None):
    own = None
    for a, b in GroupKFold(4, shuffle=True, random_state=1).split(F, groups=owner):
        p = fit_heads(F[a], labels[a], penalty, None if score is None else score[a])(F[b])
        if own is None:
            own = np.zeros((len(F), p.shape[1]), np.float32)
        own[b] = p
    full_fn = fit_heads(F, labels, penalty, score)
    return own, full_fn(other)


def fit_range(features: np.ndarray, rank: int = 32, shrink: float = 0.05) -> dict:
    mean = features.mean(0).astype(np.float32)
    centered = features - mean
    cov = (centered.T @ centered) / max(1, len(features) - 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = np.maximum(vals[order], 0.0), vecs[:, order]
    top_vals, top_vecs = vals[:rank], vecs[:, :rank]
    rest_var = float(np.mean(vals[rank:])) if rank < len(vals) else float(vals[-1])
    rest_var = max(rest_var, 1e-6)
    base_scale = float(np.mean(vals)) * shrink
    top_scale = (1.0 / np.sqrt(top_vals + base_scale)).astype(np.float32)
    rest = float(1.0 / (rest_var + base_scale))
    return {
        "mean": mean,
        "basis": top_vecs.T.astype(np.float32),
        "scale": top_scale,
        "rest": rest,
    }


def range_distance(features: np.ndarray, r: dict) -> np.ndarray:
    d = features - r["mean"]
    p = d @ r["basis"].T
    far = ((p * r["scale"]) ** 2).sum(1) + ((d ** 2).sum(1) - (p ** 2).sum(1)) * r["rest"]
    return far / features.shape[1]


class UnifiedPhotoNet(nn.Module):
    """Takes N x 224 x 224 x 3 pixels in 0..255; ImageNet normalization baked inside."""

    def __init__(self, teacher_dim: int = 1536):
        super().__init__()
        self.features = mobilenet_v3_large(weights="DEFAULT").features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(960, 1 + RISK_OUT))
        # Train-only heads (discarded at ONNX export)
        self.proj = nn.Linear(960, teacher_dim)
        self.aux_trunc = nn.Linear(960, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def embed(self, pixels: torch.Tensor) -> torch.Tensor:
        x = ((pixels.permute(0, 3, 1, 2) / 255.0 - self.mean) / self.std).contiguous()
        return torch.flatten(self.pool(self.features(x)), 1)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(pixels))


class ExportNet(nn.Module):
    """Browser export wrapper: 14 logits + OutOfRange Mahalanobis distance (output 14)."""

    def __init__(self, net: UnifiedPhotoNet, r: dict):
        super().__init__()
        self.features = net.features
        self.pool = net.pool
        self.head = net.head
        self.register_buffer("mean", net.mean)
        self.register_buffer("std", net.std)
        for key in ("mean", "basis", "scale"):
            self.register_buffer(f"r_{key}", torch.from_numpy(r[key]))
        self.rest = float(r["rest"])

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        x = ((pixels.permute(0, 3, 1, 2) / 255.0 - self.mean) / self.std).contiguous()
        f = torch.flatten(self.pool(self.features(x)), 1)
        d = f - self.r_mean
        p = d @ self.r_basis.T
        far = ((p * self.r_scale) ** 2).sum(1) + ((d ** 2).sum(1) - (p ** 2).sum(1)) * self.rest
        return torch.cat([self.head(f), (far / f.shape[1])[:, None]], 1)


def augment(x: torch.Tensor):
    n = len(x)
    on = (torch.rand(n, device=DEVICE) < 0.5).float()
    zoom = 1.0 - 0.18 * on * torch.rand(n, device=DEVICE)
    theta = torch.zeros(n, 2, 3, device=DEVICE)
    theta[:, 0, 0] = zoom * torch.where(torch.rand(n, device=DEVICE) < 0.5, -1.0, 1.0)
    theta[:, 1, 1] = zoom
    theta[:, :, 2] = (torch.rand(n, 2, device=DEVICE) - 0.5) * 0.16 * on[:, None]
    x = x.permute(0, 3, 1, 2)
    grid = nn.functional.affine_grid(theta, x.shape, align_corners=False)
    x = nn.functional.grid_sample(x, grid, padding_mode="border", align_corners=False)
    x = x * (1.0 + (torch.rand(n, 1, 1, 1, device=DEVICE) - 0.5) * 0.3)
    return x.clamp(0.0, 255.0).permute(0, 2, 3, 1), on


def train_student(
    imgs_list: list[tuple[np.ndarray, np.ndarray]],
    emb_list: list[np.ndarray],
    tgt_list: list[np.ndarray],
    wgt_list: list[np.ndarray],
    trunc_list: list[np.ndarray],
    trunc_w_list: list[np.ndarray],
    seed: int,
    epochs: int | None = None,
    batch: int = BATCH,
    lr: float = LR,
) -> UnifiedPhotoNet:
    epochs = epochs or EPOCHS  # read here, not in the signature, or --smoke would be ignored
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Photos stay on disk: each source is (all its photos, the rows to train on)
    starts = np.cumsum([0] + [len(rows) for _, rows in imgs_list])

    def load(rows):
        x = np.empty((len(rows), PHOTO_SIZE, PHOTO_SIZE, 3), np.uint8)
        for (pixels, own), a, b in zip(imgs_list, starts[:-1], starts[1:]):
            here = np.flatnonzero((rows >= a) & (rows < b))
            for i in here:
                x[i] = pixels[own[rows[i] - a]]
        return torch.from_numpy(x)

    E_all = np.concatenate(emb_list, axis=0).astype(np.float32)
    Y_all = np.concatenate(tgt_list, axis=0).astype(np.float32)
    W_all = np.concatenate(wgt_list, axis=0).astype(np.float32)
    T_all = np.concatenate(trunc_list, axis=0).astype(np.float32)
    TW_all = np.concatenate(trunc_w_list, axis=0).astype(np.float32)

    total = int(starts[-1])
    assert total == len(Y_all) == len(E_all)
    steps = max(1, total // batch)
    net = UnifiedPhotoNet(teacher_dim=E_all.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(
        [
            {"params": net.features.parameters(), "lr": lr},
            {"params": list(net.head.parameters()) + list(net.proj.parameters()) + list(net.aux_trunc.parameters()), "lr": lr * 3.0},
        ],
        weight_decay=2e-2,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, lr * 3.0], total_steps=steps * epochs, pct_start=0.1)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    pos_w = torch.ones(1 + RISK_OUT, device=DEVICE)
    pos_w[BLUR_OUT] = BLUR_POS_WEIGHT

    pool = ThreadPoolExecutor(4)
    for ep in range(epochs):
        net.train()
        order = rng.permutation(total)
        ep_start = time.time()
        batches = [order[k * batch : (k + 1) * batch] for k in range(steps)]
        waiting = deque(pool.submit(load, rows) for rows in batches[:8])  # read ahead
        for k, rows in enumerate(batches):
            x = waiting.popleft().result().to(DEVICE).float()
            if k + 8 < steps:
                waiting.append(pool.submit(load, batches[k + 8]))
            e_t = torch.from_numpy(E_all[rows]).to(DEVICE)
            y = torch.from_numpy(Y_all[rows]).to(DEVICE)
            w = torch.from_numpy(W_all[rows]).to(DEVICE).clone()
            t_tr = torch.from_numpy(T_all[rows]).to(DEVICE)
            tw_tr = torch.from_numpy(TW_all[rows]).to(DEVICE)

            x, zoomed = augment(x)
            w[:, BLUR_OUT] *= 1.0 - zoomed

            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                feat = net.embed(x)
                logits = net.head(feat)
                bce = nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_w, reduction="none")
                loss_main = (bce * w).sum(1).mean()
                # Cosine feature-projection distillation toward frozen DINOv2 + SigLIP2
                p_feat = net.proj(feat)
                loss_cos = (1.0 - nn.functional.cosine_similarity(p_feat, e_t, dim=1)).mean()
                # Auxiliary Truncated head (Open Images V7)
                t_logit = net.aux_trunc(feat).squeeze(1)
                loss_tr = (nn.functional.binary_cross_entropy_with_logits(t_logit, t_tr, reduction="none") * tw_tr).mean()
                loss = loss_main + COS_WEIGHT * loss_cos + TRUNC_WEIGHT * loss_tr

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        if ep == 0:
            print(f"    first of {epochs} epochs: {steps} steps in {time.time()-ep_start:.0f}s", flush=True)
    pool.shutdown()
    return net.eval()


@torch.no_grad()
def infer_logits_and_feats(net: UnifiedPhotoNet, imgs: np.ndarray):
    l_out, f_out = [], []
    for i in range(0, len(imgs), 128):
        x = torch.from_numpy(np.array(imgs[i : i + 128])).to(DEVICE).float()
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            f = net.embed(x)
            lg = net.head(f)
        f_out.append(f.float().cpu().numpy())
        l_out.append(lg.float().cpu().numpy())
    return np.concatenate(l_out, axis=0), np.concatenate(f_out, axis=0)


def convert_weights_to_fp16_storage(src_path: Path, dst_path: Path) -> int:
    model = onnx.load(str(src_path))
    graph = model.graph
    cast_nodes, new_inits, converted = [], [], 0
    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        if init.data_type == TensorProto.FLOAT and arr.size >= 64:
            fp16 = arr.astype(np.float16)
            if np.isfinite(fp16).all():
                f16_name = f"{init.name}__fp16"
                new_inits.append(numpy_helper.from_array(fp16, name=f16_name))
                cast_nodes.append(
                    helper.make_node("Cast", inputs=[f16_name], outputs=[init.name], to=TensorProto.FLOAT, name=f"deq__{init.name}")
                )
                converted += 1
                continue
        new_inits.append(init)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    existing = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes + existing)
    onnx.checker.check_model(model)
    onnx.save(model, str(dst_path))
    return converted


TIP_SELECT_FLOOR = 0.82  # cut-offs aim a little above the 0.80 that the other folds must confirm


def select_threshold(y: np.ndarray, p: np.ndarray, floor: float = TIP_SELECT_FLOOR) -> float | None:
    """The cut-off with the most recall at or above the precision floor, or None."""
    prec, rec, th = precision_recall_curve(y, p)
    valid = np.where(prec[:-1] >= floor)[0]
    return float(th[valid[int(np.argmax(rec[valid]))]]) if len(valid) else None


def cross_fitted_flags(y: np.ndarray, p: np.ndarray, folds) -> np.ndarray:
    """Warnings for each fold, with the cut-off chosen on the other folds only."""
    out = np.zeros(len(y), dtype=bool)
    for tr, va in folds:
        cut = select_threshold(y[tr], p[tr])
        out[va] = False if cut is None else p[va] >= cut
    return out


def main():
    global EPOCHS
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--external", action="store_true", help="also train on the Open Images and Kwentar tip photos")
    parser.add_argument("--smoke", action="store_true", help="one epoch on a slice of the photos: checks the code only")
    parser.add_argument("--splits", type=Path, help="fold file from tools/confirm_splits.py: score these folds only, no final fit")
    parser.add_argument("--gpu-share", type=float, default=0.42, help="largest share of GPU memory to use")
    args = parser.parse_args()
    OUT_DIR = (ROOT / args.out).resolve()
    CACHE_DIR, MODELS_DIR = OUT_DIR.parent / "cache", OUT_DIR / "models"
    splits = dict(np.load(ROOT / args.splits)) if args.splits else None
    if splits:
        CACHE_DIR = DATA_ROOT / "review" / "unified_v4" / "cache"  # same photos and encoders
    if args.smoke:
        EPOCHS = 1
    t0 = time.time()
    if DEVICE == "cuda":
        # Without a cap, cached blocks spill into slow shared memory when another program uses the GPU
        torch.cuda.set_per_process_memory_fraction(args.gpu_share)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Unified photo student | Device: {DEVICE} ===", flush=True)

    # 1. Load metadata & exact dev adoption split (matching Model 1 / improve4)
    paw_df = pd.read_csv(PAW_CSV)
    flags = paw_df[FLAG_NAMES].values.astype(np.float32)
    y_paw = paw_df["Pawpularity"].values.astype(np.float32)

    # The baseline's folds and near-duplicate groups, so scores are paired photo by photo
    if splits:
        rows = [np.flatnonzero(splits["paw_fold"] == i) for i in range(N_FOLDS)]
        base_splits = [{"idx": idx, "groups": splits["paw_groups"][idx]} for idx in rows]
    else:
        base_splits = [dict(np.load(BASELINE / f"split_{i}.npz")) for i in range(N_FOLDS)]
    paw_groups = np.zeros(len(paw_df), dtype=np.int64)
    for part in base_splits:
        paw_groups[part["idx"]] = part["groups"]

    adopt_all = pd.read_csv(ADOPT_CSV)
    dev_rows, _ = next(GroupShuffleSplit(1, test_size=0.15, random_state=20270228).split(adopt_all, groups=adopt_all["RescuerID"]))
    adopt_df = adopt_all.iloc[dev_rows].reset_index(drop=True)
    y_adopt = (adopt_df["AdoptionSpeed"] >= 3).astype(int).values
    adopt_groups = adopt_df["RescuerID"].astype(str).values

    # Find first photo for each dev adoption listing
    adopt_paths, adopt_row_idx = [], []
    for i, pet_id in enumerate(adopt_df["PetID"].astype(str)):
        p = ADOPT_IMG_DIR / f"{pet_id}-1.jpg"
        if p.exists():
            adopt_paths.append(p)
            adopt_row_idx.append(i)
    adopt_row_idx = np.array(adopt_row_idx, dtype=np.int64)
    print(f"Pawpularity: {len(paw_df)} | Dev adoption listings: {len(adopt_df)} (with first photo: {len(adopt_paths)})", flush=True)
    assert len(adopt_paths) > 10000, f"Expected >10000 adoption first photos, found {len(adopt_paths)} in {ADOPT_IMG_DIR}"

    # External verified tip rows (Open Images V7 + Kwentar Blur)
    ext_all = pd.read_csv(EXT_MANIFEST)
    ext_df = ext_all[ext_all["source"].isin(["open_images_v7", "kwentar_blur_v1"])].reset_index(drop=True)
    if not args.external:
        ext_df = ext_df.iloc[:0]
    ext_paths = [ROOT / p for p in ext_df["image_path"]]
    ext_src = ext_df["source"].values
    print(f"External verified rows: {len(ext_df)} ({dict(ext_df['source'].value_counts())})", flush=True)

    # 2. Decode & cache 224x224 uint8 arrays + lap_center50 for Pawpularity
    print("Step A: Caching 224x224 images ...", flush=True)
    paw_paths = [PAW_IMG_DIR / f"{i}.jpg" for i in paw_df["Id"].astype(str)]
    X_paw, lap_paw = encode_images_batch(paw_paths, CACHE_DIR / "paw_224.npy", compute_lap=True)
    X_adopt, _ = encode_images_batch(adopt_paths, CACHE_DIR / "adopt_first_224.npy", compute_lap=False)
    X_ext, _ = encode_images_batch(ext_paths, CACHE_DIR / "ext_224.npy", compute_lap=False) if args.external else (np.empty((0, PHOTO_SIZE, PHOTO_SIZE, 3), np.uint8), None)

    # 3. Extract & cache frozen DINOv2 + SigLIP2 teacher embeddings
    print("Step B: Caching DINOv2 + SigLIP2 embeddings ...", flush=True)
    E_paw = embed_with_teachers(X_paw, CACHE_DIR / "emb_paw.npy")
    E_adopt = embed_with_teachers(X_adopt, CACHE_DIR / "emb_adopt.npy")
    E_ext = embed_with_teachers(X_ext, CACHE_DIR / "emb_ext.npy") if args.external else np.empty((0, E_paw.shape[1]), np.float32)
    print(f"Embeddings ready: paw={E_paw.shape} adopt={E_adopt.shape} ext={E_ext.shape} ({time.time()-t0:.1f}s)", flush=True)

    # Look-alike filter: drop adoption photos nearly identical to Pawpularity
    def _thumbs(arr):
        t = arr[:, ::14, ::14].mean(axis=3).reshape(len(arr), -1).astype(np.float32)
        t -= t.mean(axis=1, keepdims=True)
        return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-6)

    paw_th = _thumbs(X_paw)
    unlike_paw = np.concatenate([(_thumbs(X_adopt[i : i + 2000]) @ paw_th.T).max(axis=1) <= 0.90 for i in range(0, len(X_adopt), 2000)])
    print(f"Adoption unlike_paw kept: {unlike_paw.sum()}/{len(X_adopt)}", flush=True)

    # Prepare base weights
    paw_w_row = np.full(1 + RISK_OUT, PAW_OTHER_TIP_WEIGHT, dtype=np.float32)
    paw_w_row[0] = 1.0
    paw_w_row[RISK_OUT] = 1.0
    for c_idx in (OCC_OUT, INFO_OUT, COL_OUT):
        paw_w_row[c_idx] = PAW_CORE_WEIGHT
    paw_w_row[BLUR_OUT] = PAW_BLUR_WEIGHT

    adopt_w_row = np.full(1 + RISK_OUT, 0.02, dtype=np.float32)
    adopt_w_row[0] = 0.25
    adopt_w_row[BLUR_OUT] = 0.0
    adopt_w_row[RISK_OUT] = 1.0

    # External targets & masks (STRICT masking: zero penalty on unverified labels!)
    ext_y_base = np.zeros((len(ext_df), 1 + RISK_OUT), dtype=np.float32)
    ext_w_base = np.zeros((len(ext_df), 1 + RISK_OUT), dtype=np.float32)
    ext_trunc = np.zeros(len(ext_df), dtype=np.float32)
    ext_trunc_w = np.zeros(len(ext_df), dtype=np.float32)
    for i in range(len(ext_df)):
        if ext_src[i] == "kwentar_blur_v1" and pd.notna(ext_df.loc[i, "Blur"]):
            ext_y_base[i, BLUR_OUT] = float(ext_df.loc[i, "Blur"])
            ext_w_base[i, BLUR_OUT] = KWENTAR_BLUR_WEIGHT
        elif ext_src[i] == "open_images_v7":
            if pd.notna(ext_df.loc[i, "Occlusion"]):
                ext_y_base[i, OCC_OUT] = float(ext_df.loc[i, "Occlusion"])
                ext_w_base[i, OCC_OUT] = OID_OCC_WEIGHT
            if pd.notna(ext_df.loc[i, "Truncated"]):
                ext_trunc[i] = float(ext_df.loc[i, "Truncated"])
                ext_trunc_w[i] = 1.0

    NOT_PETS = made_up_pictures()

    # 4. 5-Fold Grouped CV
    every = np.arange(len(paw_df))
    paw_folds = [(np.setdiff1d(every, part["idx"]), part["idx"]) for part in base_splits]
    assert np.array_equal(np.sort(np.concatenate([v for _, v in paw_folds])), every)
    adopt_folds = list(GroupKFold(n_splits=N_FOLDS).split(adopt_df, y_adopt, adopt_groups))
    if splits:
        assert np.array_equal(splits["pet_id"], adopt_df["PetID"].astype(str).to_numpy(str))
        adopt_folds = [(np.flatnonzero(splits["adopt_fold"] != i), np.flatnonzero(splits["adopt_fold"] == i)) for i in range(N_FOLDS)]

    oof_paw_logits = np.zeros((len(paw_df), 1 + RISK_OUT), dtype=np.float32)
    oof_teacher_score = np.zeros(len(paw_df), dtype=np.float32)
    photo_shift = np.zeros(len(adopt_df), dtype=np.float32)
    pet_dist_all, other_dist_all = [], []

    for fold, ((tr_p, va_p), (tr_a, va_a)) in enumerate(zip(paw_folds, adopt_folds)):
        ft0 = time.time()
        assert not (set(paw_groups[tr_p]) & set(paw_groups[va_p]))
        assert not (set(adopt_groups[tr_a]) & set(adopt_groups[va_a]))

        # Teacher OOF score on Pawpularity
        t_head = fit_heads(E_paw[tr_p], flags[tr_p], PHOTO_PENALTY, y_paw[tr_p] / 100.0)
        oof_teacher_score[va_p] = 100.0 * t_head(E_paw[va_p])[:, 0]

        tr_ad_photo_idx = np.flatnonzero(np.isin(adopt_row_idx, tr_a) & unlike_paw)
        va_ad_photo_idx = np.flatnonzero(np.isin(adopt_row_idx, va_a))
        if args.smoke:
            tr_p, tr_ad_photo_idx = tr_p[::8], tr_ad_photo_idx[::8]
        stayed = y_adopt[adopt_row_idx[tr_ad_photo_idx]].astype(np.float32)[:, None]

        # Cross-fitted teacher labels
        own_paw, other_ad = cross_label(E_paw[tr_p], paw_groups[tr_p], E_adopt[tr_ad_photo_idx], PHOTO_PENALTY, flags[tr_p], score=y_paw[tr_p] / 100.0)
        own_risk, other_risk_paw = cross_label(E_adopt[tr_ad_photo_idx], adopt_groups[adopt_row_idx[tr_ad_photo_idx]], E_paw[tr_p], RISK_PENALTY, stayed)

        paw_pop = REAL_SHARE * (y_paw[tr_p, None] / 100.0) + (1.0 - REAL_SHARE) * own_paw[:, :1]
        paw_y = np.hstack([paw_pop, flags[tr_p], other_risk_paw]).astype(np.float32)
        ad_risk = REAL_SHARE * stayed + (1.0 - REAL_SHARE) * own_risk
        ad_y = np.hstack([other_ad, ad_risk]).astype(np.float32)

        torch.cuda.empty_cache()
        labelled = time.time()
        net = train_student(
            imgs_list=[(X_paw, tr_p), (X_adopt, tr_ad_photo_idx), (X_ext, np.arange(len(X_ext)))],
            emb_list=[E_paw[tr_p], E_adopt[tr_ad_photo_idx], E_ext],
            tgt_list=[paw_y, ad_y, ext_y_base],
            wgt_list=[
                np.repeat(paw_w_row[None, :], len(tr_p), axis=0),
                np.repeat(adopt_w_row[None, :], len(tr_ad_photo_idx), axis=0),
                ext_w_base,
            ],
            trunc_list=[np.zeros(len(tr_p), np.float32), np.zeros(len(tr_ad_photo_idx), np.float32), ext_trunc],
            trunc_w_list=[np.zeros(len(tr_p), np.float32), np.zeros(len(tr_ad_photo_idx), np.float32), ext_trunc_w],
            seed=SEED + (100 if splits else 0) + fold,
        )

        trained = time.time()
        torch.cuda.empty_cache()
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()
                    if not k.startswith("proj.")}, OUT_DIR / f"fold_{fold}.pt")

        # Validation inference
        va_p_lg, va_p_ft = infer_logits_and_feats(net, X_paw[va_p])
        oof_paw_logits[va_p] = va_p_lg

        tr_ad_all_first = np.flatnonzero(np.isin(adopt_row_idx, tr_a))
        tr_ad_lg, tr_ad_ft = infer_logits_and_feats(net, X_adopt[tr_ad_all_first])
        centre = float(tr_ad_lg[:, RISK_OUT].mean())

        va_ad_lg, va_ad_ft = infer_logits_and_feats(net, X_adopt[va_ad_photo_idx])
        photo_shift[adopt_row_idx[va_ad_photo_idx]] = va_ad_lg[:, RISK_OUT] - centre

        _, tr_p_ft = infer_logits_and_feats(net, X_paw[tr_p])
        rng_model = fit_range(np.concatenate([tr_p_ft, tr_ad_ft], axis=0))
        pet_dist_all.append(range_distance(np.concatenate([va_p_ft, va_ad_ft], axis=0), rng_model))
        _, np_ft = infer_logits_and_feats(net, NOT_PETS)
        other_dist_all.append(range_distance(np_ft, rng_model))

        fold_rmse = float(root_mean_squared_error(y_paw[va_p], np.clip(expit(va_p_lg[:, 0]) * 100.0, 1, 100)))
        print(f"  Fold {fold+1}/{N_FOLDS} trained on {len(tr_p)}+{len(tr_ad_photo_idx)} photos, done in {time.time()-ft0:.0f}s "
              f"(teachers {labelled-ft0:.0f}, training {trained-labelled:.0f}, scoring {time.time()-trained:.0f}) | RMSE={fold_rmse:.4f}", flush=True)

    # 5. Aggregate honest OOF metrics
    oof_probs = expit(oof_paw_logits)
    if splits:  # tools/gate_photo_pair.py scores every arm with the same code
        for i, part in enumerate(base_splits):
            np.savez(OUT_DIR / f"split_{i}.npz", **part, pred=oof_probs[part["idx"]][:, :RISK_OUT], lap=lap_paw[part["idx"]])
        if not args.smoke:
            np.savez(OUT_DIR / "photo_risk.npz", shift=photo_shift)
        print(f"Saved five scored folds in {OUT_DIR.name} ({time.time()-t0:.0f}s)", flush=True)
        return
    score_oof = np.clip(oof_probs[:, 0] * 100.0, 1.0, 100.0)
    paw_rmse = float(root_mean_squared_error(y_paw, score_oof))
    paw_spearman = float(spearmanr(y_paw, score_oof).statistic)
    teacher_rmse = float(root_mean_squared_error(y_paw, oof_teacher_score))
    teacher_spearman = float(spearmanr(y_paw, oof_teacher_score).statistic)

    # Cross-fitted PhotoRisk AUC (using improve4 Model 1 OOF profile risk for apples-to-apples comparison)
    imp4_risk = np.load(BASELINE / "risk_oof.npz")["LightGBM + Text Blend"]
    profile_logit = logit_fn(imp4_risk)
    with_photo_oof = np.zeros(len(adopt_df), dtype=np.float64)
    low, high = np.percentile(photo_shift[photo_shift != 0], [1, 99])
    clipped_shift = np.clip(photo_shift, low, high)
    for tr_a, va_a in adopt_folds:
        clf = LogisticRegression(C=1.0, max_iter=500).fit(
            np.column_stack([profile_logit[tr_a], clipped_shift[tr_a]]), y_adopt[tr_a]
        )
        with_photo_oof[va_a] = clf.predict_proba(np.column_stack([profile_logit[va_a], clipped_shift[va_a]]))[:, 1]
    profile_auc = float(roc_auc_score(y_adopt, imp4_risk))
    photo_risk_auc = float(roc_auc_score(y_adopt, with_photo_oof))

    # In-domain Pawpularity-only AP & thresholds (zero Kwentar contamination!)
    tip_metrics = {}
    core4_aps = []
    tips_export = []
    for label, bad, advice in TIP_SPECS:
        j = 1 + FLAG_NAMES.index(label)
        y_bin = flags[:, FLAG_NAMES.index(label)].astype(int)
        p_raw = oof_probs[:, j]
        y_bad = y_bin if bad == 1 else (1 - y_bin)
        p_bad = p_raw if bad == 1 else (1.0 - p_raw)
        ap = float(average_precision_score(y_bad, p_bad))
        if label in CORE4:
            core4_aps.append(ap)
        flagged = cross_fitted_flags(y_bad, p_bad, paw_folds)
        prec, rec = float(y_bad[flagged].mean()) if flagged.any() else 0.0, float(flagged[y_bad == 1].mean())
        thr = select_threshold(y_bad, p_bad)
        shown = thr is not None and prec >= 0.80
        tip_metrics[label] = {"ap": ap, "threshold": thr, "precision": prec, "recall": rec, "shown": shown}
        if shown:
            tips_export.append({"index": j, "label": label, "bad": bad, "threshold": thr, "precision": prec, "advice": advice})

    # Blur AP + calibrated (logit + lap_center50) strictly on Pawpularity OOF
    y_blur = flags[:, FLAG_NAMES.index("Blur")].astype(int)
    p_blur_raw = oof_probs[:, BLUR_OUT]
    blur_raw_ap = float(average_precision_score(y_blur, p_blur_raw))
    core4_aps.append(blur_raw_ap)
    core4_macro_ap = float(np.mean(core4_aps))

    blur_cal_oof = np.zeros(len(y_blur), dtype=np.float64)
    l_blur = oof_paw_logits[:, BLUR_OUT].astype(np.float64)
    for tr_p, va_p in paw_folds:
        bc = LogisticRegression(C=1.0, max_iter=500).fit(np.column_stack([l_blur[tr_p], lap_paw[tr_p]]), y_blur[tr_p])
        blur_cal_oof[va_p] = bc.predict_proba(np.column_stack([l_blur[va_p], lap_paw[va_p]]))[:, 1]
    blur_cal_ap = float(average_precision_score(y_blur, blur_cal_oof))
    bc_full = LogisticRegression(C=1.0, max_iter=500).fit(np.column_stack([l_blur, lap_paw]), y_blur)
    blur_flagged = cross_fitted_flags(y_blur, blur_cal_oof, paw_folds)
    b_prec = float(y_blur[blur_flagged].mean()) if blur_flagged.any() else 0.0
    b_rec = float(blur_flagged[y_blur == 1].mean())
    b_thr = select_threshold(y_blur, blur_cal_oof)
    b_shown = b_thr is not None and b_prec >= 0.80
    tip_metrics["Blur"] = {"ap": blur_cal_ap, "threshold": b_thr, "precision": b_prec, "recall": b_rec, "shown": b_shown}

    pet_d = np.concatenate(pet_dist_all)
    oth_d = np.concatenate(other_dist_all)
    oor_thr = float(np.percentile(pet_d, 99))
    oor_pet_rej = float((pet_d > oor_thr).mean())
    oor_nonpet_rej = float((oth_d > oor_thr).mean())

    # 6. Full-data final fit & FP16-storage ONNX export
    print("Step C: Training full-data final model for ONNX export ...", flush=True)
    ad_unlike = np.flatnonzero(unlike_paw)[:: 8 if args.smoke else 1]
    stayed_full = y_adopt[adopt_row_idx[ad_unlike]].astype(np.float32)[:, None]
    own_paw_f, other_ad_f = cross_label(E_paw, paw_groups, E_adopt[ad_unlike], PHOTO_PENALTY, flags, score=y_paw / 100.0)
    own_risk_f, other_risk_paw_f = cross_label(E_adopt[ad_unlike], adopt_groups[adopt_row_idx[ad_unlike]], E_paw, RISK_PENALTY, stayed_full)
    paw_y_f = np.hstack([REAL_SHARE * (y_paw[:, None] / 100.0) + (1.0 - REAL_SHARE) * own_paw_f[:, :1], flags, other_risk_paw_f]).astype(np.float32)
    ad_y_f = np.hstack([other_ad_f, REAL_SHARE * stayed_full + (1.0 - REAL_SHARE) * own_risk_f]).astype(np.float32)

    final_net = train_student(
        imgs_list=[(X_paw, np.arange(len(X_paw))), (X_adopt, ad_unlike), (X_ext, np.arange(len(X_ext)))],
        emb_list=[E_paw, E_adopt[ad_unlike], E_ext],
        tgt_list=[paw_y_f, ad_y_f, ext_y_base],
        wgt_list=[
            np.repeat(paw_w_row[None, :], len(X_paw), axis=0),
            np.repeat(adopt_w_row[None, :], len(ad_unlike), axis=0),
            ext_w_base,
        ],
        trunc_list=[np.zeros(len(X_paw), np.float32), np.zeros(len(ad_unlike), np.float32), ext_trunc],
        trunc_w_list=[np.zeros(len(X_paw), np.float32), np.zeros(len(ad_unlike), np.float32), ext_trunc_w],
        seed=SEED,
    )
    ad_lg_f, ad_ft_f = infer_logits_and_feats(final_net, X_adopt)
    _, paw_ft_f = infer_logits_and_feats(final_net, X_paw)
    final_centre = float(ad_lg_f[:, RISK_OUT].mean())
    final_range = fit_range(np.concatenate([paw_ft_f, ad_ft_f], axis=0))

    rh_full = LogisticRegression(C=1.0, max_iter=500).fit(np.column_stack([profile_logit, clipped_shift]), y_adopt)
    risk_head = {
        "index": RISK_OUT,
        "low": float(low),
        "high": float(high),
        "intercept": float(rh_full.intercept_[0]),
        "coef_profile": float(rh_full.coef_[0, 0]),
        "coef_photo": float(rh_full.coef_[0, 1]),
        "centre": final_centre,
    }
    blur_cal = {
        "index": BLUR_OUT,
        "intercept": float(bc_full.intercept_[0]),
        "coef_logit": float(bc_full.coef_[0, 0]),
        "coef_lap": float(bc_full.coef_[0, 1]),
        "threshold": b_thr,
        "precision": b_prec,
        "advice": BLUR_ADVICE,
    }

    export_net = ExportNet(final_net.cpu(), final_range).eval()
    onnx_fp32 = MODELS_DIR / "photo_model_fp32.onnx"
    onnx_fp16 = MODELS_DIR / "photo_model.onnx"
    sample = torch.from_numpy(np.array(X_paw[:1])).float()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(export_net, sample, onnx_fp32, input_names=["pixels"], output_names=["logits"], opset_version=17, dynamo=False)
    converted = convert_weights_to_fp16_storage(onnx_fp32, onnx_fp16)

    # Check FP32 vs FP16 parity on 16 Pawpularity images
    s32 = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
    s16 = ort.InferenceSession(str(onnx_fp16), providers=["CPUExecutionProvider"])
    test_x = X_paw[:16].astype(np.float32)
    out32 = np.vstack([s32.run(None, {"pixels": test_x[i : i + 1]})[0] for i in range(16)])
    out16 = np.vstack([s16.run(None, {"pixels": test_x[i : i + 1]})[0] for i in range(16)])
    max_score_gap = float(np.max(np.abs(np.clip(expit(out16[:, 0]) * 100, 1, 100) - np.clip(expit(out32[:, 0]) * 100, 1, 100))))
    fp16_bytes = onnx_fp16.stat().st_size
    fp16_gz = len(gzip.compress(onnx_fp16.read_bytes(), compresslevel=9, mtime=0))

    meta = {
        "size": PHOTO_SIZE,
        "preprocess": PHOTO_PREPROCESS_ID,
        "outputs": ["Pawpularity", *FLAG_NAMES, "PhotoRisk", "OutOfRange"],
        "out_of_range": {"index": RISK_OUT + 1, "threshold": oor_thr},
        "tips": tips_export,
        **({"blur_calibrator": blur_cal} if b_shown else {}),
        "risk_head": risk_head,
    }
    (MODELS_DIR / "photo_model.json").write_text(json.dumps(meta), encoding="utf-8")

    report = {
        "preprocess": PHOTO_PREPROCESS_ID,
        "external_photos": len(ext_df),
        "smoke": args.smoke,
        "elapsed_seconds": round(time.time() - t0, 1),
        "device": DEVICE,
        "pawpularity": {
            "rmse": paw_rmse,
            "spearman": paw_spearman,
            "teacher_rmse": teacher_rmse,
            "teacher_spearman": teacher_spearman,
        },
        "photo_risk": {
            "profile_auc": profile_auc,
            "with_photo_auc": photo_risk_auc,
            "delta_auc": photo_risk_auc - profile_auc,
        },
        "in_domain_tips_pawpularity_oof": {
            "core4_macro_ap": core4_macro_ap,
            "tips": tip_metrics,
            "blur_raw_ap": blur_raw_ap,
            "blur_calibrated_ap": blur_cal_ap,
        },
        "out_of_range": {
            "threshold": oor_thr,
            "held_out_pet_rejected": oor_pet_rej,
            "non_pet_rejected": oor_nonpet_rej,
        },
        "onnx": {
            "fp32_bytes": onnx_fp32.stat().st_size,
            "fp16_bytes": fp16_bytes,
            "fp16_gzip_bytes": fp16_gz,
            "fp16_initializers_converted": converted,
            "fp32_vs_fp16_max_score_gap": max_score_gap,
            "fp16_sha256": hashlib.sha256(onnx_fp16.read_bytes()).hexdigest(),
        },
    }
    np.savez(OUT_DIR / "oof_predictions.npz", logits=oof_paw_logits, probs=oof_probs, blur_cal=blur_cal_oof, lap=lap_paw, y_paw=y_paw)
    for i, part in enumerate(base_splits):  # same layout as a notebook run, so tools/verify_run.py can read it
        idx = part["idx"]
        np.savez(OUT_DIR / f"split_{i}.npz", **{**part, "pred": oof_probs[idx][:, :RISK_OUT], "lap": lap_paw[idx]})
    for name in ("risk_oof.npz", "parity_reference.json", "models/adoption_risk_model.json", "models/labels.json"):
        shutil.copyfile(BASELINE / name, OUT_DIR / name)
    np.savez(OUT_DIR / "photo_risk.npz", profile=imp4_risk, shift=photo_shift, with_photo=with_photo_oof)
    (OUT_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== PHOTO ARM SUMMARY ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
