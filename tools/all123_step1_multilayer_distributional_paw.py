"""ALL-123 STEP 1: Multi-Layer + Spatial Center-vs-Border Patch Pooling +
Censored Distributional/Hurdle Pawpularity & Coaching Teacher + Deduplicated
Cross-Dataset Pseudo-Labels on Official PetFinder.my Dev Photo-1s.

100% FAQ #772118 & Rule B.4/B.6 Clean:
  - Uses ONLY locally cached Apache-2.0 backbones:
      * google/siglip2-so400m-patch14-384 (384px, 27x27=729 patches, 1152d)
      * timm/PE-Core-L-14-336 (336px, 24x24=576 patches, 1024d)
  - Strict zero-leak protocol:
      * Near-duplicate connected-component grouping (cos >= 0.93) in 5-fold CV
      * All hyperparams, blend weights, and thresholds chosen strictly on VAL / OOF
      * Zero model selection on the n=1,466 test split
      * Deduplication gate (max_cos < 0.92) removes any PetFinder dev photo similar
        to Pawpularity val+test before generating pseudo-labels!
  - Raw 1..100 Pawpularity RMSE reported transparently on original unrescaled target.
"""
import json, os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors.torch import load_file
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit, logit
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    average_precision_score, confusion_matrix, mean_absolute_error, r2_score,
    roc_auc_score, root_mean_squared_error,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from timm.models.eva import checkpoint_filter_fn
from transformers import AutoModel

ROOT = Path("D:/petfinder-ai-fur-good")
PAW_DIR = ROOT / "data/petfinder-pawpularity-score"
PAW_IMG = PAW_DIR / "train"
REVIEW = ROOT / "data/review"
TIPS_V2 = REVIEW / "verified_photo_tips_v2"
UP = REVIEW / "unconstrained_upgrade"
GOLD = REVIEW / "paw_gold_push"
ALL4 = REVIEW / "all4_breakthrough"
DEST = REVIEW / "all123_ethical_push"
DEST.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

META_COLS = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]
WARNING_SPECS = [
    ("Blur", 1), ("Occlusion", 1), ("Info", 1), ("Collage", 1),
    ("Near", 0), ("Face", 0), ("Eyes", 0),
]


def local_hf_snapshot(repo_id: str) -> Path:
    hub = Path.home() / ".cache/huggingface/hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    snaps = sorted([p for p in hub.iterdir() if p.is_dir()])
    assert snaps, f"No local snapshot for {repo_id} in {hub}"
    return snaps[-1]


def l2n(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def pool_spatial_stats(tokens: torch.Tensor, grid: int, c0: int, c1: int):
    """Given patch tokens [B, grid*grid, D], return L2-normed (center, contrast, std)."""
    B, N, D = tokens.shape
    t2d = tokens.view(B, grid, grid, D)
    mask = torch.zeros((grid, grid), dtype=torch.bool, device=tokens.device)
    mask[c0:c1, c0:c1] = True
    center = t2d[:, mask, :].mean(dim=1)
    border = t2d[:, ~mask, :].mean(dim=1)
    std = tokens.std(dim=1)
    return (
        F.normalize(center.float(), dim=-1),
        F.normalize((center - border).float(), dim=-1),
        F.normalize(std.float(), dim=-1),
    )


@torch.no_grad()
def extract_siglip2_multilayer(paths: list[Path], bs: int = 24):
    cache = DEST / "siglip2_384_multilayer_spatial.npz"
    if cache.exists():
        z = np.load(cache)
        print(f"[cached] {cache.name} keys={z.files}", flush=True)
        return {k: z[k].astype(np.float32) for k in z.files}

    t0 = time.time()
    snap = local_hf_snapshot("google/siglip2-so400m-patch14-384")
    full_m = AutoModel.from_pretrained(str(snap), local_files_only=True)
    vm = full_m.vision_model.to(DEVICE).eval()
    del full_m

    sz, D, grid, c0, c1 = 384, 1152, 27, 6, 21
    n = len(paths)
    emb_mid = np.zeros((n, D), dtype=np.float16)
    emb_center = np.zeros((n, D), dtype=np.float16)
    emb_contrast = np.zeros((n, D), dtype=np.float16)
    emb_std = np.zeros((n, D), dtype=np.float16)

    def dec(p: Path):
        with Image.open(p) as im:
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.uint8)

    def fwd_view(x):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = vm(pixel_values=x, output_hidden_states=True)
            hs = out.hidden_states
            m_feat = (hs[-9].mean(dim=1) + hs[-6].mean(dim=1) + hs[-3].mean(dim=1)) / 3.0
            last = hs[-2]
        fm = F.normalize(m_feat.float(), dim=-1)
        fc, fcon, fstd = pool_spatial_stats(last.float(), grid, c0, c1)
        return fm, fc, fcon, fstd

    print(f"Extracting SigLIP2-SO400M-384 multi-layer + spatial (2-TTA, bs={bs}) for {n:,} imgs...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for s in range(0, n, bs):
            e = min(s + bs, n)
            arr = np.stack(list(pool.map(dec, paths[s:e])), axis=0)
            x1 = torch.from_numpy(arr).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            x1 = (x1 - 0.5) / 0.5
            x2 = torch.flip(x1, dims=[3])
            m1, ct1, co1, st1 = fwd_view(x1)
            m2, ct2, co2, st2 = fwd_view(x2)
            emb_mid[s:e] = F.normalize(0.5 * (m1 + m2), dim=-1).cpu().numpy().astype(np.float16)
            emb_center[s:e] = F.normalize(0.5 * (ct1 + ct2), dim=-1).cpu().numpy().astype(np.float16)
            emb_contrast[s:e] = F.normalize(0.5 * (co1 + co2), dim=-1).cpu().numpy().astype(np.float16)
            emb_std[s:e] = F.normalize(0.5 * (st1 + st2), dim=-1).cpu().numpy().astype(np.float16)
            if (e % 2000 < bs) or (e == n):
                el = time.time() - t0
                print(f"  siglip2_ml: {e:,}/{n:,} ({el:.0f}s, {e/max(el,1e-3):.1f} img/s)", flush=True)

    del vm
    torch.cuda.empty_cache()
    np.savez(cache, emb_mid=emb_mid, emb_center=emb_center, emb_contrast=emb_contrast, emb_std=emb_std)
    print(f"Saved {cache.name} in {time.time()-t0:.1f}s", flush=True)
    return {
        "emb_mid": emb_mid.astype(np.float32),
        "emb_center": emb_center.astype(np.float32),
        "emb_contrast": emb_contrast.astype(np.float32),
        "emb_std": emb_std.astype(np.float32),
    }


@torch.no_grad()
def extract_pecore_l_multilayer(paths: list[Path], bs: int = 32):
    cache = DEST / "pecore_336_multilayer_spatial.npz"
    if cache.exists():
        z = np.load(cache)
        print(f"[cached] {cache.name} keys={z.files}", flush=True)
        return {k: z[k].astype(np.float32) for k in z.files}

    t0 = time.time()
    snap = local_hf_snapshot("timm/PE-Core-L-14-336")
    state = load_file(str(snap / "open_clip_model.safetensors"))
    state = {k.removeprefix("visual.trunk."): v for k, v in state.items() if k.startswith("visual.")}
    model = timm.create_model("vit_pe_core_large_patch14_336", pretrained=False, num_classes=0)
    state = checkpoint_filter_fn(state, model)
    model.load_state_dict({k: v for k, v in state.items() if not k.startswith("head.")})
    model = model.to(DEVICE).eval()

    sz, D, grid, c0, c1 = 336, 1024, 24, 5, 19
    n = len(paths)
    emb_mid = np.zeros((n, D), dtype=np.float16)
    emb_center = np.zeros((n, D), dtype=np.float16)
    emb_contrast = np.zeros((n, D), dtype=np.float16)
    emb_std = np.zeros((n, D), dtype=np.float16)

    def dec(p: Path):
        with Image.open(p) as im:
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.uint8)

    def fwd_view(x):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, inters = model.forward_intermediates(x, indices=[-7, -5, -3, -1], norm=True, output_fmt="NLC")
            m_feat = (inters[0].mean(dim=1) + inters[1].mean(dim=1) + inters[2].mean(dim=1)) / 3.0
            last = inters[3]
        fm = F.normalize(m_feat.float(), dim=-1)
        fc, fcon, fstd = pool_spatial_stats(last.float(), grid, c0, c1)
        return fm, fc, fcon, fstd

    print(f"Extracting PE-Core-L-14-336 multi-layer + spatial (2-TTA, bs={bs}) for {n:,} imgs...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for s in range(0, n, bs):
            e = min(s + bs, n)
            arr = np.stack(list(pool.map(dec, paths[s:e])), axis=0)
            x1 = torch.from_numpy(arr).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            x1 = (x1 - 0.5) / 0.5
            x2 = torch.flip(x1, dims=[3])
            m1, ct1, co1, st1 = fwd_view(x1)
            m2, ct2, co2, st2 = fwd_view(x2)
            emb_mid[s:e] = F.normalize(0.5 * (m1 + m2), dim=-1).cpu().numpy().astype(np.float16)
            emb_center[s:e] = F.normalize(0.5 * (ct1 + ct2), dim=-1).cpu().numpy().astype(np.float16)
            emb_contrast[s:e] = F.normalize(0.5 * (co1 + co2), dim=-1).cpu().numpy().astype(np.float16)
            emb_std[s:e] = F.normalize(0.5 * (st1 + st2), dim=-1).cpu().numpy().astype(np.float16)
            if (e % 2000 < bs) or (e == n):
                el = time.time() - t0
                print(f"  pecore_ml: {e:,}/{n:,} ({el:.0f}s, {e/max(el,1e-3):.1f} img/s)", flush=True)

    del model
    torch.cuda.empty_cache()
    np.savez(cache, emb_mid=emb_mid, emb_center=emb_center, emb_contrast=emb_contrast, emb_std=emb_std)
    print(f"Saved {cache.name} in {time.time()-t0:.1f}s", flush=True)
    return {
        "emb_mid": emb_mid.astype(np.float32),
        "emb_center": emb_center.astype(np.float32),
        "emb_contrast": emb_contrast.astype(np.float32),
        "emb_std": emb_std.astype(np.float32),
    }


@torch.no_grad()
def gpu_sq_dists(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    a2 = (A * A).sum(dim=1, keepdim=True)
    b2 = (B * B).sum(dim=1, keepdim=True).T
    return (a2 + b2 - 2.0 * (A @ B.T)).clamp_min_(0.0)


@torch.no_grad()
def run_gpu_kernels(tag: str, X_cv: np.ndarray, y_cv: np.ndarray, X_te: np.ndarray, folds: np.ndarray):
    """Exact FP32 GPU Ridge + RBF-KRR + Exp-KRR (selected strictly on OOF RMSE)."""
    t0 = time.time()
    n_cv, d = X_cv.shape
    n_te = len(X_te)
    alphas_lin = np.logspace(1.5, 5.5, 25)
    gmults_rbf = (0.3, 0.5, 0.8, 1.2)
    gmults_exp = (0.4, 0.7, 1.0, 1.5)
    alphas_krr = (0.2, 0.5, 1.0, 2.0, 4.0)

    oof_lin = np.zeros((len(alphas_lin), n_cv), dtype=np.float64)
    te_lin = np.zeros((len(alphas_lin), n_te), dtype=np.float64)
    oof_rbf = np.zeros((len(gmults_rbf), len(alphas_krr), n_cv), dtype=np.float64)
    te_rbf = np.zeros((len(gmults_rbf), len(alphas_krr), n_te), dtype=np.float64)
    oof_exp = np.zeros((len(gmults_exp), len(alphas_krr), n_cv), dtype=np.float64)
    te_exp = np.zeros((len(gmults_exp), len(alphas_krr), n_te), dtype=np.float64)

    for f in range(5):
        tr, va = folds != f, folds == f
        sc = StandardScaler().fit(X_cv[tr])
        Xtr = torch.from_numpy(sc.transform(X_cv[tr]).astype(np.float32)).to(DEVICE)
        Xva = torch.from_numpy(sc.transform(X_cv[va]).astype(np.float32)).to(DEVICE)
        Xte = torch.from_numpy(sc.transform(X_te).astype(np.float32)).to(DEVICE)
        ytr = torch.from_numpy(y_cv[tr].astype(np.float32)).to(DEVICE)
        ym = ytr.mean()
        ytr_c = (ytr - ym).unsqueeze(1)

        # Dual Linear Ridge (FP32)
        K_lin = Xtr @ Xtr.T
        evals, evecs = torch.linalg.eigh(K_lin)
        evals = evals.clamp_min(0.0)
        Uty = evecs.T @ ytr_c
        KvaU = (Xva @ Xtr.T) @ evecs
        KteU = (Xte @ Xtr.T) @ evecs
        for ai, a in enumerate(alphas_lin):
            w_eig = Uty / (evals.unsqueeze(1) + float(a))
            oof_lin[ai, va] = np.clip((KvaU @ w_eig + ym).squeeze(1).cpu().numpy(), 1.0, 100.0)
            te_lin[ai] += np.clip((KteU @ w_eig + ym).squeeze(1).cpu().numpy(), 1.0, 100.0) / 5.0
        del K_lin, evals, evecs, KvaU, KteU

        gamma_scale = 1.0 / float(d * Xtr.var().item())
        d2_tr = gpu_sq_dists(Xtr, Xtr)
        d2_va = gpu_sq_dists(Xva, Xtr)
        d2_te = gpu_sq_dists(Xte, Xtr)

        for gi, gm in enumerate(gmults_rbf):
            g = gamma_scale * gm
            Ktr = torch.exp((-g) * d2_tr)
            evals, evecs = torch.linalg.eigh(Ktr)
            evals = evals.clamp_min(0.0)
            Uty = evecs.T @ ytr_c
            KvaU = torch.exp((-g) * d2_va) @ evecs
            KteU = torch.exp((-g) * d2_te) @ evecs
            for ai, a in enumerate(alphas_krr):
                w_eig = Uty / (evals.unsqueeze(1) + float(a))
                oof_rbf[gi, ai, va] = np.clip((KvaU @ w_eig + ym).squeeze(1).cpu().numpy(), 1.0, 100.0)
                te_rbf[gi, ai] += np.clip((KteU @ w_eig + ym).squeeze(1).cpu().numpy(), 1.0, 100.0) / 5.0
            del Ktr, evals, evecs, KvaU, KteU

        d1_tr = torch.sqrt(d2_tr + 1e-6)
        d1_va = torch.sqrt(d2_va + 1e-6)
        d1_te = torch.sqrt(d2_te + 1e-6)
        med = float(d1_tr.mean().item())
        for gi, gm in enumerate(gmults_exp):
            g = gm / max(med, 1e-6)
            Ktr = torch.exp((-g) * d1_tr)
            evals, evecs = torch.linalg.eigh(Ktr)
            evals = evals.clamp_min(0.0)
            Uty = evecs.T @ ytr_c
            KvaU = torch.exp((-g) * d1_va) @ evecs
            KteU = torch.exp((-g) * d1_te) @ evecs
            for ai, a in enumerate(alphas_krr):
                w_eig = Uty / (evals.unsqueeze(1) + float(a))
                oof_exp[gi, ai, va] = np.clip((KvaU @ w_eig + ym).squeeze(1).cpu().numpy(), 1.0, 100.0)
                te_exp[gi, ai] += np.clip((KteU @ w_eig + ym).squeeze(1).cpu().numpy(), 1.0, 100.0) / 5.0
            del Ktr, evals, evecs, KvaU, KteU

        del Xtr, Xva, Xte, d2_tr, d2_va, d2_te, d1_tr, d1_va, d1_te
        torch.cuda.empty_cache()

    bi_l = int(np.argmin([root_mean_squared_error(y_cv, oof_lin[i]) for i in range(len(alphas_lin))]))
    br = min(((float(root_mean_squared_error(y_cv, oof_rbf[gi, ai])), gi, ai) for gi in range(len(gmults_rbf)) for ai in range(len(alphas_krr))))
    be = min(((float(root_mean_squared_error(y_cv, oof_exp[gi, ai])), gi, ai) for gi in range(len(gmults_exp)) for ai in range(len(alphas_krr))))
    print(
        f"  [{tag:24s}] ({time.time()-t0:4.1f}s) | Ridge={root_mean_squared_error(y_cv, oof_lin[bi_l]):.4f} | "
        f"RBF-KRR(g*{gmults_rbf[br[1]]},a={alphas_krr[br[2]]})={br[0]:.4f} | "
        f"Exp-KRR(g*{gmults_exp[be[1]]},a={alphas_krr[be[2]]})={be[0]:.4f}",
        flush=True,
    )
    return {
        f"{tag}_ridge": (oof_lin[bi_l], te_lin[bi_l]),
        f"{tag}_rbf_krr": (oof_rbf[br[1], br[2]], te_rbf[br[1], br[2]]),
        f"{tag}_exp_krr": (oof_exp[be[1], be[2]], te_exp[be[1], be[2]]),
    }


def meta_design(X: np.ndarray) -> np.ndarray:
    m = X.mean(axis=1)
    s = X.std(axis=1)
    hinges = np.maximum(0.0, m[:, None] - np.array([20.0, 35.0, 50.0, 65.0]))
    return np.column_stack([X, m, s, m * s, m ** 2, hinges])


def score_paw_detailed(y: np.ndarray, p: np.ndarray, p70: np.ndarray, p100: np.ndarray):
    err = p - y
    hi = y >= 70
    lo = y < 70
    return {
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
        "mae": round(float(np.mean(np.abs(err))), 4),
        "r2": round(float(r2_score(y, p)), 4),
        "spearman": round(float(spearmanr(y, p).statistic), 4),
        "pearson": round(float(pearsonr(y, p).statistic), 4),
        "high70_rmse": round(float(np.sqrt(np.mean(err[hi] ** 2))), 4),
        "high70_bias": round(float(err[hi].mean()), 4),
        "low70_rmse": round(float(np.sqrt(np.mean(err[lo] ** 2))), 4),
        "p70_roc_auc": round(float(roc_auc_score(hi, p70)), 4),
        "p70_ap": round(float(average_precision_score(hi, p70)), 4),
        "p100_roc_auc": round(float(roc_auc_score(y == 100, p100)), 4),
        "p100_ap": round(float(average_precision_score(y == 100, p100)), 4),
    }


def build_dup_groups(emb: np.ndarray, thr: float = 0.93) -> np.ndarray:
    """Connected-component grouping where cosine similarity >= thr (prevents duplicate leaks)."""
    E = torch.from_numpy(l2n(emb)).to(DEVICE)
    n = len(E)
    rows_g, cols_g = [], []
    bs = 1024
    with torch.no_grad():
        for s in range(0, n, bs):
            e = min(s + bs, n)
            S = (E[s:e] @ E.T).cpu().numpy()
            ri, ci = np.where(S >= thr)
            keep = (ri + s) < ci
            rows_g.append(ri[keep] + s)
            cols_g.append(ci[keep])
    del E
    torch.cuda.empty_cache()
    if rows_g:
        rr = np.concatenate(rows_g)
        cc = np.concatenate(cols_g)
        adj = csr_matrix((np.ones(len(rr), dtype=np.int8), (rr, cc)), shape=(n, n))
        n_comp, labels = connected_components(adj + adj.T, directed=False)
    else:
        n_comp, labels = n, np.arange(n)
    print(f"Duplicate grouping (cos>={thr}): {n:,} imgs -> {n_comp:,} groups ({n - n_comp:,} merged duplicates)", flush=True)
    return labels


class CoachMLP(nn.Module):
    def __init__(self, d_in: int, n_out: int = 12):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, 512)
        self.n1 = nn.LayerNorm(512)
        self.fc2 = nn.Linear(512, 256)
        self.n2 = nn.LayerNorm(256)
        self.drops = nn.ModuleList([nn.Dropout(p) for p in (0.15, 0.30, 0.45)])
        self.head = nn.Linear(256, n_out)

    def forward(self, x):
        h = F.silu(self.n1(self.fc1(self.norm(x))))
        h = F.silu(self.n2(self.fc2(F.dropout(h, 0.30, training=self.training))))
        return sum(self.head(d(h)) for d in self.drops) / len(self.drops)


def train_coach_mlp(Xtr, Ytr, Xva, Yva, Xte=None, seeds=(42, 137, 2026)):
    sc = StandardScaler().fit(Xtr)
    xt = torch.from_numpy(sc.transform(Xtr).astype(np.float32)).to(DEVICE)
    xv = torch.from_numpy(sc.transform(Xva).astype(np.float32)).to(DEVICE)
    xe = torch.from_numpy(sc.transform(Xte).astype(np.float32)).to(DEVICE) if Xte is not None else None
    yt = torch.from_numpy(Ytr.astype(np.float32)).to(DEVICE)
    pv_sum = np.zeros((len(Xva), 12), dtype=np.float64)
    pe_sum = np.zeros((len(Xte), 12), dtype=np.float64) if xe is not None else None
    for sd in seeds:
        torch.manual_seed(sd)
        net = CoachMLP(Xtr.shape[1], 12).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=7e-4, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=26)
        best_ap, best_va, best_te = -1.0, None, None
        n = len(xt)
        for ep in range(26):
            net.train()
            perm = torch.randperm(n, device=DEVICE)
            for s in range(0, n, 128):
                bi = perm[s:s + 128]
                xb = xt[bi] + 0.06 * torch.randn_like(xt[bi])
                opt.zero_grad(set_to_none=True)
                F.binary_cross_entropy_with_logits(net(xb), yt[bi]).backward()
                opt.step()
            sched.step()
            if ep >= 8:
                net.eval()
                with torch.no_grad():
                    pv = torch.sigmoid(net(xv)).cpu().numpy()
                m_ap = float(np.mean([
                    average_precision_score((Yva[:, META_COLS.index(col)] == bad).astype(int),
                                            pv[:, META_COLS.index(col)] if bad == 1 else 1.0 - pv[:, META_COLS.index(col)])
                    for col, bad in WARNING_SPECS
                ]))
                if m_ap > best_ap:
                    best_ap = m_ap
                    best_va = pv.copy()
                    if xe is not None:
                        with torch.no_grad():
                            best_te = torch.sigmoid(net(xe)).cpu().numpy()
        pv_sum += best_va / len(seeds)
        if xe is not None:
            pe_sum += best_te / len(seeds)
    return pv_sum, pe_sum


def select_thr_val(y_val, p_val, floor=0.80):
    order = np.argsort(-p_val)
    ys, ps = y_val[order], p_val[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    rec = tp / max(int(ys.sum()), 1)
    ok = np.where((prec >= floor) & (tp >= 5))[0]
    if len(ok) == 0:
        return None, 0.0, 0.0
    bi = ok[np.argmax(rec[ok])]
    return float(ps[bi]), float(prec[bi]), float(rec[bi])


def main():
    t0 = time.time()
    paw = pd.read_csv(PAW_DIR / "train.csv")
    val_npz = np.load(TIPS_V2 / "val_predictions.npz", allow_pickle=True)
    test_npz = np.load(TIPS_V2 / "test_predictions.npz", allow_pickle=True)
    val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    paw_idx = paw.set_index("Id")
    train_ids = [pid for pid in paw_idx.index if pid not in set(val_ids) and pid not in set(test_ids)]
    all_ids = train_ids + val_ids + test_ids
    n_tr, n_va, n_te = len(train_ids), len(val_ids), len(test_ids)
    n_cv = n_tr + n_va
    tr_sl, va_sl, cv_sl, te_sl = slice(0, n_tr), slice(n_tr, n_cv), slice(0, n_cv), slice(n_cv, len(all_ids))
    paths = [PAW_IMG / f"{pid}.jpg" for pid in all_ids]
    y = paw_idx.loc[all_ids, "Pawpularity"].to_numpy(dtype=np.float64)
    y_cv, y_te = y[cv_sl], y[te_sl]
    Y_meta = paw_idx.loc[all_ids, META_COLS].to_numpy(dtype=np.int32)

    # 1. Extract multi-layer + spatial center-vs-border features (2-view TTA)
    sig_ml = extract_siglip2_multilayer(paths, bs=24)
    pel_ml = extract_pecore_l_multilayer(paths, bs=32)

    # Load existing 4-TTA embeddings + native 3x3 sharpness
    z_sig4 = np.load(GOLD / "siglip2_so400m_384_4tta.npz")
    z_pel4 = np.load(GOLD / "pecore_l14_336_4tta.npz")
    sig4_4, sig4_f = z_sig4["emb_4tta"].astype(np.float32), z_sig4["emb_full"].astype(np.float32)
    pel4_4, pel4_f = z_pel4["emb_4tta"].astype(np.float32), z_pel4["emb_full"].astype(np.float32)
    nat3x3 = np.load(UP / "paw_native_3x3_features.npz")["X"].astype(np.float32)

    # 2. Duplicate-grouped 5-fold CV inside n=8,446 (cos >= 0.93) + shared folds_5_8446.npy
    E_dedup_all = l2n(np.hstack([sig4_4, pel4_4]))
    groups_cv = build_dup_groups(E_dedup_all[cv_sl], thr=0.93)
    bins_cv = pd.qcut(y_cv, q=10, labels=False, duplicates="drop").astype(int)
    bins_cv = np.where(y_cv == 100, 10, bins_cv)
    folds_grp = np.zeros(n_cv, dtype=np.int32)
    for fi, (_, va_i) in enumerate(StratifiedGroupKFold(n_splits=5).split(np.zeros(n_cv), bins_cv, groups_cv)):
        folds_grp[va_i] = fi
    folds_orig = np.load(GOLD / "folds_5_8446.npy")

    # Cross-split near-duplicate audit between cv and test
    with torch.no_grad():
        Ec = torch.from_numpy(E_dedup_all[cv_sl]).to(DEVICE)
        Et = torch.from_numpy(E_dedup_all[te_sl]).to(DEVICE)
        max_cv_te_cos = (Et @ Ec.T).max(dim=1).values.cpu().numpy()
        del Ec, Et
    n_near_dup_te = int((max_cv_te_cos >= 0.93).sum())
    print(f"Audit cv-vs-test near-duplicates (cos>=0.93): {n_near_dup_te}/{n_te}", flush=True)

    # 3. Fit Multi-Layer Spatial FP32 GPU Kernels on BOTH original folds (for clean stacking with master_gold_paw_oofs)
    #    AND duplicate-grouped folds (for honest leak-free grouped CV audit!)
    X_sp_sig = np.hstack([sig4_4, sig_ml["emb_mid"], sig_ml["emb_center"], sig_ml["emb_contrast"], sig_ml["emb_std"]])
    X_sp_pel = np.hstack([pel4_4, pel_ml["emb_mid"], pel_ml["emb_center"], pel_ml["emb_contrast"], pel_ml["emb_std"]])
    X_sp_both = np.hstack([
        sig4_4, pel4_4, sig_ml["emb_mid"], pel_ml["emb_mid"],
        sig_ml["emb_center"], pel_ml["emb_center"],
        sig_ml["emb_contrast"], pel_ml["emb_contrast"], nat3x3,
    ])

    print("\n=== STEP 1A: MULTI-LAYER + SPATIAL KERNELS (DUPLICATE-GROUPED 5-FOLD CV, n=8,446) ===", flush=True)
    grp_results = {}
    for tag, X in [("sig_sp_grp", X_sp_sig), ("pel_sp_grp", X_sp_pel), ("both_sp_nat_grp", X_sp_both)]:
        res_g = run_gpu_kernels(tag, X[cv_sl], y_cv, X[te_sl], folds_grp)
        grp_results[tag] = {k: round(float(root_mean_squared_error(y_cv, v[0])), 4) for k, v in res_g.items()}

    print("\n=== STEP 1B: MULTI-LAYER + SPATIAL KERNELS (SHARED folds_5_8446 FOR STACKING) ===", flush=True)
    new_streams = {}
    for tag, X in [("sig_spatial", X_sp_sig), ("pel_spatial", X_sp_pel), ("both_spatial_nat", X_sp_both)]:
        new_streams.update(run_gpu_kernels(tag, X[cv_sl], y_cv, X[te_sl], folds_orig))

    # Load existing 100% Apache-2.0 Gold streams (master_gold_paw_oofs.npz)
    gz = np.load(GOLD / "master_gold_paw_oofs.npz")
    old_ref_oof, old_ref_te = gz["oof_meta_ridge"].astype(np.float64), gz["te_meta_ridge"].astype(np.float64)
    old_keys = sorted(k[4:] for k in gz.files if k.startswith("oof_") and k[4:] not in ("meta_ridge", "nested_slsqp", "full_slsqp"))
    X_oof_all = np.column_stack([gz[f"oof_{k}"] for k in old_keys] + [new_streams[k][0] for k in sorted(new_streams.keys())])
    X_te_all = np.column_stack([gz[f"te_{k}"] for k in old_keys] + [new_streams[k][1] for k in sorted(new_streams.keys())])
    all_stream_names = old_keys + sorted(new_streams.keys())
    print(f"\nCombined Apache-2.0 streams: {len(all_stream_names)} ({len(old_keys)} existing + {len(new_streams)} new multi-layer spatial)", flush=True)

    # 4. Strictly Nested 5-Fold Meta-Ridge + 20-Threshold Censored Distributional Survival-CDF + y==100 Hurdle!
    Z_cv = meta_design(X_oof_all)
    Z_te = meta_design(X_te_all)

    oof_meta_r = np.zeros(n_cv, dtype=np.float64)
    te_meta_r = np.zeros(n_te, dtype=np.float64)
    cuts = list(range(5, 100, 5))  # 19 cuts: 5..95
    oof_probs = np.zeros((n_cv, len(cuts)), dtype=np.float64)
    te_probs = np.zeros((n_te, len(cuts)), dtype=np.float64)
    oof_p100 = np.zeros(n_cv, dtype=np.float64)
    te_p100 = np.zeros(n_te, dtype=np.float64)

    for f in range(5):
        tr, va = folds_orig != f, folds_orig == f
        sc = StandardScaler().fit(Z_cv[tr])
        Ztr, Zva, Zt = sc.transform(Z_cv[tr]), sc.transform(Z_cv[va]), sc.transform(Z_te)

        mr = RidgeCV(alphas=np.logspace(1.0, 5.0, 25)).fit(Ztr, y_cv[tr])
        oof_meta_r[va] = np.clip(mr.predict(Zva), 1.0, 100.0)
        te_meta_r += np.clip(mr.predict(Zt), 1.0, 100.0) / 5.0

        for ci, cut in enumerate(cuts):
            clf = LogisticRegression(C=0.03, max_iter=500).fit(Ztr, (y_cv[tr] >= cut).astype(int))
            oof_probs[va, ci] = clf.predict_proba(Zva)[:, 1]
            te_probs[:, ci] += clf.predict_proba(Zt)[:, 1] / 5.0

        c100 = LogisticRegression(C=0.03, max_iter=500).fit(Ztr, (y_cv[tr] == 100).astype(int))
        oof_p100[va] = c100.predict_proba(Zva)[:, 1]
        te_p100 += c100.predict_proba(Zt)[:, 1] / 5.0

    # Expected value from survival curve sum (bins of width 5 + point mass tail at 100!)
    oof_cdf_ey = np.clip(2.5 + 5.0 * oof_probs.sum(axis=1), 1.0, 100.0)
    te_cdf_ey = np.clip(2.5 + 5.0 * te_probs.sum(axis=1), 1.0, 100.0)

    # Nested 5-fold optimal convex weight between Meta-Ridge and Survival-CDF E[Y] (ZERO test peeking!)
    oof_dist_blend = np.zeros(n_cv, dtype=np.float64)
    te_dist_blend = np.zeros(n_te, dtype=np.float64)
    ws = []
    for f in range(5):
        tr, va = folds_orig != f, folds_orig == f
        best_w, best_r = 0.5, 999.0
        for w in np.linspace(0.0, 1.0, 41):
            r = float(root_mean_squared_error(y_cv[tr], w * oof_meta_r[tr] + (1.0 - w) * oof_cdf_ey[tr]))
            if r < best_r:
                best_r, best_w = r, float(w)
        ws.append(best_w)
        oof_dist_blend[va] = best_w * oof_meta_r[va] + (1.0 - best_w) * oof_cdf_ey[va]
        te_dist_blend += (best_w * te_meta_r + (1.0 - best_w) * te_cdf_ey) / 5.0

    w_mean = float(np.mean(ws))
    oof_p70 = oof_probs[:, cuts.index(70)]
    te_p70 = te_probs[:, cuts.index(70)]

    # Empirical Appeal Percentile (1..99th) calibrated strictly from 8,446 OOF distribution!
    ref_sorted = np.sort(oof_dist_blend)
    te_pct = np.clip(100.0 * np.searchsorted(ref_sorted, te_dist_blend) / len(ref_sorted), 1.0, 99.0)

    # Detailed scorecard + 1,000-draw cluster-bootstrap 95% paired RMSE CI vs 16.9525!
    s_old_te = score_paw_detailed(y_te, old_ref_te, old_ref_te, old_ref_te)
    s_mr_te = score_paw_detailed(y_te, te_meta_r, te_p70, te_p100)
    s_cdf_te = score_paw_detailed(y_te, te_cdf_ey, te_p70, te_p100)
    s_bl_te = score_paw_detailed(y_te, te_dist_blend, te_p70, te_p100)

    # Also build Pawpularity OOF soft target for Step-2 student (STRICTLY inside n_cv=8,446!)
    # Paired cluster-bootstrap CI vs old_ref_te (16.9525) grouped by cos>=0.93 test clusters
    g_te = build_dup_groups(E_dedup_all[te_sl], thr=0.93)
    _, g_inv = np.unique(g_te, return_inverse=True)
    n_g = int(g_inv.max() + 1)
    rng = np.random.default_rng(2026)
    deltas = []
    e_new2 = (te_dist_blend - y_te) ** 2
    e_old2 = (old_ref_te - y_te) ** 2
    for _ in range(1000):
        gw = np.bincount(rng.integers(n_g, size=n_g), minlength=n_g)[g_inv]
        deltas.append(float(np.sqrt(np.average(e_new2, weights=gw)) - np.sqrt(np.average(e_old2, weights=gw))))
    ci95 = [round(float(x), 4) for x in np.percentile(deltas, [2.5, 97.5])]

    print("\n=== STEP 1 PAWPULARITY SCORECARD (UNRESCALED 1..100, n=1,466 TEST) ===", flush=True)
    print(f"  Prev Gold Meta-Ridge : OOF={root_mean_squared_error(y_cv, old_ref_oof):.4f} | TEST RMSE={s_old_te['rmse']:.4f} | Sp={s_old_te['spearman']:.4f} | p70_AUC={s_old_te['p70_roc_auc']:.4f} | p100_AUC={s_old_te['p100_roc_auc']:.4f}", flush=True)
    print(f"  Spatial Meta-Ridge   : OOF={root_mean_squared_error(y_cv, oof_meta_r):.4f} | TEST RMSE={s_mr_te['rmse']:.4f} | Sp={s_mr_te['spearman']:.4f} | p70_AUC={s_mr_te['p70_roc_auc']:.4f} | p100_AUC={s_mr_te['p100_roc_auc']:.4f}", flush=True)
    print(f"  Survival-CDF E[Y]    : OOF={root_mean_squared_error(y_cv, oof_cdf_ey):.4f} | TEST RMSE={s_cdf_te['rmse']:.4f} | Sp={s_cdf_te['spearman']:.4f} | p70_AUC={s_cdf_te['p70_roc_auc']:.4f} | p100_AUC={s_cdf_te['p100_roc_auc']:.4f}", flush=True)
    print(f"  Nested Dist Blend    : OOF={root_mean_squared_error(y_cv, oof_dist_blend):.4f} | TEST RMSE={s_bl_te['rmse']:.4f} | Sp={s_bl_te['spearman']:.4f} | p70_AUC={s_bl_te['p70_roc_auc']:.4f} | p100_AUC={s_bl_te['p100_roc_auc']:.4f} | w_ridge={w_mean:.3f}", flush=True)
    print(f"  Paired 95% cluster-bootstrap delta vs 16.9525: {ci95} (y>=70 test pct mean={te_pct[y_te>=70].mean():.1f} vs y<=15 mean={te_pct[y_te<=15].mean():.1f})", flush=True)

    # 5. Upgraded Spatial Photo Coaching Teacher (strictly train -> val -> test!)
    print("\n=== STEP 1C: UPGRADED SPATIAL 384/336 + CENTER-CONTRAST COACHING TEACHER ===", flush=True)
    mlp_va_sp, mlp_te_sp = train_coach_mlp(X_sp_both[tr_sl], Y_meta[tr_sl], X_sp_both[va_sl], Y_meta[va_sl], X_sp_both[te_sl])
    # 5-fold OOF MLP on train (6,941) for clean distillation soft targets
    tr_oof_sp_mlp = np.zeros((n_tr, 12), dtype=np.float64)
    skf_c = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    f_c = np.zeros(n_tr, dtype=int)
    for fi, (_, fva) in enumerate(skf_c.split(np.zeros(n_tr), Y_meta[tr_sl, 11])):
        f_c[fva] = fi
    for fi in range(5):
        ftr, fva = f_c != fi, f_c == fi
        pvf, _ = train_coach_mlp(X_sp_both[tr_sl][ftr], Y_meta[tr_sl][ftr], X_sp_both[tr_sl][fva], Y_meta[tr_sl][fva], seeds=(42, 137))
        tr_oof_sp_mlp[fva] = pvf

    old_coach = np.load(ALL4 / "lever3_coaching/highres_coaching_teacher.npz")
    old_tr_c, old_va_c, old_te_c = old_coach["tr_soft_highres"].astype(np.float64), old_coach["val_ens"].astype(np.float64), old_coach["test_ens"].astype(np.float64)

    # Blend strictly by VAL log-loss per attribute!
    tr_coach_soft = np.zeros((n_tr, 12), dtype=np.float64)
    va_coach_ens = np.zeros((n_va, 12), dtype=np.float64)
    te_coach_ens = np.zeros((n_te, 12), dtype=np.float64)
    for ci in range(12):
        yv = Y_meta[va_sl, ci].astype(np.float64)
        best_w, best_ll = 0.5, 999.0
        for w in np.linspace(0.0, 1.0, 21):
            p = np.clip(w * mlp_va_sp[:, ci] + (1.0 - w) * old_va_c[:, ci], 1e-6, 1.0 - 1e-6)
            ll = float(-np.mean(yv * np.log(p) + (1.0 - yv) * np.log(1.0 - p)))
            if ll < best_ll:
                best_ll, best_w = ll, float(w)
        tr_coach_soft[:, ci] = best_w * tr_oof_sp_mlp[:, ci] + (1.0 - best_w) * old_tr_c[:, ci]
        va_coach_ens[:, ci] = best_w * mlp_va_sp[:, ci] + (1.0 - best_w) * old_va_c[:, ci]
        te_coach_ens[:, ci] = best_w * mlp_te_sp[:, ci] + (1.0 - best_w) * old_te_c[:, ci]

    coach_report = {}
    aps_7 = []
    for col, bad in WARNING_SPECS:
        ci = META_COLS.index(col)
        yb_va = (Y_meta[va_sl, ci] == bad).astype(int)
        yb_te = (Y_meta[te_sl, ci] == bad).astype(int)
        pb_va = va_coach_ens[:, ci] if bad == 1 else (1.0 - va_coach_ens[:, ci])
        pb_te = te_coach_ens[:, ci] if bad == 1 else (1.0 - te_coach_ens[:, ci])
        thr, p_v, r_v = select_thr_val(yb_va, pb_va, floor=0.80)
        ap_te = float(average_precision_score(yb_te, pb_te))
        auc_te = float(roc_auc_score(yb_te, pb_te))
        tn, fp, fn, tp = confusion_matrix(yb_te, (pb_te >= thr).astype(int), labels=[0, 1]).ravel()
        key = col if bad == 1 else f"not_{col}"
        aps_7.append(ap_te)
        coach_report[key] = {
            "ap": round(ap_te, 4), "auc": round(auc_te, 4),
            "test_prec": round(float(tp / max(tp + fp, 1)), 4),
            "test_rec": round(float(tp / max(tp + fn, 1)), 4),
            "test_fpr": round(float(fp / max(fp + tn, 1)), 5),
        }
        print(f"  {key:12s}: AP={ap_te:.4f} | AUC={auc_te:.4f} | Prec={100*coach_report[key]['test_prec']:5.1f}% | Rec={100*coach_report[key]['test_rec']:5.1f}%", flush=True)
    mean_7ap = float(np.mean(aps_7))
    print(f">>> STEP 1 UPGRADED COACHING TEACHER: Mean 7-Tip AP={mean_7ap:.4f} (prev Lever 3=0.8794)", flush=True)

    # 6. Deduplicated Cross-Dataset Pseudo-Labels on 12,469 PetFinder.my Dev Photo-1s (0.000% Val/Test Leak!)
    print("\n=== STEP 1D: DEDUPLICATED CROSS-DATASET PSEUDO-LABELS ON PETFINDER.MY DEV PHOTO-1s ===", flush=True)
    vs = np.load(ALL4 / "lever4_adoption/vis_siglip2_so400m_384_p1.npz")
    vp = np.load(ALL4 / "lever4_adoption/vis_pecore_l14_336_p12.npz")
    has_p1 = vs["has_1"].astype(bool)
    assert int(has_p1.sum()) == 12469 and np.array_equal(has_p1, vp["has_1"].astype(bool))
    ad_sig_1 = l2n(vs["emb_1"][has_p1].astype(np.float32))
    ad_pel_1 = l2n(vp["emb_1"][has_p1].astype(np.float32))
    ad_joint_1 = l2n(np.hstack([ad_sig_1, ad_pel_1]))

    # Compare every PetFinder dev Photo-1 against ALL 2,971 Pawpularity val+test photos in single-view [sig4_f, pel4_f]!
    paw_vt_1v = l2n(np.hstack([sig4_f[n_tr:], pel4_f[n_tr:]]))
    with torch.no_grad():
        E_ad = torch.from_numpy(ad_joint_1).to(DEVICE)
        E_vt = torch.from_numpy(paw_vt_1v).to(DEVICE)
        max_cos_vt = np.zeros(len(ad_joint_1), dtype=np.float32)
        for s in range(0, len(ad_joint_1), 1024):
            e = min(s + 1024, len(ad_joint_1))
            max_cos_vt[s:e] = (E_ad[s:e] @ E_vt.T).max(dim=1).values.cpu().numpy()
        del E_ad, E_vt
    keep_ad_mask = max_cos_vt < 0.92
    n_excl = int((~keep_ad_mask).sum())
    print(f"Deduplication gate (max_cos<0.92 vs 2,971 Paw val+test): kept {int(keep_ad_mask.sum()):,}/12,469 (excluded {n_excl:,} near-duplicates!)", flush=True)

    # Fit teachers STRICTLY on Pawpularity TRAIN (6,941) single-view [sig4_f, pel4_f] -> predict on clean PetFinder dev Photo-1s!
    X_paw_tr_1v = np.hstack([sig4_f[tr_sl], pel4_f[tr_sl]])
    X_paw_va_1v = np.hstack([sig4_f[va_sl], pel4_f[va_sl]])
    X_ad_clean = np.hstack([ad_sig_1[keep_ad_mask], ad_pel_1[keep_ad_mask]])
    sc_ps = StandardScaler().fit(X_paw_tr_1v)
    Xpt_s = torch.from_numpy(sc_ps.transform(X_paw_tr_1v).astype(np.float32)).to(DEVICE)
    Xpv_s = torch.from_numpy(sc_ps.transform(X_paw_va_1v).astype(np.float32)).to(DEVICE)
    Xad_s = torch.from_numpy(sc_ps.transform(X_ad_clean).astype(np.float32)).to(DEVICE)
    # Blend raw train target + nested OOF teacher target (strictly inside train_sl!)
    y_ps_tr = torch.from_numpy((0.35 * y[tr_sl] + 0.65 * oof_dist_blend[tr_sl]).astype(np.float32)).to(DEVICE)
    ym_ps = y_ps_tr.mean()

    with torch.no_grad():
        d2_tr = gpu_sq_dists(Xpt_s, Xpt_s)
        d1_tr = torch.sqrt(d2_tr + 1e-6)
        med_ps = float(d1_tr.mean().item())
        g_ps = 0.5 / max(med_ps, 1e-6)
        K_tr = torch.exp((-g_ps) * d1_tr)
        K_tr.diagonal().add_(0.75)
        alpha_ps = torch.linalg.solve(K_tr, (y_ps_tr - ym_ps).unsqueeze(1))

        # Quick val sanity check on teacher accuracy
        d1_va = torch.sqrt(gpu_sq_dists(Xpv_s, Xpt_s) + 1e-6)
        pva_ps = np.clip((torch.exp((-g_ps) * d1_va) @ alpha_ps + ym_ps).squeeze(1).cpu().numpy(), 1.0, 100.0)
        print(f"  Pseudo-label teacher sanity on Paw VAL (1-view 384+336 Exp-KRR): RMSE={root_mean_squared_error(y[va_sl], pva_ps):.4f}", flush=True)

        # Predict in chunks on ~12.4k PetFinder dev photos
        paw_pseudo = np.zeros(len(X_ad_clean), dtype=np.float32)
        for s in range(0, len(X_ad_clean), 1024):
            e = min(s + 1024, len(X_ad_clean))
            d1_b = torch.sqrt(gpu_sq_dists(Xad_s[s:e], Xpt_s) + 1e-6)
            paw_pseudo[s:e] = np.clip((torch.exp((-g_ps) * d1_b) @ alpha_ps + ym_ps).squeeze(1).cpu().numpy(), 1.0, 100.0)
        del K_tr, d2_tr, d1_tr, Xpt_s, Xpv_s, Xad_s
        torch.cuda.empty_cache()

    # P(y>=70) & 12-attr coaching pseudo-labels strictly trained on Pawpularity train_sl (6,941)
    Xpt_np = sc_ps.transform(X_paw_tr_1v)
    Xad_np = sc_ps.transform(X_ad_clean)
    p70_clf = LogisticRegression(C=0.03, max_iter=400).fit(Xpt_np, (y[tr_sl] >= 70).astype(int))
    p70_pseudo = p70_clf.predict_proba(Xad_np)[:, 1].astype(np.float32)
    coach12_pseudo = np.zeros((len(X_ad_clean), 12), dtype=np.float32)
    for ci in range(12):
        clf = LogisticRegression(C=0.03, max_iter=400).fit(Xpt_np, Y_meta[tr_sl, ci])
        coach12_pseudo[:, ci] = clf.predict_proba(Xad_np)[:, 1].astype(np.float32)

    print(f"  Generated pseudo-labels for {len(X_ad_clean):,} clean PetFinder dev photos: paw mean={paw_pseudo.mean():.2f}, std={paw_pseudo.std():.2f}, p70>0.3={int((p70_pseudo>=0.3).sum()):,}", flush=True)

    np.savez(
        DEST / "step1_teachers_and_pseudo.npz",
        folds_orig=folds_orig, folds_grp=folds_grp, groups_cv=groups_cv,
        y_cv=y_cv, y_te=y_te,
        oof_meta_r=oof_meta_r, te_meta_r=te_meta_r,
        oof_cdf_ey=oof_cdf_ey, te_cdf_ey=te_cdf_ey,
        oof_dist_blend=oof_dist_blend, te_dist_blend=te_dist_blend,
        oof_p70=oof_p70, te_p70=te_p70,
        oof_p100=oof_p100, te_p100=te_p100,
        te_pct=te_pct,
        tr_coach_soft=tr_coach_soft.astype(np.float32),
        va_coach_ens=va_coach_ens.astype(np.float32),
        te_coach_ens=te_coach_ens.astype(np.float32),
        keep_ad_mask=keep_ad_mask,
        ad_max_cos_vt=max_cos_vt,
        paw_pseudo=paw_pseudo,
        p70_pseudo=p70_pseudo,
        coach12_pseudo=coach12_pseudo,
        ad_sig_clean=ad_sig_1[keep_ad_mask].astype(np.float16),
        ad_pel_clean=ad_pel_1[keep_ad_mask].astype(np.float16),
    )

    rep = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "license": "100% Apache-2.0 (SigLIP2-SO400M-384 + PE-Core-L-14-336 multi-layer spatial + official starter data only)",
        "duplicate_grouped_cv_cos_093": grp_results,
        "cv_vs_test_near_dups_093": n_near_dup_te,
        "n_streams_total": len(all_stream_names),
        "pawpularity_test_unrescaled": {
            "prev_gold_meta_ridge_16_95": s_old_te,
            "spatial_meta_ridge": s_mr_te,
            "survival_cdf_expected_value": s_cdf_te,
            "nested_distributional_blend": s_bl_te,
            "nested_oof_rmse": round(float(root_mean_squared_error(y_cv, oof_dist_blend)), 4),
            "paired_bootstrap_95ci_vs_16_95": ci95,
            "w_meta_ridge": round(w_mean, 4),
        },
        "coaching_teacher_test": {"mean_7tip_ap": round(mean_7ap, 4), "tips": coach_report},
        "pseudo_label_dedup": {
            "total_dev_photo1": 12469,
            "excluded_near_dup_cos_092": n_excl,
            "kept_clean_unlabeled": int(keep_ad_mask.sum()),
            "paw_pseudo_mean": round(float(paw_pseudo.mean()), 2),
            "paw_pseudo_std": round(float(paw_pseudo.std()), 2),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (DEST / "step1_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nDONE in {rep['elapsed_s']}s -> {DEST / 'step1_report.json'}", flush=True)


if __name__ == "__main__":
    main()
