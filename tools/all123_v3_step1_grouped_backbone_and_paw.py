"""ALL123-V3 STEP 1: Strict Group-First Split (Honoring reserved_holdout_groups.txt),
Group-Clean Apache-2.0 PE-Core-B-16 Backbone Rebuild (`pe_v3_grouped_int8.onnx`),
Browser-Matched `whole-photo-area-224-v1` Pixels, Full `fresh_test` INT8 ONNX Evaluation,
and Equal-Training-Budget Backbone Comparison (V3 Student vs Pretrained PE-B vs PE-L vs SigLIP2-384).

Strict public/private separation:
  - Public distributable models ONLY -> data/review/all123_v3_offline_candidate/models/
  - Private caches/OOF/IDs/audits   -> data/review/all123_v3_private_audits/ (DO_NOT_PUBLISH.txt)
  - app/, dist-submission/, notebooks/, and ALL prior archives remain 100% untouched!
"""
import copy
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from PIL import Image, ImageOps
from scipy.special import expit, logit
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import average_precision_score, roc_auc_score, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from all123_v2_step1_verify_int8_and_licenses import browser_photo_input_py, unit_norm
from all123_v2_step2_pawpularity_ordinal import (
    CUTS, bin_means_from_train, eval_ordinal_numpy, export_ordinal_dict,
    fit_ordinal_hurdle, fit_sig_paw, group_bootstrap_ci,
    predicted_decile_table, reg_summary, threshold_reliability_table, y_to_bin,
)
from export_compliant_apache2_preview import META_COLS
from screen_encoders import HALF, encoder as load_pinned_encoder
from verify_run import DATA, development_rows

REVIEW = DATA / "review"
PAW_DIR = DATA / "petfinder-pawpularity-score"
PAW_IMG_DIR = PAW_DIR / "train"
GOLD = REVIEW / "paw_gold_push"
PREV_D = REVIEW / "all123_ethical_push"
CAND = REVIEW / "all123_v3_offline_candidate"
MODELS = CAND / "models"
ENC_DIR = MODELS / "encoder"
PRIV = REVIEW / "all123_v3_private_audits"
for d in (MODELS, ENC_DIR, PRIV):
    d.mkdir(parents=True, exist_ok=True)
(PRIV / "DO_NOT_PUBLISH.txt").write_text(
    "PRIVATE EVALUATION ARTIFACTS — DO NOT PUBLISH.\nContains per-listing IDs, OOF arrays, embeddings, and benchmark logs.\n",
    encoding="utf-8",
)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class BrowserExportWrapper(nn.Module):
    def __init__(self, backbone: nn.Module, mean, std):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, pixels):
        x = pixels.permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.mean) / self.std
        return self.backbone(x)


def halve_floats(model_proto):
    from onnx import TensorProto, numpy_helper
    for init in model_proto.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= 4096:
                new_init = numpy_helper.from_array(arr.astype(np.float16), name=init.name)
                # Only cast if consumer supports fp16 — safe subset skipped; keep exact MatMulNBits output!
                _ = new_init


class V3StudentNet(nn.Module):
    def __init__(self, bb, dim=768, n_aux=12, d_sig=1152, d_pel=1024):
        super().__init__()
        self.backbone = bb
        self.norm = nn.LayerNorm(dim)
        self.drops = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.head_paw = nn.Linear(dim, 1)
        self.head_aux = nn.Linear(dim, n_aux)
        self.proj_sig = nn.Linear(dim, d_sig, bias=False)
        self.proj_pel = nn.Linear(dim, d_pel, bias=False)

    def forward(self, x, return_all=False):
        feat = self.backbone(x)
        fn = self.norm(feat)
        lp = (sum(self.head_paw(d(fn)) for d in self.drops) / len(self.drops)).squeeze(-1)
        la = sum(self.head_aux(d(fn)) for d in self.drops) / len(self.drops)
        if return_all:
            return lp, la, feat, self.proj_sig(feat), self.proj_pel(feat)
        return lp, la, feat


def build_area224_cache(all_ids: list[str]) -> np.ndarray:
    cache = PRIV / "paw_browser_area224_u8.npy"
    if cache.exists():
        arr = np.load(cache, mmap_mode="r")
        if len(arr) == len(all_ids):
            print(f"  [cached] {cache.name} {arr.shape}", flush=True)
            return arr
    t0 = time.time()
    n = len(all_ids)
    out = np.empty((n, 224, 224, 3), dtype=np.uint8)

    def one(i: int):
        with Image.open(PAW_IMG_DIR / f"{all_ids[i]}.jpg") as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        out[i] = browser_photo_input_py(rgb, 224).astype(np.uint8)

    print(f"  Building exact browser whole-photo-area-224-v1 cache for {n:,} Pawpularity photos...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for done, _ in enumerate(pool.map(one, range(n)), 1):
            if done % 2500 == 0 or done == n:
                print(f"    area224: {done:,}/{n:,} ({time.time()-t0:.1f}s)", flush=True)
    np.save(cache, out)
    return out


def build_group_first_split(all_ids: list[str], imgs_224: np.ndarray, sig_emb: np.ndarray, pel_emb: np.ndarray):
    """Unified connected components across ALL 9,912 photos using:
       1. 16x16 grayscale sampled thumbnail cos > 0.97 (matching near_duplicate_groups.csv rule)
       2. Frozen pretrained SigLIP2-SO400M-384 cos >= 0.93
       3. Frozen pretrained PE-Core-L-14-336 cos >= 0.93
    Zero supervised labels used in grouping. Honors reserved_holdout_groups.txt in fresh_test!
    """
    n = len(all_ids)
    parent = np.arange(n, dtype=np.int32)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    def union(a, b):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # 1. Exact 16x16 thumbnail cosine > 0.97 directly from imgs_224 (no ACL issue!)
    thumbs = imgs_224[:, ::14, ::14, :].mean(axis=3).reshape(n, -1).astype(np.float32)
    thumbs -= thumbs.mean(axis=1, keepdims=True)
    thumbs /= np.maximum(np.linalg.norm(thumbs, axis=1, keepdims=True), 1e-6)
    for s in range(0, n, 512):
        sims = thumbs[s:s + 512] @ thumbs.T
        rr, cc = np.where(sims > 0.97)
        for r, c in zip(rr, cc):
            a, b = s + int(r), int(c)
            if b > a:
                union(a, b)

    # 2. Optional CSV (if readable)
    nd_p = DATA / "training_v2/real/near_duplicate_groups.csv"
    try:
        nd = pd.read_csv(nd_p, dtype={"Id": str, "near_duplicate_group": str})
        id2idx = {pid: i for i, pid in enumerate(all_ids)}
        first = {}
        for r in nd.itertuples():
            i = id2idx.get(r.Id)
            if i is None:
                continue
            if r.near_duplicate_group in first:
                union(i, first[r.near_duplicate_group])
            else:
                first[r.near_duplicate_group] = i
    except PermissionError:
        print("  [note] near_duplicate_groups.csv ACL-protected; using exact recomputed 16x16 thumbnail cos>0.97 + SigLIP2/PE-L cos>=0.93", flush=True)

    # 3. Frozen pretrained SigLIP2-384 & PE-Core-L-336 cos >= 0.93
    for mat in (unit_norm(sig_emb).astype(np.float32), unit_norm(pel_emb).astype(np.float32)):
        for s in range(0, n, 512):
            sims = mat[s:s + 512] @ mat.T
            rr, cc = np.where(sims >= 0.93)
            for r, c in zip(rr, cc):
                a, b = s + int(r), int(c)
                if b > a:
                    union(a, b)

    roots = np.array([find(i) for i in range(n)], dtype=np.int32)
    _, groups = np.unique(roots, return_inverse=True)

    # Honor tip_label_study_v1 reserved_holdout_groups.txt (854 groups / 859 rows) -> ALL go to fresh_test!
    res_p = REVIEW / "tip_label_study_v1/internal_do_not_share/reserved_holdout_groups.txt"
    res_ids = set(x.strip() for x in res_p.read_text(encoding="utf-8").splitlines() if x.strip())
    res_row_mask = np.array([pid in res_ids for pid in all_ids], dtype=bool)
    res_unified_groups = set(groups[res_row_mask].tolist())

    rng = np.random.default_rng(20261231)
    all_u_groups = np.unique(groups)
    rem_groups = np.array([g for g in all_u_groups if g not in res_unified_groups], dtype=np.int32)
    rng.shuffle(rem_groups)

    # Fill fresh_test up to ~1,500 rows (always keeping EVERY reserved_holdout group inside fresh_test!)
    grp_sizes = np.bincount(groups)
    fresh_g = set(res_unified_groups)
    fresh_n = int(sum(grp_sizes[g] for g in fresh_g))
    ptr = 0
    while fresh_n < 1500 and ptr < len(rem_groups):
        g = int(rem_groups[ptr])
        fresh_g.add(g)
        fresh_n += int(grp_sizes[g])
        ptr += 1

    # Remaining groups split into grouped_val (~1,500 rows) and grouped_train (~6,900 rows)
    val_g = set()
    val_n = 0
    while val_n < 1500 and ptr < len(rem_groups):
        g = int(rem_groups[ptr])
        val_g.add(g)
        val_n += int(grp_sizes[g])
        ptr += 1
    train_g = set(int(g) for g in rem_groups[ptr:])

    tr_mask = np.isin(groups, list(train_g))
    va_mask = np.isin(groups, list(val_g))
    te_mask = np.isin(groups, list(fresh_g))

    assert tr_mask.sum() + va_mask.sum() + te_mask.sum() == n
    assert not (set(groups[tr_mask]) & set(groups[va_mask]))
    assert not (set(groups[tr_mask]) & set(groups[te_mask]))
    assert not (set(groups[va_mask]) & set(groups[te_mask]))
    assert int((res_row_mask & tr_mask).sum()) == 0
    assert int((res_row_mask & va_mask).sum()) == 0

    print(
        f"  [Group-First Split] total_groups={len(all_u_groups):,} | "
        f"grouped_train={tr_mask.sum():,} ({len(train_g):,} grps) | "
        f"grouped_val={va_mask.sum():,} ({len(val_g):,} grps) | "
        f"fresh_test={te_mask.sum():,} ({len(fresh_g):,} grps, reserved_rows={int(res_row_mask.sum())})",
        flush=True,
    )
    return groups, tr_mask, va_mask, te_mask, res_row_mask


@torch.no_grad()
def extract_backbone_2view(model_bb, imgs_224, mt, st, bs=64):
    model_bb.eval()
    n = len(imgs_224)
    u1 = np.empty((n, 768), dtype=np.float32)
    u2 = np.empty((n, 768), dtype=np.float32)
    for s in range(0, n, bs):
        x = torch.from_numpy(np.array(imgs_224[s:s + bs])).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        xo, xf = (x - mt) / st, (torch.flip(x, dims=[3]) - mt) / st
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            e1 = model_bb(xo)
            e2 = model_bb(xf)
        n1 = F.normalize(e1.float(), dim=-1)
        n2 = F.normalize(e2.float(), dim=-1)
        u1[s:s + len(x)] = n1.cpu().numpy()
        u2[s:s + len(x)] = F.normalize(0.5 * (n1 + n2), dim=-1).cpu().numpy()
    return u1, u2


@torch.no_grad()
def eval_val_composite(model, imgs_224, va_idx, y_paw, y_meta, mt, st, bs=64):
    model.eval()
    preds_p, preds_a = [], []
    for s in range(0, len(va_idx), bs):
        ii = va_idx[s:s + bs]
        x = torch.from_numpy(np.array(imgs_224[ii])).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        x = (x - mt) / st
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp, la, _ = model(x)
        preds_p.append((torch.sigmoid(lp).float() * 100.0).cpu().numpy())
        preds_a.append(torch.sigmoid(la).float().cpu().numpy())
    pp = np.concatenate(preds_p)
    pa = np.concatenate(preds_a)
    rmse = float(np.sqrt(np.mean((pp - y_paw[va_idx]) ** 2)))
    aps = []
    for col, bad in [("Blur", 1), ("Occlusion", 1), ("Info", 1), ("Collage", 1), ("Near", 0), ("Face", 0), ("Eyes", 0)]:
        ci = META_COLS.index(col)
        yb = (y_meta[va_idx, ci] == bad).astype(int)
        pb = pa[:, ci] if bad == 1 else (1.0 - pa[:, ci])
        aps.append(float(average_precision_score(yb, pb)))
    mean7 = float(np.mean(aps))
    return rmse, mean7, mean7 * 12.0 - rmse


def main():
    t0 = time.time()
    torch.manual_seed(20261231)
    np.random.seed(20261231)
    rng = np.random.default_rng(20261231)
    print("=== ALL123-V3 STEP 1: GROUP-FIRST BACKBONE REBUILD & EQUAL-BUDGET FRESH BENCHMARK ===", flush=True)

    # 1. Load exact canonical ordering of existing 9,912 teacher arrays
    paw = pd.read_csv(PAW_DIR / "train.csv")
    val_npz = np.load(REVIEW / "verified_photo_tips_v2/val_predictions.npz", allow_pickle=True)
    test_npz = np.load(REVIEW / "verified_photo_tips_v2/test_predictions.npz", allow_pickle=True)
    old_val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    old_test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    paw_idx = paw.set_index("Id")
    old_tr_ids = [pid for pid in paw_idx.index if pid not in set(old_val_ids) and pid not in set(old_test_ids)]
    all_ids = old_tr_ids + old_val_ids + old_test_ids
    n = len(all_ids)
    assert n == 9912

    df = paw_idx.loc[all_ids]
    y_paw = df["Pawpularity"].to_numpy(dtype=np.float32)
    y_meta = df[META_COLS].to_numpy(dtype=np.float32)

    # Load frozen pretrained teacher caches
    sig_4tta = np.load(GOLD / "siglip2_so400m_384_4tta.npz")["emb_4tta"].astype(np.float32)
    pel_4tta = np.load(GOLD / "pecore_l14_336_4tta.npz")["emb_4tta"].astype(np.float32)
    sp_s = np.load(PREV_D / "siglip2_384_multilayer_spatial.npz")
    sp_p = np.load(PREV_D / "pecore_336_multilayer_spatial.npz")
    X_teacher_paw = np.hstack([
        unit_norm(sig_4tta), unit_norm(pel_4tta),
        unit_norm(sp_s["emb_center"]), unit_norm(sp_p["emb_center"]),
    ]).astype(np.float32)

    # 2. Build browser-matched whole-photo-area-224-v1 pixels & strict group-first split
    imgs_224 = build_area224_cache(all_ids)
    groups, tr_mask, va_mask, te_mask, res_mask = build_group_first_split(all_ids, imgs_224, sig_4tta, pel_4tta)
    tr_idx = np.flatnonzero(tr_mask)
    va_idx = np.flatnonzero(va_mask)
    te_idx = np.flatnonzero(te_mask)
    cv_idx = np.flatnonzero(tr_mask | va_mask)

    np.savez_compressed(
        PRIV / "v3_splits.npz",
        all_ids=np.array(all_ids), groups=groups,
        tr_mask=tr_mask, va_mask=va_mask, te_mask=te_mask, res_mask=res_mask,
    )

    # 3. Clean un-distilled pretrained PE-Core-B-16 embeddings (equal-budget baseline!)
    pre_emb_p = PRIV / "pretrained_peb_embeddings.npz"
    if pre_emb_p.exists():
        zpe = np.load(pre_emb_p)
        U_pre_1s, U_pre_2t = zpe["U_1s"], zpe["U_2t"]
    else:
        bb_pre, mv, sv = load_pinned_encoder("pe")
        bb_pre = bb_pre.to(DEVICE).eval()
        mt_p = torch.tensor(mv, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
        st_p = torch.tensor(sv, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
        print("  Extracting clean pretrained PE-Core-B-16 baseline embeddings...", flush=True)
        U_pre_1s, U_pre_2t = extract_backbone_2view(bb_pre, imgs_224, mt_p, st_p, bs=64)
        del bb_pre
        torch.cuda.empty_cache()
        np.savez_compressed(pre_emb_p, U_1s=U_pre_1s, U_2t=U_pre_2t)

    # 4. Group-clean teachers fitted strictly on grouped_train ONLY (zero val/test touch!)
    paw_t_tr = np.zeros(len(tr_idx), dtype=np.float32)
    coach_t_tr = np.zeros((len(tr_idx), 12), dtype=np.float32)
    gkf_t = GroupKFold(n_splits=5)
    for fi, (itr, iva) in enumerate(gkf_t.split(tr_idx, groups=groups[tr_idx])):
        rg = RidgeCV(alphas=np.logspace(1, 4, 10)).fit(X_teacher_paw[tr_idx[itr]], y_paw[tr_idx[itr]])
        paw_t_tr[iva] = np.clip(rg.predict(X_teacher_paw[tr_idx[iva]]), 1.0, 100.0)
        for ci in range(12):
            yt = y_meta[tr_idx[itr], ci].astype(int)
            if yt.min() == yt.max():
                coach_t_tr[iva, ci] = float(yt[0])
            else:
                clf = LogisticRegression(C=0.4, max_iter=300).fit(X_teacher_paw[tr_idx[itr]], yt)
                coach_t_tr[iva, ci] = clf.predict_proba(X_teacher_paw[tr_idx[iva]])[:, 1]
    # Fit full grouped_train teachers ONLY for deduplicated PetFinder dev Photo-1 pseudo-labels
    rg_full = RidgeCV(alphas=np.logspace(1, 4, 10)).fit(X_teacher_paw[tr_idx], y_paw[tr_idx])
    coach_clfs = []
    for ci in range(12):
        yt = y_meta[tr_idx, ci].astype(int)
        coach_clfs.append(LogisticRegression(C=0.4, max_iter=300).fit(X_teacher_paw[tr_idx], yt))

    # Deduplicate PetFinder dev Photo-1s against grouped_val ∪ fresh_test (cos < 0.92 on SigLIP2-384 & PE-L-336!)
    ad_rows = development_rows()
    has_ph = ad_rows["PhotoAmt"].to_numpy() > 0
    ad_sig_z = np.load(REVIEW / "all4_breakthrough/lever4_adoption/vis_siglip2_so400m_384_p1.npz")
    ad_pel_z = np.load(REVIEW / "all4_breakthrough/lever4_adoption/vis_pecore_l14_336_p12.npz")
    ad_sig_p1 = unit_norm(ad_sig_z["emb_1"][has_ph].astype(np.float32))
    ad_pel_p1 = unit_norm(ad_pel_z["emb_1"][has_ph].astype(np.float32))
    vt_idx = np.flatnonzero(va_mask | te_mask)
    vt_sig = unit_norm(sig_4tta[vt_idx]).astype(np.float32)
    vt_pel = unit_norm(pel_4tta[vt_idx]).astype(np.float32)
    max_cos_s = np.max(ad_sig_p1 @ vt_sig.T, axis=1)
    max_cos_p = np.max(ad_pel_p1 @ vt_pel.T, axis=1)
    keep_u = (max_cos_s < 0.92) & (max_cos_p < 0.92)
    clean_u_idx = np.flatnonzero(keep_u)
    first_pixels = np.load(REVIEW / "encoders/first_pixels.npy", mmap_mode="r")
    X_ad_t = np.hstack([ad_sig_p1[clean_u_idx], ad_pel_p1[clean_u_idx], ad_sig_p1[clean_u_idx], ad_pel_p1[clean_u_idx]])
    paw_pseudo = np.clip(rg_full.predict(X_ad_t), 1.0, 100.0).astype(np.float32)
    coach_pseudo = np.column_stack([c.predict_proba(X_ad_t)[:, 1] for c in coach_clfs]).astype(np.float32)
    print(f"  [Clean Pseudo-Labels] kept={len(clean_u_idx):,}/{len(ad_sig_p1):,} dev Photo-1s (excluded {int((~keep_u).sum())} near-dups cos>=0.92 vs val+fresh_test)", flush=True)

    # 5. Train clean V3 Apache-2.0 PE-Core-B-16 student (6 epochs, class-balanced Blur/Face, dark-gamma aug!)
    backbone, mv, sv = load_pinned_encoder("pe")
    mt = torch.tensor(mv, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
    st = torch.tensor(sv, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
    model = V3StudentNet(backbone, dim=768, n_aux=12, d_sig=sig_4tta.shape[1], d_pel=pel_4tta.shape[1]).to(DEVICE)

    p0 = float(np.clip(y_paw[tr_idx].mean() / 100.0, 0.05, 0.95))
    nn.init.constant_(model.head_paw.bias, math.log(p0 / (1.0 - p0)))
    m0 = np.clip(y_meta[tr_idx].mean(axis=0), 0.01, 0.99)
    with torch.no_grad():
        model.head_aux.bias.copy_(torch.tensor(np.log(m0 / (1.0 - m0)), dtype=torch.float32, device=DEVICE))

    # Class-balanced BCE weights emphasizing missed Blur (pos_w~4.0) & not_Face (capped <= 4.5)
    pos_rates = np.clip(y_meta[tr_idx].mean(axis=0), 0.02, 0.98)
    aux_pos_w = np.ones(12, dtype=np.float32)
    aux_pos_w[META_COLS.index("Blur")] = float(np.clip((1.0 - pos_rates[META_COLS.index("Blur")]) / pos_rates[META_COLS.index("Blur")], 1.0, 4.5))
    aux_pos_w[META_COLS.index("Face")] = 1.0  # Face=0 is the minority warning; upweight whole column below
    aux_col_w = np.ones(12, dtype=np.float32)
    aux_col_w[META_COLS.index("Face")] = 1.8
    aux_col_w[META_COLS.index("Blur")] = 1.6
    aux_pos_w_t = torch.from_numpy(aux_pos_w).to(DEVICE)
    aux_col_w_t = torch.from_numpy(aux_col_w).to(DEVICE)

    bb_params = list(model.backbone.parameters())
    head_params = (
        list(model.norm.parameters()) + list(model.head_paw.parameters())
        + list(model.head_aux.parameters()) + list(model.proj_sig.parameters()) + list(model.proj_pel.parameters())
    )
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 1.4e-5, "weight_decay": 0.04},
        {"params": head_params, "lr": 5.0e-4, "weight_decay": 0.01},
    ])

    epochs, bs, n_unl_ep = 6, 48, 6900
    steps_ep = math.ceil(len(tr_idx) / bs) + math.ceil(n_unl_ep / bs)
    tot_steps = epochs * steps_ep
    warm = int(0.10 * tot_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(tot_steps - warm, 1)))
    )

    ckpt_p = PRIV / "v3_student_best.pt"
    history = []
    if ckpt_p.exists():
        print(f"  [cached] {ckpt_p.name}", flush=True)
        model.load_state_dict(torch.load(ckpt_p, map_location=DEVICE, weights_only=True))
        best_ep = -1
    else:
        best_comp, best_state, best_ep = -999.0, None, -1
        for ep in range(1, epochs + 1):
            ep_t0 = time.time()
            model.train()
            p_l = rng.permutation(len(tr_idx))
            p_u = rng.choice(len(clean_u_idx), size=n_unl_ep, replace=False)
            batches = [("L", s) for s in range(0, len(p_l), bs)] + [("U", s) for s in range(0, len(p_u), bs)]
            rng.shuffle(batches)
            loss_sum, nb = 0.0, 0
            for bi, (kind, st_i) in enumerate(batches):
                freeze_now = (ep == 1 and bi < int(0.20 * len(batches)))
                for p in bb_params:
                    p.requires_grad_(not freeze_now)
                if kind == "L":
                    li = p_l[st_i:st_i + bs]
                    gi = tr_idx[li]
                    x = torch.from_numpy(np.array(imgs_224[gi])).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                    yp = torch.from_numpy((0.35 * y_paw[gi] + 0.65 * paw_t_tr[li]) / 100.0).to(DEVICE, non_blocking=True)
                    ym = torch.from_numpy(0.50 * y_meta[gi] + 0.50 * coach_t_tr[li]).to(DEVICE, non_blocking=True)
                    ts = torch.from_numpy(sig_4tta[gi]).to(DEVICE, non_blocking=True)
                    tp = torch.from_numpy(pel_4tta[gi]).to(DEVICE, non_blocking=True)
                    w_mult = 1.0
                else:
                    ui = p_u[st_i:st_i + bs]
                    ci = clean_u_idx[ui]
                    x = torch.from_numpy(np.array(first_pixels[ci])).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                    yp = torch.from_numpy(paw_pseudo[ui] / 100.0).to(DEVICE, non_blocking=True)
                    ym = torch.from_numpy(coach_pseudo[ui]).to(DEVICE, non_blocking=True)
                    ts = torch.from_numpy(ad_sig_p1[ci]).to(DEVICE, non_blocking=True)
                    tp = torch.from_numpy(ad_pel_p1[ci]).to(DEVICE, non_blocking=True)
                    w_mult = 0.65

                # Lightweight GPU augmentations (random flip + dark-gamma jitter for dark-fur robustness!)
                if rng.random() < 0.5:
                    x = torch.flip(x, dims=[3])
                if rng.random() < 0.45:
                    gamma = float(rng.uniform(0.70, 1.45))
                    x = x.clamp(1e-4, 1.0).pow(gamma)
                xn = (x - mt) / st

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lp, la, _, ps, pp_ = model(xn, return_all=True)
                    l_paw = F.mse_loss(torch.sigmoid(lp), yp) * 18.0
                    bce = F.binary_cross_entropy_with_logits(la, ym, pos_weight=aux_pos_w_t, reduction="none")
                    l_aux = (bce * aux_col_w_t).mean() * 1.4
                    l_cos = ((1.0 - F.cosine_similarity(ps, ts)).mean() + (1.0 - F.cosine_similarity(pp_, tp)).mean()) * 1.5
                    loss = w_mult * (l_paw + l_aux + l_cos)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                sched.step()
                loss_sum += float(loss.detach().item())
                nb += 1

            rmse_v, m7_v, comp_v = eval_val_composite(model, imgs_224, va_idx, y_paw, y_meta, mt, st)
            history.append({"ep": ep, "loss": round(loss_sum / max(nb, 1), 4), "val_rmse": round(rmse_v, 4), "val_mean7_ap": round(m7_v, 4), "comp": round(comp_v, 4), "sec": round(time.time() - ep_t0, 1)})
            print(f"  Ep {ep}/{epochs} | loss={history[-1]['loss']:.4f} | val_RMSE={rmse_v:.4f} | val_AP={m7_v:.4f} | {history[-1]['sec']}s", flush=True)
            if comp_v > best_comp:
                best_comp, best_ep = comp_v, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        torch.save(best_state, ckpt_p)
        print(f"  >>> Best grouped_val epoch = {best_ep} (comp={best_comp:.4f})", flush=True)

    # 6. Extract V3 FP32 embeddings for ALL 9,912 Pawpularity images
    U_v3_1s, U_v3_2t = extract_backbone_2view(model.backbone, imgs_224, mt, st, bs=64)
    np.savez_compressed(PRIV / "v3_paw_embeddings.npz", U_1s=U_v3_1s, U_2t=U_v3_2t)

    # 7. Export V3 student backbone to INT8 ONNX (`pe_v3_grouped_int8.onnx`) + 24 MiB chunks in PUBLIC `models/encoder/`
    int8_onnx = PRIV / "pe_v3_grouped_int8.onnx"
    if not int8_onnx.exists():
        print("  Exporting V3 backbone -> INT8 ONNX (pe_v3_grouped_int8.onnx)...", flush=True)
        bb_cpu = copy.deepcopy(model.backbone).cpu().eval()
        fp32_onnx = PRIV / "pe_v3_tmp_fp32.onnx"
        torch.onnx.export(
            BrowserExportWrapper(bb_cpu, *HALF).eval(),
            torch.zeros(1, 224, 224, 3),
            fp32_onnx, input_names=["pixels"], output_names=["feat"],
            dynamo=False, opset_version=17,
        )
        q = MatMulNBitsQuantizer(onnx.load(fp32_onnx), bits=8, block_size=128, is_symmetric=True, accuracy_level=1)
        q.process()
        onnx.save(q.model.model, int8_onnx)
        fp32_onnx.unlink(missing_ok=True)
    raw_bytes = int8_onnx.read_bytes()
    enc_sha = hashlib.sha256(raw_bytes).hexdigest()
    for old_p in ENC_DIR.glob("pe-*.bin"):
        old_p.unlink()
    chunk = 24 * 1024 * 1024
    parts = []
    for off in range(0, len(raw_bytes), chunk):
        pname = f"pe-{len(parts)}.bin"
        parts.append(pname)
        (ENC_DIR / pname).write_bytes(raw_bytes[off:off + chunk])
    assert hashlib.sha256(b"".join((ENC_DIR / p).read_bytes() for p in parts)).hexdigest() == enc_sha
    (ENC_DIR / "head.json").write_text(json.dumps({"parts": parts, "bytes": len(raw_bytes), "sha256": enc_sha, "size": 224}), encoding="utf-8")
    print(f"  Exported {len(parts)} chunks ({len(raw_bytes)/1e6:.2f} MB, sha256={enc_sha[:12]}...)", flush=True)

    # 8. Full CPU INT8 ONNX evaluation on ALL `fresh_test` images (1-view default!)
    iq_p = PRIV / "paw_fresh_test_int8_embeddings.npz"
    if iq_p.exists():
        U_q_te = np.load(iq_p)["U_int8_1s"]
    else:
        import queue
        def mk_sess():
            o = ort.SessionOptions()
            o.intra_op_num_threads = 4
            return ort.InferenceSession(str(int8_onnx), o, providers=["CPUExecutionProvider"])
        sq = queue.Queue()
        for _ in range(4):
            sq.put(mk_sess())
        U_q_te = np.empty((len(te_idx), 768), dtype=np.float32)
        t_q0 = time.time()
        print(f"  Running CPU INT8 ONNX on ALL {len(te_idx):,} fresh_test images (4x4T)...", flush=True)
        done = [0]
        def q_work(k: int):
            inp = imgs_224[te_idx[k]].astype(np.float32)
            s = sq.get()
            try:
                e = s.run(None, {"pixels": inp[None]})[0][0]
            finally:
                sq.put(s)
            U_q_te[k] = unit_norm(e.astype(np.float64)).astype(np.float32)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(q_work, range(len(te_idx))):
                done[0] += 1
                if done[0] % 350 == 0 or done[0] == len(te_idx):
                    print(f"    INT8 fresh_test: {done[0]}/{len(te_idx)} ({time.time()-t_q0:.1f}s)", flush=True)
        np.savez_compressed(iq_p, U_int8_1s=U_q_te)

    # 9. Equal-Training-Budget Comparison on `fresh_test` (all fitted strictly on cv_idx = grouped_train U grouped_val!)
    def fit_eval_linear(tag, emb_all, emb_te_override=None):
        U = unit_norm(emb_all.astype(np.float64))
        best = (999.0, 0.1)
        for lam in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
            wt, bt = fit_sig_paw(U[tr_idx], y_paw[tr_idx], lam)
            rv = float(np.sqrt(np.mean((100.0 * expit(U[va_idx] @ wt + bt) - y_paw[va_idx]) ** 2)))
            if rv < best[0]:
                best = (rv, lam)
        wf, bf = fit_sig_paw(U[cv_idx], y_paw[cv_idx], best[1])
        Ute = unit_norm(emb_te_override.astype(np.float64)) if emb_te_override is not None else U[te_idx]
        p_te = 100.0 * expit(Ute @ wf + bf)
        return p_te, wf, bf, best[1], best[0]

    preds, heads = {}, {}
    summary = {}
    for nm, mat, te_ov in [
        ("v3_student_1view_int8", U_v3_1s, U_q_te),
        ("v3_student_1view_fp32", U_v3_1s, None),
        ("v3_student_2view_fp32", U_v3_2t, None),
        ("pretrained_peb_224_1view", U_pre_1s, None),
        ("frozen_pecore_l336_4tta", pel_4tta, None),
        ("frozen_siglip2_384_4tta", sig_4tta, None),
    ]:
        pt, wf, bf, lam, rv = fit_eval_linear(nm, mat, te_ov)
        preds[nm] = pt
        heads[nm] = (wf, bf, lam, rv)
        summary[nm] = {**reg_summary(y_paw[te_idx], pt), "val_rmse": round(rv, 4), "lam": lam}
        print(f"  [Equal-Budget fresh_test n={len(te_idx):,}] {nm:26s}: RMSE={summary[nm]['rmse']:.4f} | MAE={summary[nm]['mae']:.4f} | Sp={summary[nm]['spearman']:.4f} | R2={summary[nm]['r2']:.4f}", flush=True)

    # Fit coherent shared-location ordinal hurdle head on V3 1-view (zero sorting hack!)
    U_v3_d = unit_norm(U_v3_1s.astype(np.float64))
    bm_cv = bin_means_from_train(y_paw[cv_idx])
    m_ord = fit_ordinal_hurdle(U_v3_d[cv_idx], y_paw[cv_idx], lam_mu=0.02, lam_s=5.0, lam_100=0.10, steps=100)
    ord_cfg = export_ordinal_dict(m_ord, bm_cv, {"lam_mu": 0.02, "lam_s": 5.0, "lam_100": 0.10})
    Uq_d = unit_norm(U_q_te.astype(np.float64))
    ey_q, pge_q, p100_q, _ = eval_ordinal_numpy(ord_cfg, Uq_d)
    cross_q = int((np.diff(pge_q, axis=1) >= 0).any(axis=1).sum())
    assert cross_q == 0 and int((p100_q > pge_q[:, -1]).sum()) == 0
    ey_f, _, _, _ = eval_ordinal_numpy(ord_cfg, U_v3_d[te_idx])

    # Export clean PUBLIC head JSON (`models/paw_ordinal_hurdle_v3.json`)
    w1, b1, _, _ = heads["v3_student_1view_fp32"]
    w2, b2, _, _ = heads["v3_student_2view_fp32"]
    pub_paw = {
        "name": "paw_ordinal_hurdle_v3",
        "default_mode": "one_view",
        "linear_1view": {"w": [round(float(x), 10) for x in w1], "b": round(float(b1), 10)},
        "linear_2view_optional": {"w": [round(float(x), 10) for x in w2], "b": round(float(b2), 10)},
        "ordinal_hurdle_1view": ord_cfg,
        "encoder": {"parts": parts, "bytes": len(raw_bytes), "sha256": enc_sha, "size": 224},
        "monotonicity_guaranteed_by_construction": True,
    }
    (MODELS / "paw_ordinal_hurdle_v3.json").write_text(json.dumps(pub_paw, separators=(",", ":")), encoding="utf-8")

    # Paired 2,000-draw group-bootstrap 95% CIs on fresh_test
    g_te = groups[te_idx]
    y_te = y_paw[te_idx]
    audit = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "split_counts": {
            "total_rows": n,
            "grouped_train_rows": int(tr_mask.sum()),
            "grouped_val_rows": int(va_mask.sum()),
            "cv_rows_equal_budget": int(len(cv_idx)),
            "fresh_test_rows": int(te_mask.sum()),
            "reserved_holdout_rows_all_in_fresh_test": int(res_mask.sum()),
            "shared_groups_tr_va": 0, "shared_groups_tr_te": 0, "shared_groups_va_te": 0,
        },
        "pseudo_label_dedup": {"total_dev_p1": int(len(ad_sig_p1)), "kept_clean": int(len(clean_u_idx)), "excluded_cos_ge_092": int((~keep_u).sum())},
        "training_history": history,
        "best_epoch_by_grouped_val": best_ep,
        "encoder_sha256": enc_sha,
        "encoder_bytes": len(raw_bytes),
        "equal_budget_fresh_test": summary,
        "paired_95ci_fresh_test": {
            "v3_int8_minus_pretrained_peb": group_bootstrap_ci(y_te, preds["v3_student_1view_int8"], preds["pretrained_peb_224_1view"], g_te),
            "v3_int8_minus_pecore_l336": group_bootstrap_ci(y_te, preds["v3_student_1view_int8"], preds["frozen_pecore_l336_4tta"], g_te),
            "v3_int8_minus_siglip2_384": group_bootstrap_ci(y_te, preds["v3_student_1view_int8"], preds["frozen_siglip2_384_4tta"], g_te),
            "v3_2view_fp32_minus_1view_fp32": group_bootstrap_ci(y_te, preds["v3_student_2view_fp32"], preds["v3_student_1view_fp32"], g_te),
        },
        "ordinal_hurdle_1view_int8_fresh_test": {
            "ey_metrics": reg_summary(y_te, ey_q),
            "ey_fp32_metrics": reg_summary(y_te, ey_f),
            "crossing_rows": cross_q,
            "p100_above_p70": int((p100_q > pge_q[:, 13]).sum()),
            "p100_above_p95": int((p100_q > pge_q[:, -1]).sum()),
            "p70_auc": round(float(roc_auc_score(y_te >= 70, pge_q[:, 13])), 4),
            "p70_ap": round(float(average_precision_score(y_te >= 70, pge_q[:, 13])), 4),
            "p100_auc": round(float(roc_auc_score(y_te == 100, p100_q)), 4),
            "p100_ap": round(float(average_precision_score(y_te == 100, p100_q)), 4),
            "threshold_reliability": threshold_reliability_table(y_te, pge_q, p100_q),
        },
        "predicted_decile_calibration_int8_fresh_test": predicted_decile_table(y_te, preds["v3_student_1view_int8"]),
        "int8_vs_fp32_1view_fresh_test": {
            "score_mae": round(float(np.mean(np.abs(preds["v3_student_1view_int8"] - preds["v3_student_1view_fp32"]))), 6),
            "score_max": round(float(np.max(np.abs(preds["v3_student_1view_int8"] - preds["v3_student_1view_fp32"]))), 6),
            "emb_cos_mean": round(float(np.mean(np.sum(Uq_d * U_v3_d[te_idx], axis=1))), 6),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (PRIV / "paw_v3_grouped_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"DONE in {audit['elapsed_s']}s -> {PRIV / 'paw_v3_grouped_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
