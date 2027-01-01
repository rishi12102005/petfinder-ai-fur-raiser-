"""ALL123-V3 STEP 2: Group-Clean Coaching & PetOptics (<600 KiB FP16 .bin),
Dark-Fur Occlusion Dual-Gate Repair, Motion/Bokeh Blur & Face Repairs,
and Unrounded 8-Decimal FP32-vs-FP16-vs-INT8 Continuous Probability Audit.

Strict public/private separation:
  - Public distributable models ONLY -> data/review/all123_v3_offline_candidate/models/
  - Private evaluation audits ONLY  -> data/review/all123_v3_private_audits/
"""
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
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps
from scipy.special import expit
from scipy.stats import beta as beta_dist, pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    log_loss, mean_absolute_error, r2_score, roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from all123_v2_step1_verify_int8_and_licenses import unit_norm
from all123_v2_step4_quality_and_coaching import (
    NATIVE_V2_NAMES, TIP_LIST, TinyBrowserMLP, apply_bokeh_negative,
    apply_linear_motion_blur, eval_mlp_fp32, eval_mlp_mats,
    extract_pet_native_v2_from_rgb, load_fp16_mats, pack_mlp_fp16_bin,
    select_thr_wilson,
)
from all123_v3_step1_grouped_backbone_and_paw import V3StudentNet
from export_compliant_apache2_preview import META_COLS, OUTPUTS
from screen_encoders import HALF, encoder as load_pinned_encoder
from verify_run import DATA

REVIEW = DATA / "review"
PAW_DIR = DATA / "petfinder-pawpularity-score"
PAW_IMG_DIR = PAW_DIR / "train"
CAND = REVIEW / "all123_v3_offline_candidate"
MODELS = CAND / "models"
PRIV = REVIEW / "all123_v3_private_audits"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.10) -> float:
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))


def select_thr_fdr_cp(y: np.ndarray, p: np.ndarray, max_fdr: float = 0.20, alpha: float = 0.10):
    """Select lowest threshold where one-sided Clopper-Pearson upper bound on FDR (=1-prec) <= max_fdr."""
    order = np.argsort(-p, kind="stable")
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys)
    pred = np.arange(1, len(ys) + 1)
    fp = pred - tp
    best = None
    for i in range(9, len(ys)):
        if i + 1 < len(ys) and ps[i] == ps[i + 1]:
            continue
        if clopper_pearson_upper(int(fp[i]), int(pred[i]), alpha=alpha) <= max_fdr:
            best = (float(ps[i]), float(tp[i] / pred[i]), float(tp[i] / max(ys.sum(), 1)), float(clopper_pearson_upper(int(fp[i]), int(pred[i]), alpha=alpha)))
    if best is None:
        return None, 0.0, 0.0, 1.0
    return best


def main():
    t0 = time.time()
    torch.manual_seed(20261231)
    np.random.seed(20261231)
    rng = np.random.default_rng(20261231)
    print("=== ALL123-V3 STEP 2: GROUP-CLEAN COACHING, PETOPTICS, DARK-FUR OCCLUSION & UNROUNDED FP32/FP16 ===", flush=True)

    sp = np.load(PRIV / "v3_splits.npz", allow_pickle=True)
    all_ids = [str(x) for x in sp["all_ids"]]
    groups = sp["groups"]
    tr_mask, va_mask, te_mask = sp["tr_mask"].astype(bool), sp["va_mask"].astype(bool), sp["te_mask"].astype(bool)
    tr_idx, va_idx, te_idx = np.flatnonzero(tr_mask), np.flatnonzero(va_mask), np.flatnonzero(te_mask)
    cv_idx = np.flatnonzero(tr_mask | va_mask)
    id2v3_split = {all_ids[i]: (0 if tr_mask[i] else (1 if va_mask[i] else 2)) for i in range(len(all_ids))}

    paw_df = pd.read_csv(PAW_DIR / "train.csv").set_index("Id").loc[all_ids]
    y_meta = paw_df[META_COLS].to_numpy(dtype=np.int32)
    z_v3 = np.load(PRIV / "v3_paw_embeddings.npz")
    U_1s = unit_norm(z_v3["U_1s"].astype(np.float64)).astype(np.float32)
    U_q_te = unit_norm(np.load(PRIV / "paw_fresh_test_int8_embeddings.npz")["U_int8_1s"].astype(np.float64)).astype(np.float32)

    # Load V3 checkpoint (for backbone re-encoding PetOptics + packed norm/head_aux)
    bb, mv, sv = load_pinned_encoder("pe")
    mt = torch.tensor(mv, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
    st = torch.tensor(sv, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
    ckpt = torch.load(PRIV / "v3_student_best.pt", map_location="cpu", weights_only=True)
    net_full = V3StudentNet(bb, dim=768, n_aux=12, d_sig=1152, d_pel=1024).to(DEVICE)
    net_full.load_state_dict({k: v.to(DEVICE) for k, v in ckpt.items()})
    net_full.eval()

    # ---- PART 1: Re-encode PetOptics with V3 backbone & re-index STRICTLY by V3 unified groups! ----
    po_dir = REVIEW / "all4_breakthrough/lever2_petoptics_quality"
    po_imgs = np.load(po_dir / "petoptics_224_u8.npy", mmap_mode="r")
    po_tgt = np.load(po_dir / "petoptics_targets.npz")
    po_yq, po_opt = po_tgt["yq"].astype(np.float64), po_tgt["opt_f"].astype(np.float32)
    assert len(po_imgs) == len(po_yq)

    # Reconstruct exact clean ID order from all4_lever2_petoptics_quality.py
    val_npz = np.load(REVIEW / "verified_photo_tips_v2/val_predictions.npz", allow_pickle=True)
    test_npz = np.load(REVIEW / "verified_photo_tips_v2/test_predictions.npz", allow_pickle=True)
    old_val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    old_test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    p_raw = pd.read_csv(PAW_DIR / "train.csv").set_index("Id")
    old_tr_ids = [pid for pid in p_raw.index if pid not in set(old_val_ids) and pid not in set(old_test_ids)]
    po_ids = (
        [pid for pid in old_tr_ids if p_raw.loc[pid, "Blur"] == 0 and p_raw.loc[pid, "Collage"] == 0]
        + [pid for pid in old_val_ids if p_raw.loc[pid, "Blur"] == 0 and p_raw.loc[pid, "Collage"] == 0]
        + [pid for pid in old_test_ids if p_raw.loc[pid, "Blur"] == 0 and p_raw.loc[pid, "Collage"] == 0]
    )
    assert len(po_ids) == len(po_yq)
    po_split = np.array([id2v3_split[pid] for pid in po_ids], dtype=int)
    po_tr, po_va, po_te = po_split == 0, po_split == 1, po_split == 2
    po_cv = po_tr | po_va

    po_emb_p = PRIV / "v3_petoptics_U.npy"
    if po_emb_p.exists():
        po_U = np.load(po_emb_p)
    else:
        po_U = np.empty((len(po_imgs), 768), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(po_imgs), 64):
                x = torch.from_numpy(np.array(po_imgs[s:s + 64])).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    fe = net_full.backbone((x - mt) / st)
                po_U[s:s + len(x)] = F.normalize(fe.float(), dim=-1).cpu().numpy()
        np.save(po_emb_p, po_U)

    po_X = np.hstack([po_U, po_opt])
    sc_po_tr = StandardScaler().fit(po_X[po_tr])
    Xpo_tr = torch.from_numpy(sc_po_tr.transform(po_X[po_tr]).astype(np.float32)).to(DEVICE)
    Xpo_va = torch.from_numpy(sc_po_tr.transform(po_X[po_va]).astype(np.float32)).to(DEVICE)
    ypo_tr = torch.from_numpy((po_yq[po_tr] / 100.0).astype(np.float32)).to(DEVICE)
    torch.manual_seed(42)
    net_po_sel = TinyBrowserMLP(po_X.shape[1], 152, 1).to(DEVICE)
    opt_po = torch.optim.AdamW(net_po_sel.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched_po = torch.optim.lr_scheduler.CosineAnnealingLR(opt_po, T_max=50)
    best_po_r, best_po_ep = 999.0, 20
    for ep in range(50):
        net_po_sel.train()
        perm = torch.randperm(len(Xpo_tr), device=DEVICE)
        for s in range(0, len(Xpo_tr), 128):
            bi = perm[s:s + 128]
            opt_po.zero_grad(set_to_none=True)
            out = torch.sigmoid(net_po_sel(Xpo_tr[bi]).squeeze(-1))
            (F.mse_loss(out, ypo_tr[bi]) + 0.15 * F.l1_loss(out, ypo_tr[bi])).backward()
            opt_po.step()
        sched_po.step()
        net_po_sel.eval()
        with torch.no_grad():
            pv = (torch.sigmoid(net_po_sel(Xpo_va).squeeze(-1)) * 100.0).cpu().numpy()
        r = float(np.sqrt(np.mean((pv - po_yq[po_va]) ** 2)))
        if r < best_po_r:
            best_po_r, best_po_ep = r, ep + 1

    sc_po = StandardScaler().fit(po_X[po_cv])
    Xpo_cv = torch.from_numpy(sc_po.transform(po_X[po_cv]).astype(np.float32)).to(DEVICE)
    ypo_cv = torch.from_numpy((po_yq[po_cv] / 100.0).astype(np.float32)).to(DEVICE)
    torch.manual_seed(42)
    net_po = TinyBrowserMLP(po_X.shape[1], 152, 1).to(DEVICE)
    opt_po2 = torch.optim.AdamW(net_po.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched_po2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_po2, T_max=50)
    for _ in range(best_po_ep):
        net_po.train()
        perm = torch.randperm(len(Xpo_cv), device=DEVICE)
        for s in range(0, len(Xpo_cv), 128):
            bi = perm[s:s + 128]
            opt_po2.zero_grad(set_to_none=True)
            out = torch.sigmoid(net_po(Xpo_cv[bi]).squeeze(-1))
            (F.mse_loss(out, ypo_cv[bi]) + 0.15 * F.l1_loss(out, ypo_cv[bi])).backward()
            opt_po2.step()
        sched_po2.step()
    net_po.eval()
    po_bin = MODELS / "petoptics_v3_mlp_fp16.bin"
    po_meta_p = MODELS / "petoptics_v3_mlp_meta.json"
    po_bytes, _ = pack_mlp_fp16_bin(net_po, sc_po, po_bin, po_meta_p)
    po_mats, _ = load_fp16_mats(po_bin, po_meta_p)
    po_lg32 = eval_mlp_fp32(net_po, sc_po, po_X[po_te]).squeeze(-1)
    po_lg16 = eval_mlp_mats(po_mats, po_X[po_te]).squeeze(-1)
    po_p32, po_p16 = 100.0 * expit(po_lg32), 100.0 * expit(po_lg16)
    y_po_te = po_yq[po_te]
    po_unrounded = {
        "n_fresh_test": int(po_te.sum()),
        "val_selected_epoch": best_po_ep,
        "role_disclaimer": "Synthetic optical-degradation fidelity estimator ONLY — NOT general perceived human quality (KonIQ-10k test500 Sp=0.2540, LIVEC 400 Sp=0.1127).",
        "fp32": {"rmse": round(float(np.sqrt(np.mean((po_p32 - y_po_te) ** 2))), 6), "mae": round(float(mean_absolute_error(y_po_te, po_p32)), 6), "r2": round(float(r2_score(y_po_te, po_p32)), 6), "spearman": round(float(spearmanr(y_po_te, po_p32).statistic), 6)},
        "fp16": {"rmse": round(float(np.sqrt(np.mean((po_p16 - y_po_te) ** 2))), 6), "mae": round(float(mean_absolute_error(y_po_te, po_p16)), 6), "r2": round(float(r2_score(y_po_te, po_p16)), 6), "spearman": round(float(spearmanr(y_po_te, po_p16).statistic), 6)},
        "mean_abs_score_diff": round(float(np.mean(np.abs(po_p32 - po_p16))), 8),
        "p95_abs_score_diff": round(float(np.percentile(np.abs(po_p32 - po_p16), 95)), 8),
        "max_abs_score_diff": round(float(np.max(np.abs(po_p32 - po_p16))), 8),
        "max_abs_logit_diff": round(float(np.max(np.abs(po_lg32 - po_lg16))), 8),
    }
    print(f"  [PetOptics V3 {po_bytes/1024:.1f} KiB, n={int(po_te.sum())}] FP32={po_unrounded['fp32']['rmse']:.6f} vs FP16={po_unrounded['fp16']['rmse']:.6f} | max_diff={po_unrounded['max_abs_score_diff']:.8f}", flush=True)

    # ---- PART 2: Group-Clean 1-View Coaching MLP + Dark-Fur Occlusion Dual-Gate + Motion/Bokeh Blur ----
    nat3x3 = np.load(REVIEW / "unconstrained_upgrade/paw_native_3x3_features.npz")["X"].astype(np.float32)
    nat_v2 = np.load(REVIEW / "all123_v2_offline_candidate/audits/paw_native_v2_features.npz")["X"].astype(np.float32)

    # Re-fit native motion/defocus/bokeh detector strictly on sharp `grouped_train` photos!
    blur_col = META_COLS.index("Blur")
    sharp_tr = tr_idx[y_meta[tr_idx, blur_col] == 0]
    pick_aug = rng.choice(sharp_tr, size=min(450, len(sharp_tr)), replace=False)
    aug_seeds = [(int(idx), int(rng.integers(5, 17) | 1), float(rng.uniform(0, 180)), float(rng.uniform(2.0, 5.0)), float(rng.uniform(4.0, 8.0))) for idx in pick_aug]
    def _do_aug(args):
        idx, mlen, mang, drad, brad = args
        with Image.open(PAW_IMG_DIR / f"{all_ids[idx]}.jpg") as im:
            pil = ImageOps.exif_transpose(im).convert("RGB")
            w, h = pil.size
            if max(w, h) > 512:
                sc = 512.0 / max(w, h)
                pil = pil.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.Resampling.BILINEAR)
            rgb = np.asarray(pil, dtype=np.uint8)
        mb = apply_linear_motion_blur(rgb, mlen, mang)
        df_img = np.asarray(pil.filter(ImageFilter.GaussianBlur(radius=drad)), dtype=np.uint8)
        bk = apply_bokeh_negative(rgb, radius=brad)
        return [extract_pet_native_v2_from_rgb(mb), extract_pet_native_v2_from_rgb(df_img), extract_pet_native_v2_from_rgb(bk)]
    ax_list, ay_list = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for triple in pool.map(_do_aug, aug_seeds):
            ax_list.extend(triple)
            ay_list.extend([1, 1, 0])
    X_mb_tr = np.vstack([nat_v2[tr_idx], np.stack(ax_list, axis=0).astype(np.float32)])
    y_mb_tr = np.concatenate([y_meta[tr_idx, blur_col], np.array(ay_list, dtype=np.int32)])
    sc_mb = StandardScaler().fit(X_mb_tr)
    clf_mb = LogisticRegression(C=0.5, max_iter=500).fit(sc_mb.transform(X_mb_tr), y_mb_tr)
    nat_blur_lg_all = clf_mb.decision_function(sc_mb.transform(nat_v2))

    # Build 1-view default Coaching MLP (814 -> 176 -> 12) + packed V3 norm & head_aux!
    X_coach = np.hstack([U_1s, nat3x3, nat_v2])
    X_coach_q_te = np.hstack([U_q_te, nat3x3[te_idx], nat_v2[te_idx]])
    # Class-balanced weights for Blur & not_Face inside Coaching MLP too!
    pos_r = np.clip(y_meta[tr_idx].mean(axis=0), 0.02, 0.98)
    pw_c = np.ones(12, dtype=np.float32)
    pw_c[blur_col] = float(np.clip((1.0 - pos_r[blur_col]) / pos_r[blur_col], 1.0, 3.0))
    pw_ct = torch.from_numpy(pw_c).to(DEVICE)

    sc_c = StandardScaler().fit(X_coach[tr_idx])
    Xc_tr = torch.from_numpy(sc_c.transform(X_coach[tr_idx]).astype(np.float32)).to(DEVICE)
    Xc_va = torch.from_numpy(sc_c.transform(X_coach[va_idx]).astype(np.float32)).to(DEVICE)
    Yc_tr = torch.from_numpy(y_meta[tr_idx].astype(np.float32)).to(DEVICE)
    torch.manual_seed(42)
    net_c = TinyBrowserMLP(X_coach.shape[1], 176, 12).to(DEVICE)
    opt_c = torch.optim.AdamW(net_c.parameters(), lr=1.0e-3, weight_decay=2.5e-2)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=34)
    best_ap, best_st = -1.0, None
    for ep in range(34):
        net_c.train()
        perm = torch.randperm(len(Xc_tr), device=DEVICE)
        for s in range(0, len(Xc_tr), 128):
            bi = perm[s:s + 128]
            opt_c.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(net_c(Xc_tr[bi] + 0.05 * torch.randn_like(Xc_tr[bi])), Yc_tr[bi], pos_weight=pw_ct).backward()
            opt_c.step()
        sched_c.step()
        if ep >= 8:
            net_c.eval()
            with torch.no_grad():
                pv = torch.sigmoid(net_c(Xc_va)).cpu().numpy()
            aps = [average_precision_score((y_meta[va_idx, META_COLS.index(col)] == bad).astype(int), pv[:, META_COLS.index(col)] if bad == 1 else 1.0 - pv[:, META_COLS.index(col)]) for col, bad in TIP_LIST]
            if float(np.mean(aps)) > best_ap:
                best_ap = float(np.mean(aps))
                best_st = {k: v.detach().cpu().clone() for k, v in net_c.state_dict().items()}
    net_c.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
    net_c.eval()

    ns_extras = [
        ("ns_ln_w", ckpt["norm.weight"].numpy()),
        ("ns_ln_b", ckpt["norm.bias"].numpy()),
        ("ns_aux_w", ckpt["head_aux.weight"].numpy()),
        ("ns_aux_b", ckpt["head_aux.bias"].numpy()),
    ]
    c_bin = MODELS / "coaching_v3_mlp_fp16.bin"
    c_meta_p = MODELS / "coaching_v3_mlp_meta.json"
    c_bytes, c_meta = pack_mlp_fp16_bin(net_c, sc_c, c_bin, c_meta_p, extra_arrays=ns_extras)
    c_mats, _ = load_fp16_mats(c_bin, c_meta_p)
    aux_total_kib = (c_bytes + po_bytes) / 1024.0
    assert aux_total_kib < 600.0, f"Combined FP16 .bin exceeded 600 KiB: {aux_total_kib:.2f}"
    print(f"  [FP16 Bin Size] coaching={c_bytes/1024:.2f} + petoptics={po_bytes/1024:.2f} = {aux_total_kib:.2f} KiB (<600 KiB)", flush=True)

    def ns_aux_32(U_in):
        u = U_in.astype(np.float64)
        ul = ((u - u.mean(1, keepdims=True)) / np.sqrt(u.var(1, keepdims=True) + 1e-8)) * ckpt["norm.weight"].numpy().astype(np.float64) + ckpt["norm.bias"].numpy().astype(np.float64)
        return ul @ ckpt["head_aux.weight"].numpy().astype(np.float64).T + ckpt["head_aux.bias"].numpy().astype(np.float64)

    def ns_aux_16(U_in):
        u = U_in.astype(np.float64)
        ul = ((u - u.mean(1, keepdims=True)) / np.sqrt(u.var(1, keepdims=True) + 1e-8)) * c_mats["ns_ln_w"] + c_mats["ns_ln_b"]
        return ul @ c_mats["ns_aux_w"].T + c_mats["ns_aux_b"]

    zm_va32, zm_te32 = eval_mlp_fp32(net_c, sc_c, X_coach[va_idx]), eval_mlp_fp32(net_c, sc_c, X_coach[te_idx])
    zm_va16, zm_te16 = eval_mlp_mats(c_mats, X_coach[va_idx]), eval_mlp_mats(c_mats, X_coach[te_idx])
    zm_q16 = eval_mlp_mats(c_mats, X_coach_q_te)
    zn_va32, zn_te32 = ns_aux_32(U_1s[va_idx]), ns_aux_32(U_1s[te_idx])
    zn_va16, zn_te16 = ns_aux_16(U_1s[va_idx]), ns_aux_16(U_1s[te_idx])
    zn_q16 = ns_aux_16(U_q_te)

    # Blend weights selected STRICTLY on grouped_val!
    tip_bad_map = dict(TIP_LIST)
    blend_alpha = {}
    z_va16, z_te32, z_te16, z_q16 = np.zeros_like(zm_va16), np.zeros_like(zm_te32), np.zeros_like(zm_te16), np.zeros_like(zm_q16)
    for ci, col in enumerate(META_COLS):
        bad = tip_bad_map.get(col, 1)
        yv = (y_meta[va_idx, ci] == bad).astype(int)
        best_a = (-1.0, 0.0)
        if yv.min() != yv.max():
            for a_try in (0.0, 0.25, 0.5, 0.75, 1.0):
                zv = a_try * zn_va16[:, ci] + (1.0 - a_try) * zm_va16[:, ci]
                pv = expit(zv) if bad == 1 else (1.0 - expit(zv))
                ap_v = float(average_precision_score(yv, pv))
                if ap_v > best_a[0]:
                    best_a = (ap_v, a_try)
        a = float(best_a[1])
        blend_alpha[col] = a
        z_va16[:, ci] = a * zn_va16[:, ci] + (1.0 - a) * zm_va16[:, ci]
        z_te32[:, ci] = a * zn_te32[:, ci] + (1.0 - a) * zm_te32[:, ci]
        z_te16[:, ci] = a * zn_te16[:, ci] + (1.0 - a) * zm_te16[:, ci]
        z_q16[:, ci] = a * zn_q16[:, ci] + (1.0 - a) * zm_q16[:, ci]

    # ---- Dark-Fur Occlusion Luminance-Interaction Calibrator + Dual Threshold Gate! ----
    occ_ci = META_COLS.index("Occlusion")
    luma_i, dark_i, sh_e_i = NATIVE_V2_NAMES.index("inner_luma_mean"), NATIVE_V2_NAMES.index("dark_frac_018"), NATIVE_V2_NAMES.index("shadow_edge_density")
    def occ_feats(z_occ, nv2):
        return np.column_stack([z_occ, nv2[:, luma_i], nv2[:, dark_i], nv2[:, sh_e_i], z_occ * nv2[:, dark_i]])
    O_va = occ_feats(z_va16[:, occ_ci], nat_v2[va_idx])
    y_occ_va = (y_meta[va_idx, occ_ci] == 1).astype(int)
    sc_occ = StandardScaler().fit(O_va)
    # 5-fold grouped OOF inside grouped_val for dark-fur threshold selection
    gkf_v = GroupKFold(n_splits=5)
    oof_occ_va = np.zeros(len(va_idx))
    for otr, ova in gkf_v.split(O_va, y_occ_va, groups[va_idx]):
        m_o = LogisticRegression(C=0.3, max_iter=400).fit(sc_occ.transform(O_va[otr]), y_occ_va[otr])
        oof_occ_va[ova] = m_o.predict_proba(sc_occ.transform(O_va[ova]))[:, 1]
    clf_occ = LogisticRegression(C=0.3, max_iter=400).fit(sc_occ.transform(O_va), y_occ_va)
    p_occ_te32 = clf_occ.predict_proba(sc_occ.transform(occ_feats(z_te32[:, occ_ci], nat_v2[te_idx])))[:, 1]
    p_occ_te16 = clf_occ.predict_proba(sc_occ.transform(occ_feats(z_te16[:, occ_ci], nat_v2[te_idx])))[:, 1]
    p_occ_q16 = clf_occ.predict_proba(sc_occ.transform(occ_feats(z_q16[:, occ_ci], nat_v2[te_idx])))[:, 1]

    dark_q20_thr = float(np.quantile(nat_v2[cv_idx, luma_i], 0.20))
    dark_va = nat_v2[va_idx, luma_i] <= dark_q20_thr
    dark_te = nat_v2[te_idx, luma_i] <= dark_q20_thr
    thr_occ_glob, _, _, _ = select_thr_fdr_cp(y_occ_va, oof_occ_va, max_fdr=0.20, alpha=0.10)
    thr_occ_dark, _, _, _ = select_thr_fdr_cp(y_occ_va[dark_va], oof_occ_va[dark_va], max_fdr=0.20, alpha=0.15)
    if thr_occ_dark is None:
        thr_occ_dark = min(0.95, (thr_occ_glob or 0.5) + 0.15)

    # ---- Blur Fusion Calibrator (grouped_val OOF!) ----
    y_bl_va = (y_meta[va_idx, blur_col] == 1).astype(int)
    B_va = np.column_stack([z_va16[:, blur_col], nat_blur_lg_all[va_idx], nat_v2[va_idx]])
    sc_b = StandardScaler().fit(B_va)
    oof_bl_va = np.zeros(len(va_idx))
    for btr, bva in gkf_v.split(B_va, y_bl_va, groups[va_idx]):
        mb = LogisticRegression(C=0.1, max_iter=400).fit(sc_b.transform(B_va[btr]), y_bl_va[btr])
        oof_bl_va[bva] = mb.predict_proba(sc_b.transform(B_va[bva]))[:, 1]
    clf_b = LogisticRegression(C=0.1, max_iter=400).fit(sc_b.transform(B_va), y_bl_va)
    p_bl_te32 = clf_b.predict_proba(sc_b.transform(np.column_stack([z_te32[:, blur_col], nat_blur_lg_all[te_idx], nat_v2[te_idx]])))[:, 1]
    p_bl_te16 = clf_b.predict_proba(sc_b.transform(np.column_stack([z_te16[:, blur_col], nat_blur_lg_all[te_idx], nat_v2[te_idx]])))[:, 1]
    p_bl_q16 = clf_b.predict_proba(sc_b.transform(np.column_stack([z_q16[:, blur_col], nat_blur_lg_all[te_idx], nat_v2[te_idx]])))[:, 1]

    # ---- Unrounded 8-Decimal FP32-vs-FP16-vs-INT8 Audit on fresh_test! ----
    tips_audit = {}
    litter_te = paw_df["Group"].to_numpy()[te_idx] == 1
    for col, bad in TIP_LIST:
        ci = META_COLS.index(col)
        yv = (y_meta[va_idx, ci] == bad).astype(int)
        yt = (y_meta[te_idx, ci] == bad).astype(int)
        if col == "Blur":
            pv, p32, p16, pq16 = oof_bl_va, p_bl_te32, p_bl_te16, p_bl_q16
            l32, l16 = np.log(np.clip(p32, 1e-7, 1 - 1e-7) / (1 - np.clip(p32, 1e-7, 1 - 1e-7))), np.log(np.clip(p16, 1e-7, 1 - 1e-7) / (1 - np.clip(p16, 1e-7, 1 - 1e-7)))
        elif col == "Occlusion":
            pv, p32, p16, pq16 = oof_occ_va, p_occ_te32, p_occ_te16, p_occ_q16
            l32, l16 = np.log(np.clip(p32, 1e-7, 1 - 1e-7) / (1 - np.clip(p32, 1e-7, 1 - 1e-7))), np.log(np.clip(p16, 1e-7, 1 - 1e-7) / (1 - np.clip(p16, 1e-7, 1 - 1e-7)))
        else:
            pv = expit(z_va16[:, ci]) if bad == 1 else (1.0 - expit(z_va16[:, ci]))
            p32 = expit(z_te32[:, ci]) if bad == 1 else (1.0 - expit(z_te32[:, ci]))
            p16 = expit(z_te16[:, ci]) if bad == 1 else (1.0 - expit(z_te16[:, ci]))
            pq16 = expit(z_q16[:, ci]) if bad == 1 else (1.0 - expit(z_q16[:, ci]))
            l32 = z_te32[:, ci] if bad == 1 else -z_te32[:, ci]
            l16 = z_te16[:, ci] if bad == 1 else -z_te16[:, ci]

        thr80, vp, vr, _ = select_thr_fdr_cp(yv, pv, max_fdr=0.20, alpha=0.10)
        thr70, _, _, _ = select_thr_fdr_cp(yv, pv, max_fdr=0.30, alpha=0.10)
        if col == "Occlusion":
            thr80 = thr_occ_glob
            h_fp32 = np.where(dark_te, p32 >= thr_occ_dark, p32 >= (thr80 or 0.5))
            h_fp16 = np.where(dark_te, p16 >= thr_occ_dark, p16 >= (thr80 or 0.5))
            h_q16 = np.where(dark_te, pq16 >= thr_occ_dark, pq16 >= (thr80 or 0.5))
        else:
            h_fp32 = p32 >= (thr80 if thr80 is not None else 1.1)
            h_fp16 = p16 >= (thr80 if thr80 is not None else 1.1)
            h_q16 = pq16 >= (thr80 if thr80 is not None else 1.1)

        def m_of(p_arr, h_arr):
            tn, fp, fn, tp = confusion_matrix(yt, h_arr.astype(int), labels=[0, 1]).ravel()
            return {
                "ap": round(float(average_precision_score(yt, p_arr)), 6),
                "auc": round(float(roc_auc_score(yt, p_arr)), 6),
                "log_loss": round(float(log_loss(yt, np.clip(p_arr, 1e-7, 1 - 1e-7), labels=[0, 1])), 8),
                "brier": round(float(brier_score_loss(yt, p_arr)), 8),
                "prec": round(float(tp / max(tp + fp, 1)), 6),
                "rec": round(float(tp / max(tp + fn, 1)), 6),
                "fpr": round(float(fp / max(fp + tn, 1)), 6),
            }

        m32, m16, mq16 = m_of(p32, h_fp32), m_of(p16, h_fp16), m_of(pq16, h_q16)
        prob_diff = np.abs(p32 - p16)
        q_diff = np.abs(pq16 - p16)
        sub_dark = {"n": int(dark_te.sum()), "pos": int(yt[dark_te].sum()), "prec": round(float(yt[dark_te & h_q16].mean()), 4) if (dark_te & h_q16).sum() else None, "rec": round(float(h_q16[dark_te & (yt == 1)].mean()), 4) if (dark_te & (yt == 1)).sum() else None}
        tips_audit[col] = {
            "thr_p80_default": round(float(thr80), 6) if thr80 is not None else None,
            "thr_p70_advisory": round(float(thr70), 6) if thr70 is not None else None,
            "dark_coat_thr": round(float(thr_occ_dark), 6) if col == "Occlusion" else None,
            "fp32": m32, "fp16": m16, "int8_fp16": mq16,
            "fp32_vs_fp16": {
                "mean_abs_prob_diff": round(float(prob_diff.mean()), 8),
                "p95_abs_prob_diff": round(float(np.percentile(prob_diff, 95)), 8),
                "max_abs_prob_diff": round(float(prob_diff.max()), 8),
                "max_abs_logit_diff": round(float(np.max(np.abs(l32 - l16))), 8),
                "decision_flips": int((h_fp32 != h_fp16).sum()),
            },
            "int8_vs_fp32_prob_mae": round(float(q_diff.mean()), 6),
            "dark_fur_slice_int8": sub_dark,
        }
        print(f"  [Tip {col:9s}] INT8+FP16 AP={mq16['ap']:.4f} Prec={100*mq16['prec']:5.1f}% Rec={100*mq16['rec']:5.1f}% | dark_prec={sub_dark['prec']} | fp32-fp16 max={prob_diff.max():.8f} flips={int((h_fp32!=h_fp16).sum())}", flush=True)

    c_meta["blend_alpha_ns"] = blend_alpha
    c_meta["native_v2_names"] = NATIVE_V2_NAMES
    c_meta["dark_coat_luma_threshold"] = round(dark_q20_thr, 6)
    c_meta["occlusion_dual_gate"] = {
        "mean": [round(float(x), 8) for x in sc_occ.mean_],
        "std": [round(float(x), 8) for x in sc_occ.scale_],
        "w": [round(float(x), 8) for x in clf_occ.coef_[0]],
        "b": round(float(clf_occ.intercept_[0]), 8),
        "thr_global": round(float(thr_occ_glob or 0.5), 6),
        "thr_dark_coat": round(float(thr_occ_dark), 6),
    }
    c_meta["blur_calibrator_v3"] = {
        "motion_bokeh_mean": [round(float(x), 8) for x in sc_mb.mean_],
        "motion_bokeh_std": [round(float(x), 8) for x in sc_mb.scale_],
        "motion_bokeh_w": [round(float(x), 8) for x in clf_mb.coef_[0]],
        "motion_bokeh_b": round(float(clf_mb.intercept_[0]), 8),
        "fusion_mean": [round(float(x), 8) for x in sc_b.mean_],
        "fusion_std": [round(float(x), 8) for x in sc_b.scale_],
        "fusion_w": [round(float(x), 8) for x in clf_b.coef_[0]],
        "fusion_b": round(float(clf_b.intercept_[0]), 8),
        "thr_p80": tips_audit["Blur"]["thr_p80_default"],
        "thr_p70": tips_audit["Blur"]["thr_p70_advisory"],
    }
    c_meta["tips_thresholds"] = {col: tips_audit[col]["thr_p80_default"] for col, _ in TIP_LIST}
    c_meta_p.write_text(json.dumps(c_meta, indent=2), encoding="utf-8")

    # Save clean PUBLIC photo_model.json (linear heads W[0..12] fitted strictly on grouped_train!)
    pub_paw = json.loads((MODELS / "paw_ordinal_hurdle_v3.json").read_text(encoding="utf-8"))
    W = np.zeros((13, 768), dtype=np.float64)
    b = np.zeros(13, dtype=np.float64)
    W[0], b[0] = np.asarray(pub_paw["linear_1view"]["w"]), float(pub_paw["linear_1view"]["b"])
    for ci, col in enumerate(META_COLS):
        clf_l = LogisticRegression(C=0.3, max_iter=400).fit(U_1s[tr_idx], y_meta[tr_idx, ci])
        W[ci + 1], b[ci + 1] = clf_l.coef_[0], float(clf_l.intercept_[0])
    pub_photo = {
        "version": 3,
        "preprocess": "whole-photo-area-224-v1",
        "default_mode": "one_view",
        "license": "100% Apache-2.0 (V3 group-clean PE-Core-B-16 INT8 rebuilt on grouped_train only)",
        "outputs": OUTPUTS[:13],
        "encoder": pub_paw["encoder"],
        "pecore_heads": {
            "weights": [[round(float(x), 8) for x in row] for row in W],
            "biases": [round(float(x), 8) for x in b],
        },
        "aux_bins_kib": round(aux_total_kib, 2),
        "petoptics_role": "synthetic_degradation_estimator_only",
    }
    (MODELS / "photo_model.json").write_text(json.dumps(pub_photo, separators=(",", ":")), encoding="utf-8")

    rep = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "aux_fp16_bin_sizes_kib": {"coaching_v3": round(c_bytes / 1024.0, 2), "petoptics_v3": round(po_bytes / 1024.0, 2), "combined": round(aux_total_kib, 2)},
        "petoptics_unrounded_audit": po_unrounded,
        "coaching_mean_7tip": {
            "fp32": {k: round(float(np.mean([tips_audit[c]["fp32"][k] for c, _ in TIP_LIST])), 6) for k in ("ap", "prec", "rec", "log_loss", "brier")},
            "fp16": {k: round(float(np.mean([tips_audit[c]["fp16"][k] for c, _ in TIP_LIST])), 6) for k in ("ap", "prec", "rec", "log_loss", "brier")},
            "int8_fp16": {k: round(float(np.mean([tips_audit[c]["int8_fp16"][k] for c, _ in TIP_LIST])), 6) for k in ("ap", "prec", "rec", "log_loss", "brier")},
        },
        "tips_unrounded_audit": tips_audit,
        "external_transfer_disclaimer": "Zero external pet-tip transfer claims are made without blinded human-adjudicated pet labels.",
        "elapsed_s": round(time.time() - t0, 1),
    }
    (PRIV / "coaching_and_quality_v3_audit.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"DONE in {rep['elapsed_s']}s -> mean7 INT8+FP16 AP={rep['coaching_mean_7tip']['int8_fp16']['ap']:.4f} Prec={100*rep['coaching_mean_7tip']['int8_fp16']['prec']:.1f}% Rec={100*rep['coaching_mean_7tip']['int8_fp16']['rec']:.1f}%", flush=True)


if __name__ == "__main__":
    main()
