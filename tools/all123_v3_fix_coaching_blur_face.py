"""ALL123-V3.1 COACHING REPAIR: Fix Blur Abstention (0% -> Real Recall at >=80% Prec)
and Lift Face / Eyes Recall via Native Full-Res Pet-Region Sharpness + Bokeh Features
and 5-Fold Grouped OOF Calibration Across ALL 7,268 CV Rows (Zero fresh_test Overlap).

Preserves:
  - Combined coaching_v3_mlp_fp16.bin + petoptics_v3_mlp_fp16.bin < 600 KiB
  - Dark-fur Occlusion dual-gate (>=80% dark-coat precision)
  - Unrounded 8-decimal FP32 vs FP16 vs INT8 audit (0 decision flips target)
  - Strict public/private separation (no .npz/.npy/PetIDs in public models/)
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    log_loss, roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from all123_v2_step1_verify_int8_and_licenses import unit_norm
from all123_v2_step4_quality_and_coaching import (
    NATIVE_V2_NAMES, TIP_LIST, TinyBrowserMLP, eval_mlp_fp32, eval_mlp_mats,
    load_fp16_mats, pack_mlp_fp16_bin,
)
from all123_v3_step2_coaching_and_quality import clopper_pearson_upper, select_thr_fdr_cp
from export_compliant_apache2_preview import META_COLS
from verify_run import DATA

REVIEW = DATA / "review"
PAW_DIR = DATA / "petfinder-pawpularity-score"
PAW_IMG_DIR = PAW_DIR / "train"
CAND = REVIEW / "all123_v3_offline_candidate"
MODELS = CAND / "models"
PRIV = REVIEW / "all123_v3_private_audits"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FULLRES_BLUR_NAMES = [
    "fr_center_lap_log", "fr_border_lap_log", "fr_center_border_lap_ratio",
    "fr_tile_lap_p90_log", "fr_tile_lap_p50_log", "fr_tile_lap_max_p50_ratio",
    "fr_tenengrad_mean_log", "fr_tenengrad_p90_log", "fr_tenengrad_cb_ratio",
    "fr_motion_aniso_log", "fr_fft_hi_ratio", "fr_fft_mid_ratio",
    "fr_log_pixels", "fr_lap_to_noise",
]


def extract_fullres_sharpness_one(path: Path) -> np.ndarray:
    """Fast native-resolution sharpness & bokeh-vs-blur cues (ZERO pre-downscale!)."""
    with Image.open(path) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32) / 255.0

    # Native center-50% crop (never downscaled!)
    y0, y1 = h // 4, max(h // 4 + 8, h - h // 4)
    x0, x1 = w // 4, max(w // 4 + 8, w - w // 4)
    center = gray[y0:y1, x0:x1]

    lap_full = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    lap_c = lap_full[y0:y1, x0:x1]
    c_lap = float(np.var(lap_c))
    # Border mask
    b_mask = np.ones((h, w), dtype=bool)
    b_mask[y0:y1, x0:x1] = False
    b_lap = float(np.var(lap_full[b_mask])) if b_mask.any() else c_lap

    # 4x4 spatial tile Laplacian variances (high p90/p50 = sharp pet with bokeh background!)
    tiles = []
    th, tw = max(1, h // 4), max(1, w // 4)
    for r in range(4):
        for c in range(4):
            patch = lap_full[r * th:min(h, (r + 1) * th), c * tw:min(w, (c + 1) * tw)]
            if patch.size >= 16:
                tiles.append(float(np.var(patch)))
    t_arr = np.asarray(tiles if tiles else [c_lap], dtype=np.float64)
    t_p90 = float(np.percentile(t_arr, 90))
    t_p50 = float(np.median(t_arr))
    t_max = float(np.max(t_arr))

    # Tenengrad Sobel energy & directional motion-blur anisotropy on native center
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    g2 = gx * gx + gy * gy
    g2_c = g2[y0:y1, x0:x1]
    ten_mean = float(np.mean(g2_c))
    ten_p90 = float(np.percentile(g2_c, 90))
    ten_b = float(np.mean(g2[b_mask])) if b_mask.any() else ten_mean
    gx_e = float(np.mean(np.abs(gx[y0:y1, x0:x1]))) + 1e-6
    gy_e = float(np.mean(np.abs(gy[y0:y1, x0:x1]))) + 1e-6
    aniso = max(gx_e, gy_e) / min(gx_e, gy_e)

    # Native 1:1 256x256 center crop radial FFT high/mid-frequency energy ratio
    ch, cw = center.shape
    sz = min(256, ch, cw)
    cy, cx = (ch - sz) // 2, (cw - sz) // 2
    crop = center[cy:cy + sz, cx:cx + sz]
    crop = crop - float(crop.mean())
    mag = np.abs(np.fft.fftshift(np.fft.fft2(crop))) ** 2
    yy, xx = np.ogrid[:sz, :sz]
    rad = np.sqrt((yy - sz / 2.0) ** 2 + (xx - sz / 2.0) ** 2) / max(sz / 2.0, 1.0)
    tot_e = float(mag[rad >= 0.05].sum()) + 1e-9
    hi_ratio = float(mag[(rad >= 0.45) & (rad <= 0.95)].sum()) / tot_e
    mid_ratio = float(mag[(rad >= 0.18) & (rad < 0.45)].sum()) / tot_e

    # Median absolute local residual noise vs Laplacian signal
    med = cv2.medianBlur(center, 3)
    noise = float(np.mean(np.abs(center - med))) + 1e-4

    return np.array([
        np.log1p(c_lap * 1e4),
        np.log1p(b_lap * 1e4),
        np.log1p(c_lap * 1e4) - np.log1p(b_lap * 1e4),
        np.log1p(t_p90 * 1e4),
        np.log1p(t_p50 * 1e4),
        np.log1p(t_max * 1e4) - np.log1p(t_p50 * 1e4),
        np.log1p(ten_mean * 1e3),
        np.log1p(ten_p90 * 1e3),
        np.log1p(ten_mean * 1e3) - np.log1p(ten_b * 1e3),
        np.log(aniso),
        hi_ratio,
        mid_ratio,
        np.log1p(float(h * w)),
        np.log1p((c_lap * 1e4) / noise),
    ], dtype=np.float32)


def get_fullres_sharpness_cache(all_ids: list[str]) -> np.ndarray:
    cache = PRIV / "paw_fullres_sharpness_14.npz"
    if cache.exists():
        arr = np.load(cache)["X"]
        if len(arr) == len(all_ids):
            print(f"  [cached] {cache.name} {arr.shape}", flush=True)
            return arr
    t0 = time.time()
    print(f"  Extracting 14 native full-res sharpness/bokeh cues for {len(all_ids):,} photos...", flush=True)
    paths = [PAW_IMG_DIR / f"{pid}.jpg" for pid in all_ids]
    with ThreadPoolExecutor(max_workers=8) as pool:
        X = np.stack(list(pool.map(extract_fullres_sharpness_one, paths)), axis=0).astype(np.float32)
    np.savez_compressed(cache, X=X, names=np.array(FULLRES_BLUR_NAMES))
    print(f"  Saved {cache.name} in {time.time()-t0:.1f}s", flush=True)
    return X


def train_mlp_one(X_tr, Y_tr, X_va, Y_va, pw_ct, col_wt, seed=42, epochs=32):
    sc = StandardScaler().fit(X_tr)
    Xtr_t = torch.from_numpy(sc.transform(X_tr).astype(np.float32)).to(DEVICE)
    Xva_t = torch.from_numpy(sc.transform(X_va).astype(np.float32)).to(DEVICE)
    Ytr_t = torch.from_numpy(Y_tr.astype(np.float32)).to(DEVICE)
    torch.manual_seed(seed)
    net = TinyBrowserMLP(X_tr.shape[1], 168, 12).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1.0e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_ap, best_st, best_ep = -1.0, None, 18
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr_t), device=DEVICE)
        for s in range(0, len(Xtr_t), 128):
            bi = perm[s:s + 128]
            opt.zero_grad(set_to_none=True)
            bce = F.binary_cross_entropy_with_logits(net(Xtr_t[bi] + 0.05 * torch.randn_like(Xtr_t[bi])), Ytr_t[bi], pos_weight=pw_ct, reduction="none")
            (bce * col_wt).mean().backward()
            opt.step()
        sched.step()
        if ep >= 8:
            net.eval()
            with torch.no_grad():
                pv = torch.sigmoid(net(Xva_t)).cpu().numpy()
            aps = [average_precision_score((Y_va[:, META_COLS.index(col)] == bad).astype(int), pv[:, META_COLS.index(col)] if bad == 1 else 1.0 - pv[:, META_COLS.index(col)]) for col, bad in TIP_LIST]
            if float(np.mean(aps)) > best_ap:
                best_ap, best_ep = float(np.mean(aps)), ep + 1
                best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
    net.eval()
    return net, sc, best_ep, best_ap


def main():
    t0 = time.time()
    print("=== ALL123-V3.1 COACHING REPAIR: FULL-RES BLUR + 5-FOLD CV OOF CALIBRATION (n=7,268) ===", flush=True)
    sp = np.load(PRIV / "v3_splits.npz", allow_pickle=True)
    all_ids = [str(x) for x in sp["all_ids"]]
    groups = sp["groups"]
    tr_mask, va_mask, te_mask = sp["tr_mask"].astype(bool), sp["va_mask"].astype(bool), sp["te_mask"].astype(bool)
    cv_idx = np.flatnonzero(tr_mask | va_mask)
    te_idx = np.flatnonzero(te_mask)

    paw_df = pd.read_csv(PAW_DIR / "train.csv").set_index("Id").loc[all_ids]
    y_meta = paw_df[META_COLS].to_numpy(dtype=np.int32)
    U_1s = unit_norm(np.load(PRIV / "v3_paw_embeddings.npz")["U_1s"].astype(np.float64)).astype(np.float32)
    U_q_te = unit_norm(np.load(PRIV / "paw_fresh_test_int8_embeddings.npz")["U_int8_1s"].astype(np.float64)).astype(np.float32)

    nat3x3 = np.load(REVIEW / "unconstrained_upgrade/paw_native_3x3_features.npz")["X"].astype(np.float32)
    nat_v2 = np.load(REVIEW / "all123_v2_offline_candidate/audits/paw_native_v2_features.npz")["X"].astype(np.float32)
    fr14 = get_fullres_sharpness_cache(all_ids)

    X_all = np.hstack([U_1s, nat3x3, nat_v2, fr14])  # 768 + 30 + 16 + 14 = 828 dims!
    X_q_te = np.hstack([U_q_te, nat3x3[te_idx], nat_v2[te_idx], fr14[te_idx]])

    ckpt = torch.load(PRIV / "v3_student_best.pt", map_location="cpu", weights_only=True)
    def ns_aux_32(U_in):
        u = U_in.astype(np.float64)
        ul = ((u - u.mean(1, keepdims=True)) / np.sqrt(u.var(1, keepdims=True) + 1e-8)) * ckpt["norm.weight"].numpy().astype(np.float64) + ckpt["norm.bias"].numpy().astype(np.float64)
        return ul @ ckpt["head_aux.weight"].numpy().astype(np.float64).T + ckpt["head_aux.bias"].numpy().astype(np.float64)

    blur_ci = META_COLS.index("Blur")
    face_ci = META_COLS.index("Face")
    eyes_ci = META_COLS.index("Eyes")
    occ_ci = META_COLS.index("Occlusion")
    pos_r = np.clip(y_meta[cv_idx].mean(axis=0), 0.02, 0.98)
    pw_c = np.ones(12, dtype=np.float32)
    pw_c[blur_ci] = float(np.clip((1.0 - pos_r[blur_ci]) / pos_r[blur_ci], 1.0, 3.5))
    col_w = np.ones(12, dtype=np.float32)
    col_w[blur_ci] = 1.6
    col_w[face_ci] = 1.8
    col_w[eyes_ci] = 1.3
    pw_ct = torch.from_numpy(pw_c).to(DEVICE)
    col_wt = torch.from_numpy(col_w).to(DEVICE)

    # 1. Strictly grouped 5-fold OOF across ALL 7,268 cv_idx rows (5x larger calibration pool, ZERO fresh_test overlap!)
    gkf = GroupKFold(n_splits=5)
    zm_oof = np.zeros((len(cv_idx), 12), dtype=np.float64)
    ep_list = []
    for fi, (itr, iva) in enumerate(gkf.split(cv_idx, groups=groups[cv_idx])):
        net_f, sc_f, bep, bap = train_mlp_one(X_all[cv_idx[itr]], y_meta[cv_idx[itr]], X_all[cv_idx[iva]], y_meta[cv_idx[iva]], pw_ct, col_wt, seed=42 + fi)
        zm_oof[iva] = eval_mlp_fp32(net_f, sc_f, X_all[cv_idx[iva]])
        ep_list.append(bep)
        print(f"  CV Fold {fi+1}/5: best_ep={bep:2d}, fold_mean7_AP={bap:.4f}", flush=True)

    # Fit FINAL MLP on ALL 7,268 cv_idx rows for median best_ep
    fin_ep = int(round(np.median(ep_list)))
    sc_fin = StandardScaler().fit(X_all[cv_idx])
    Xcv_t = torch.from_numpy(sc_fin.transform(X_all[cv_idx]).astype(np.float32)).to(DEVICE)
    Ycv_t = torch.from_numpy(y_meta[cv_idx].astype(np.float32)).to(DEVICE)
    torch.manual_seed(42)
    net_fin = TinyBrowserMLP(X_all.shape[1], 168, 12).to(DEVICE)
    opt_f = torch.optim.AdamW(net_fin.parameters(), lr=1.0e-3, weight_decay=2.5e-2)
    sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=32)
    for _ in range(fin_ep):
        net_fin.train()
        perm = torch.randperm(len(Xcv_t), device=DEVICE)
        for s in range(0, len(Xcv_t), 128):
            bi = perm[s:s + 128]
            opt_f.zero_grad(set_to_none=True)
            bce = F.binary_cross_entropy_with_logits(net_fin(Xcv_t[bi] + 0.05 * torch.randn_like(Xcv_t[bi])), Ycv_t[bi], pos_weight=pw_ct, reduction="none")
            (bce * col_wt).mean().backward()
            opt_f.step()
        sched_f.step()
    net_fin.eval()

    ns_extras = [
        ("ns_ln_w", ckpt["norm.weight"].numpy()),
        ("ns_ln_b", ckpt["norm.bias"].numpy()),
        ("ns_aux_w", ckpt["head_aux.weight"].numpy()),
        ("ns_aux_b", ckpt["head_aux.bias"].numpy()),
    ]
    c_bin = MODELS / "coaching_v3_mlp_fp16.bin"
    c_meta_p = MODELS / "coaching_v3_mlp_meta.json"
    c_bytes, c_meta = pack_mlp_fp16_bin(net_fin, sc_fin, c_bin, c_meta_p, extra_arrays=ns_extras)
    c_mats, _ = load_fp16_mats(c_bin, c_meta_p)
    po_bytes = (MODELS / "petoptics_v3_mlp_fp16.bin").stat().st_size
    aux_total_kib = (c_bytes + po_bytes) / 1024.0
    assert aux_total_kib < 600.0, f"Exceeded 600 KiB: {aux_total_kib:.2f}"
    print(f"  [FP16 Size] coaching={c_bytes/1024:.2f} + petoptics={po_bytes/1024:.2f} = {aux_total_kib:.2f} KiB (<600 KiB)", flush=True)

    def ns_aux_16(U_in):
        u = U_in.astype(np.float64)
        ul = ((u - u.mean(1, keepdims=True)) / np.sqrt(u.var(1, keepdims=True) + 1e-8)) * c_mats["ns_ln_w"] + c_mats["ns_ln_b"]
        return ul @ c_mats["ns_aux_w"].T + c_mats["ns_aux_b"]

    zm_te32 = eval_mlp_fp32(net_fin, sc_fin, X_all[te_idx])
    zm_te16 = eval_mlp_mats(c_mats, X_all[te_idx])
    zm_q16 = eval_mlp_mats(c_mats, X_q_te)
    zn_cv = ns_aux_16(U_1s[cv_idx])
    zn_te32 = ns_aux_32(U_1s[te_idx])
    zn_te16 = ns_aux_16(U_1s[te_idx])
    zn_q16 = ns_aux_16(U_q_te)

    # Blend weights selected on 7,268 OOF CV rows
    tip_bad_map = dict(TIP_LIST)
    blend_alpha = {}
    z_cv = np.zeros_like(zm_oof)
    z_te32, z_te16, z_q16 = np.zeros_like(zm_te32), np.zeros_like(zm_te16), np.zeros_like(zm_q16)
    for ci, col in enumerate(META_COLS):
        bad = tip_bad_map.get(col, 1)
        yc = (y_meta[cv_idx, ci] == bad).astype(int)
        best_a = (-1.0, 0.0)
        for a_try in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            zv = a_try * zn_cv[:, ci] + (1.0 - a_try) * zm_oof[:, ci]
            pv = expit(zv) if bad == 1 else (1.0 - expit(zv))
            ap_v = float(average_precision_score(yc, pv))
            if ap_v > best_a[0]:
                best_a = (ap_v, a_try)
        a = float(best_a[1])
        blend_alpha[col] = a
        z_cv[:, ci] = a * zn_cv[:, ci] + (1.0 - a) * zm_oof[:, ci]
        z_te32[:, ci] = a * zn_te32[:, ci] + (1.0 - a) * zm_te32[:, ci]
        z_te16[:, ci] = a * zn_te16[:, ci] + (1.0 - a) * zm_te16[:, ci]
        z_q16[:, ci] = a * zn_q16[:, ci] + (1.0 - a) * zm_q16[:, ci]

    # 2. Dark-fur Occlusion Dual-Gate calibrated via 5-fold grouped OOF across ALL 7,268 CV rows!
    luma_i, dark_i, sh_e_i = NATIVE_V2_NAMES.index("inner_luma_mean"), NATIVE_V2_NAMES.index("dark_frac_018"), NATIVE_V2_NAMES.index("shadow_edge_density")
    def occ_feats(z_occ, nv2):
        return np.column_stack([z_occ, nv2[:, luma_i], nv2[:, dark_i], nv2[:, sh_e_i], z_occ * nv2[:, dark_i]])
    O_cv = occ_feats(z_cv[:, occ_ci], nat_v2[cv_idx])
    y_occ_cv = (y_meta[cv_idx, occ_ci] == 1).astype(int)
    oof_occ_cv = np.zeros(len(cv_idx))
    for itr, iva in gkf.split(O_cv, y_occ_cv, groups[cv_idx]):
        sc_o = StandardScaler().fit(O_cv[itr])
        m_o = LogisticRegression(C=0.3, max_iter=400).fit(sc_o.transform(O_cv[itr]), y_occ_cv[itr])
        oof_occ_cv[iva] = m_o.predict_proba(sc_o.transform(O_cv[iva]))[:, 1]
    sc_occ = StandardScaler().fit(O_cv)
    clf_occ = LogisticRegression(C=0.3, max_iter=400).fit(sc_occ.transform(O_cv), y_occ_cv)
    p_occ_te32 = clf_occ.predict_proba(sc_occ.transform(occ_feats(z_te32[:, occ_ci], nat_v2[te_idx])))[:, 1]
    p_occ_te16 = clf_occ.predict_proba(sc_occ.transform(occ_feats(z_te16[:, occ_ci], nat_v2[te_idx])))[:, 1]
    p_occ_q16 = clf_occ.predict_proba(sc_occ.transform(occ_feats(z_q16[:, occ_ci], nat_v2[te_idx])))[:, 1]

    dark_q20_thr = float(np.quantile(nat_v2[cv_idx, luma_i], 0.20))
    dark_cv = nat_v2[cv_idx, luma_i] <= dark_q20_thr
    dark_te = nat_v2[te_idx, luma_i] <= dark_q20_thr
    thr_occ_glob, _, _, _ = select_thr_fdr_cp(y_occ_cv, oof_occ_cv, max_fdr=0.20, alpha=0.10)
    thr_occ_dark, _, _, _ = select_thr_fdr_cp(y_occ_cv[dark_cv], oof_occ_cv[dark_cv], max_fdr=0.20, alpha=0.10)
    if thr_occ_dark is None:
        thr_occ_dark = min(0.95, (thr_occ_glob or 0.5) + 0.12)

    # 3. Full-Res Blur Fusion Calibrator (5-fold grouped OOF across ALL 7,268 CV rows!)
    y_bl_cv = (y_meta[cv_idx, blur_ci] == 1).astype(int)
    def blur_feats(z_all, nv2, fr):
        return np.column_stack([z_all[:, blur_ci], z_all[:, eyes_ci], z_all[:, face_ci], nv2, fr])
    B_cv = blur_feats(z_cv, nat_v2[cv_idx], fr14[cv_idx])
    oof_bl_cv = np.zeros(len(cv_idx))
    for itr, iva in gkf.split(B_cv, y_bl_cv, groups[cv_idx]):
        sc_bt = StandardScaler().fit(B_cv[itr])
        mb = LogisticRegression(C=0.15, max_iter=500).fit(sc_bt.transform(B_cv[itr]), y_bl_cv[itr])
        oof_bl_cv[iva] = mb.predict_proba(sc_bt.transform(B_cv[iva]))[:, 1]
    sc_b = StandardScaler().fit(B_cv)
    clf_b = LogisticRegression(C=0.15, max_iter=500).fit(sc_b.transform(B_cv), y_bl_cv)
    p_bl_te32 = clf_b.predict_proba(sc_b.transform(blur_feats(z_te32, nat_v2[te_idx], fr14[te_idx])))[:, 1]
    p_bl_te16 = clf_b.predict_proba(sc_b.transform(blur_feats(z_te16, nat_v2[te_idx], fr14[te_idx])))[:, 1]
    p_bl_q16 = clf_b.predict_proba(sc_b.transform(blur_feats(z_q16, nat_v2[te_idx], fr14[te_idx])))[:, 1]

    # 4. Context-Aware Face Calibrator (uses all 12 tip logits + dark-fur/sharpness cues across 7,268 CV OOF!)
    y_fc_cv = (y_meta[cv_idx, face_ci] == 0).astype(int)  # bad=0 -> Face missing/obscured warning
    def face_feats(z_all, nv2):
        return np.column_stack([z_all, nv2[:, luma_i], nv2[:, dark_i], nv2[:, sh_e_i]])
    F_cv = face_feats(z_cv, nat_v2[cv_idx])
    oof_fc_cv = np.zeros(len(cv_idx))
    for itr, iva in gkf.split(F_cv, y_fc_cv, groups[cv_idx]):
        sc_ft = StandardScaler().fit(F_cv[itr])
        mf = LogisticRegression(C=0.2, max_iter=500).fit(sc_ft.transform(F_cv[itr]), y_fc_cv[itr])
        oof_fc_cv[iva] = mf.predict_proba(sc_ft.transform(F_cv[iva]))[:, 1]
    sc_fc = StandardScaler().fit(F_cv)
    clf_fc = LogisticRegression(C=0.2, max_iter=500).fit(sc_fc.transform(F_cv), y_fc_cv)
    p_fc_te32 = clf_fc.predict_proba(sc_fc.transform(face_feats(z_te32, nat_v2[te_idx])))[:, 1]
    p_fc_te16 = clf_fc.predict_proba(sc_fc.transform(face_feats(z_te16, nat_v2[te_idx])))[:, 1]
    p_fc_q16 = clf_fc.predict_proba(sc_fc.transform(face_feats(z_q16, nat_v2[te_idx])))[:, 1]

    # 5. Evaluate ALL 7 tips on strictly disjoint fresh_test (n=2,644) — unrounded 8-decimal FP32 vs FP16 vs INT8!
    tips_audit = {}
    for col, bad in TIP_LIST:
        ci = META_COLS.index(col)
        yc = (y_meta[cv_idx, ci] == bad).astype(int)
        yt = (y_meta[te_idx, ci] == bad).astype(int)
        if col == "Blur":
            pv, p32, p16, pq16 = oof_bl_cv, p_bl_te32, p_bl_te16, p_bl_q16
        elif col == "Occlusion":
            pv, p32, p16, pq16 = oof_occ_cv, p_occ_te32, p_occ_te16, p_occ_q16
        elif col == "Face":
            pv, p32, p16, pq16 = oof_fc_cv, p_fc_te32, p_fc_te16, p_fc_q16
        else:
            pv = expit(z_cv[:, ci]) if bad == 1 else (1.0 - expit(z_cv[:, ci]))
            p32 = expit(z_te32[:, ci]) if bad == 1 else (1.0 - expit(z_te32[:, ci]))
            p16 = expit(z_te16[:, ci]) if bad == 1 else (1.0 - expit(z_te16[:, ci]))
            pq16 = expit(z_q16[:, ci]) if bad == 1 else (1.0 - expit(z_q16[:, ci]))

        l32 = np.log(np.clip(p32, 1e-7, 1 - 1e-7) / (1 - np.clip(p32, 1e-7, 1 - 1e-7)))
        l16 = np.log(np.clip(p16, 1e-7, 1 - 1e-7) / (1 - np.clip(p16, 1e-7, 1 - 1e-7)))

        thr80, _, _, _ = select_thr_fdr_cp(yc, pv, max_fdr=0.20, alpha=0.10)
        thr70, _, _, _ = select_thr_fdr_cp(yc, pv, max_fdr=0.30, alpha=0.10)
        if col == "Occlusion":
            thr80 = thr_occ_glob
            h32 = np.where(dark_te, p32 >= thr_occ_dark, p32 >= (thr80 or 0.5))
            h16 = np.where(dark_te, p16 >= thr_occ_dark, p16 >= (thr80 or 0.5))
            hq = np.where(dark_te, pq16 >= thr_occ_dark, pq16 >= (thr80 or 0.5))
        else:
            t_use = thr80 if thr80 is not None else 1.1
            h32, h16, hq = p32 >= t_use, p16 >= t_use, pq16 >= t_use

        def m_of(pa, ha):
            tn, fp, fn, tp = confusion_matrix(yt, ha.astype(int), labels=[0, 1]).ravel()
            return {
                "ap": round(float(average_precision_score(yt, pa)), 6),
                "auc": round(float(roc_auc_score(yt, pa)), 6),
                "log_loss": round(float(log_loss(yt, np.clip(pa, 1e-7, 1 - 1e-7), labels=[0, 1])), 8),
                "brier": round(float(brier_score_loss(yt, pa)), 8),
                "prec": round(float(tp / max(tp + fp, 1)), 6),
                "rec": round(float(tp / max(tp + fn, 1)), 6),
                "fpr": round(float(fp / max(fp + tn, 1)), 6),
                "alerts": int(tp + fp),
            }

        m32, m16, mq16 = m_of(p32, h32), m_of(p16, h16), m_of(pq16, hq)
        pd_arr = np.abs(p32 - p16)
        sub_dark = {
            "n": int(dark_te.sum()), "pos": int(yt[dark_te].sum()),
            "prec": round(float(yt[dark_te & hq].mean()), 4) if (dark_te & hq).sum() else None,
            "rec": round(float(hq[dark_te & (yt == 1)].mean()), 4) if (dark_te & (yt == 1)).sum() else None,
        }
        tips_audit[col] = {
            "thr_p80_default": round(float(thr80), 6) if thr80 is not None else None,
            "thr_p70_advisory": round(float(thr70), 6) if thr70 is not None else None,
            "dark_coat_thr": round(float(thr_occ_dark), 6) if col == "Occlusion" else None,
            "fp32": m32, "fp16": m16, "int8_fp16": mq16,
            "fp32_vs_fp16": {
                "mean_abs_prob_diff": round(float(pd_arr.mean()), 8),
                "p95_abs_prob_diff": round(float(np.percentile(pd_arr, 95)), 8),
                "max_abs_prob_diff": round(float(pd_arr.max()), 8),
                "max_abs_logit_diff": round(float(np.max(np.abs(l32 - l16))), 8),
                "decision_flips": int((h32 != h16).sum()),
            },
            "int8_vs_fp32_prob_mae": round(float(np.mean(np.abs(pq16 - p16))), 6),
            "dark_fur_slice_int8": sub_dark,
        }
        print(f"  [Tip {col:9s}] INT8+FP16 AP={mq16['ap']:.4f} Prec={100*mq16['prec']:5.1f}% Rec={100*mq16['rec']:5.1f}% (alerts={mq16['alerts']:3d}) | dark_prec={sub_dark['prec']} | fp32-fp16 max={pd_arr.max():.8f} flips={int((h32!=h16).sum())}", flush=True)

    c_meta["version"] = "3.1"
    c_meta["blend_alpha_ns"] = blend_alpha
    c_meta["native_v2_names"] = NATIVE_V2_NAMES
    c_meta["fullres_blur_names"] = FULLRES_BLUR_NAMES
    c_meta["dark_coat_luma_threshold"] = round(dark_q20_thr, 6)
    c_meta["occlusion_dual_gate"] = {
        "mean": [round(float(x), 8) for x in sc_occ.mean_],
        "std": [round(float(x), 8) for x in sc_occ.scale_],
        "w": [round(float(x), 8) for x in clf_occ.coef_[0]],
        "b": round(float(clf_occ.intercept_[0]), 8),
        "thr_global": round(float(thr_occ_glob or 0.5), 6),
        "thr_dark_coat": round(float(thr_occ_dark), 6),
    }
    c_meta["blur_calibrator_v31"] = {
        "mean": [round(float(x), 8) for x in sc_b.mean_],
        "std": [round(float(x), 8) for x in sc_b.scale_],
        "w": [round(float(x), 8) for x in clf_b.coef_[0]],
        "b": round(float(clf_b.intercept_[0]), 8),
        "thr_p80": tips_audit["Blur"]["thr_p80_default"],
        "thr_p70": tips_audit["Blur"]["thr_p70_advisory"],
    }
    c_meta["face_calibrator_v31"] = {
        "mean": [round(float(x), 8) for x in sc_fc.mean_],
        "std": [round(float(x), 8) for x in sc_fc.scale_],
        "w": [round(float(x), 8) for x in clf_fc.coef_[0]],
        "b": round(float(clf_fc.intercept_[0]), 8),
        "thr_p80": tips_audit["Face"]["thr_p80_default"],
        "thr_p70": tips_audit["Face"]["thr_p70_advisory"],
    }
    c_meta["tips_thresholds"] = {col: tips_audit[col]["thr_p80_default"] for col, _ in TIP_LIST}
    c_meta_p.write_text(json.dumps(c_meta, indent=2), encoding="utf-8")

    # Preserve PetOptics unrounded audit from Step 2 & update combined report
    prev_rep = json.loads((PRIV / "coaching_and_quality_v3_audit.json").read_text(encoding="utf-8"))
    rep = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": "3.1 (full-res sharpness + 7,268 grouped CV OOF calibration)",
        "cv_oof_rows": int(len(cv_idx)),
        "fresh_test_rows": int(len(te_idx)),
        "aux_fp16_bin_sizes_kib": {"coaching_v3": round(c_bytes / 1024.0, 2), "petoptics_v3": round(po_bytes / 1024.0, 2), "combined": round(aux_total_kib, 2)},
        "petoptics_unrounded_audit": prev_rep["petoptics_unrounded_audit"],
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
    m7 = rep["coaching_mean_7tip"]["int8_fp16"]
    print(f"DONE in {rep['elapsed_s']}s -> mean7 INT8+FP16 AP={m7['ap']:.4f} Prec={100*m7['prec']:.1f}% Rec={100*m7['rec']:.1f}%", flush=True)


if __name__ == "__main__":
    main()
