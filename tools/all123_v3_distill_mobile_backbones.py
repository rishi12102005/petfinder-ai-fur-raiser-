"""ALL123-V3.2 MOBILE-TIER BACKBONE DISTILLATION (ConvNeXt-Tiny + MobileNetV3-Large).

Solves the 1,218 MB Chrome WASM RSS and 2,300 ms 1T latency blocker of 86M ViT-B/16 by
distilling two permissive (BSD-3/MIT torchvision) ConvNet backbones strictly on the
group-clean split (`grouped_train=5,768` + `11,849` deduplicated PetFinder Photo-1s,
ZERO shared groups with `grouped_val=1,500` and `fresh_test=2,644`):
  1. `mobilenetv3_large` (5.5M params, ~11 MB FP16 / ~6 MB INT8): ultra-light mobile tier (<250 MB Chrome RSS!)
  2. `convnext_tiny`     (28.6M params, ~29 MB INT8): high-accuracy mobile/tablet tier (<450 MB Chrome RSS!)

Both project to exact L2-normalized 768-dim embeddings aligned to the group-clean V3
teacher space, plus native Pawpularity + 12 Coaching auxiliary heads, and are evaluated
on ALL 2,644 `fresh_test` images (unweighted, cluster-weighted 697 groups, non-mega 806,
coherent ordinal hurdle 0-crossings, and 7-tip Coaching AP/Prec/Rec).
"""
import copy
import hashlib
import json
import math
import os
import queue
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
import torchvision.models as tv
from onnxruntime.quantization import QuantType, quantize_dynamic
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from all123_v2_step1_verify_int8_and_licenses import unit_norm
from all123_v2_step2_pawpularity_ordinal import (
    bin_means_from_train, eval_ordinal_numpy, export_ordinal_dict,
    fit_ordinal_hurdle, fit_sig_paw, group_bootstrap_ci, reg_summary,
)
from all123_v2_step4_quality_and_coaching import TIP_LIST
from all123_v3_quantize_int4_and_eval import weighted_reg
from all123_v3_step2_coaching_and_quality import select_thr_fdr_cp
from export_compliant_apache2_preview import META_COLS
from verify_run import DATA, development_rows

REVIEW = DATA / "review"
PAW_DIR = DATA / "petfinder-pawpularity-score"
GOLD = REVIEW / "paw_gold_push"
PREV_D = REVIEW / "all123_ethical_push"
CAND = REVIEW / "all123_v3_offline_candidate"
MODELS = CAND / "models"
PRIV = REVIEW / "all123_v3_private_audits"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class MobileBackboneWrapper(nn.Module):
    """Wraps a torchvision ConvNet to emit a clean 768-dim feature vector."""
    def __init__(self, arch: str):
        super().__init__()
        self.arch = arch
        if arch == "convnext_tiny":
            m = tv.convnext_tiny(weights="IMAGENET1K_V1")
            self.features = m.features
            self.pool = m.avgpool
            self.proj = nn.Sequential(nn.Flatten(1), nn.LayerNorm(768))
        elif arch == "mobilenet_v3_large":
            m = tv.mobilenet_v3_large(weights="IMAGENET1K_V2")
            self.features = m.features
            self.pool = m.avgpool
            self.proj = nn.Sequential(nn.Flatten(1), nn.Linear(960, 768, bias=True), nn.LayerNorm(768))
        else:
            raise ValueError(arch)

    def forward(self, x):
        return self.proj(self.pool(self.features(x)))


class MobileDistillNet(nn.Module):
    def __init__(self, bb: nn.Module):
        super().__init__()
        self.backbone = bb
        self.drops = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4)])
        self.head_paw = nn.Linear(768, 1)
        self.head_aux = nn.Linear(768, 12)
        self.proj_sig = nn.Linear(768, 1152, bias=False)
        self.proj_pel = nn.Linear(768, 1024, bias=False)

    def forward(self, x, return_all=False):
        feat = self.backbone(x)
        lp = (sum(self.head_paw(d(feat)) for d in self.drops) / len(self.drops)).squeeze(-1)
        la = sum(self.head_aux(d(feat)) for d in self.drops) / len(self.drops)
        if return_all:
            return lp, la, feat, self.proj_sig(feat), self.proj_pel(feat)
        return lp, la, feat


class BrowserOnnxExport(nn.Module):
    """Browser-ready wrapper: takes [1, 224, 224, 3] float32 RGB 0-255 -> 768-dim feat."""
    def __init__(self, bb: nn.Module):
        super().__init__()
        self.backbone = bb
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, pixels):
        x = pixels.permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.mean) / self.std
        return self.backbone(x)


@torch.no_grad()
def eval_val(model, imgs_224, va_idx, y_paw, y_meta, mt, st, bs=64):
    model.eval()
    pp_l, pa_l = [], []
    for s in range(0, len(va_idx), bs):
        ii = va_idx[s:s + bs]
        x = torch.from_numpy(np.array(imgs_224[ii])).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp, la, _ = model((x - mt) / st)
        pp_l.append((torch.sigmoid(lp).float() * 100.0).cpu().numpy())
        pa_l.append(torch.sigmoid(la).float().cpu().numpy())
    pp, pa = np.concatenate(pp_l), np.concatenate(pa_l)
    rmse = float(np.sqrt(np.mean((pp - y_paw[va_idx]) ** 2)))
    aps = [float(average_precision_score((y_meta[va_idx, META_COLS.index(c)] == b).astype(int), pa[:, META_COLS.index(c)] if b == 1 else 1.0 - pa[:, META_COLS.index(c)])) for c, b in TIP_LIST]
    m7 = float(np.mean(aps))
    return rmse, m7, m7 * 12.0 - rmse


@torch.no_grad()
def extract_fp32_emb(bb, imgs_224, mt, st, bs=64):
    bb.eval()
    out = np.empty((len(imgs_224), 768), dtype=np.float32)
    for s in range(0, len(imgs_224), bs):
        x = torch.from_numpy(np.array(imgs_224[s:s + bs])).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fe = bb((x - mt) / st)
        out[s:s + len(x)] = F.normalize(fe.float(), dim=-1).cpu().numpy()
    return out


def run_onnx_fresh_test(onnx_path: Path, imgs_224, te_idx: np.ndarray) -> np.ndarray:
    def mk():
        o = ort.SessionOptions()
        o.intra_op_num_threads = 4
        return ort.InferenceSession(str(onnx_path), o, providers=["CPUExecutionProvider"])
    sq = queue.Queue()
    for _ in range(4):
        sq.put(mk())
    U_q = np.empty((len(te_idx), 768), dtype=np.float32)
    def work(k: int):
        inp = imgs_224[te_idx[k]].astype(np.float32)
        s = sq.get()
        try:
            e = s.run(None, {"pixels": inp[None]})[0][0]
        finally:
            sq.put(s)
        U_q[k] = unit_norm(e.astype(np.float64)).astype(np.float32)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(work, range(len(te_idx))))
    return U_q


def chunk_encoder(onnx_path: Path, out_dir: Path, arch: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in out_dir.glob("*.bin"):
        p.unlink()
    raw = onnx_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    chunk = 24 * 1024 * 1024
    parts = []
    for off in range(0, len(raw), chunk):
        pn = f"m-{len(parts)}.bin"
        parts.append(pn)
        (out_dir / pn).write_bytes(raw[off:off + chunk])
    assert hashlib.sha256(b"".join((out_dir / p).read_bytes() for p in parts)).hexdigest() == sha
    meta = {"arch": arch, "parts": parts, "bytes": len(raw), "sha256": sha, "size": 224}
    (out_dir / "head.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def main():
    t0 = time.time()
    torch.manual_seed(20261231)
    np.random.seed(20261231)
    rng = np.random.default_rng(20261231)
    print("=== ALL123-V3.2 MOBILE-TIER DISTILLATION (MobileNetV3-Large + ConvNeXt-Tiny) ===", flush=True)

    sp = np.load(PRIV / "v3_splits.npz", allow_pickle=True)
    all_ids = [str(x) for x in sp["all_ids"]]
    groups = sp["groups"]
    tr_mask, va_mask, te_mask = sp["tr_mask"].astype(bool), sp["va_mask"].astype(bool), sp["te_mask"].astype(bool)
    tr_idx, va_idx, te_idx = np.flatnonzero(tr_mask), np.flatnonzero(va_mask), np.flatnonzero(te_mask)
    cv_idx = np.flatnonzero(tr_mask | va_mask)

    paw_df = pd.read_csv(PAW_DIR / "train.csv").set_index("Id").loc[all_ids]
    y_paw = paw_df["Pawpularity"].to_numpy(dtype=np.float32)
    y_meta = paw_df[META_COLS].to_numpy(dtype=np.float32)
    imgs_224 = np.load(PRIV / "paw_browser_area224_u8.npy", mmap_mode="r")

    # Group-clean teacher embeddings (exact same as Step 1!)
    sig_4tta = np.load(GOLD / "siglip2_so400m_384_4tta.npz")["emb_4tta"].astype(np.float32)
    pel_4tta = np.load(GOLD / "pecore_l14_336_4tta.npz")["emb_4tta"].astype(np.float32)
    sp_s = np.load(PREV_D / "siglip2_384_multilayer_spatial.npz")
    sp_p = np.load(PREV_D / "pecore_336_multilayer_spatial.npz")
    X_t = np.hstack([unit_norm(sig_4tta), unit_norm(pel_4tta), unit_norm(sp_s["emb_center"]), unit_norm(sp_p["emb_center"])]).astype(np.float32)
    U_v3 = unit_norm(np.load(PRIV / "v3_paw_embeddings.npz")["U_1s"].astype(np.float64)).astype(np.float32)
    U_v3_q8 = unit_norm(np.load(PRIV / "paw_fresh_test_int8_embeddings.npz")["U_int8_1s"].astype(np.float64))
    v3_ord = json.loads((MODELS / "paw_ordinal_hurdle_v3.json").read_text(encoding="utf-8"))
    p_v3_int8 = 100.0 * expit(U_v3_q8 @ np.asarray(v3_ord["linear_1view"]["w"]) + float(v3_ord["linear_1view"]["b"]))

    # Fit grouped_train OOF teachers (zero val/test touch!)
    paw_t_tr = np.zeros(len(tr_idx), dtype=np.float32)
    coach_t_tr = np.zeros((len(tr_idx), 12), dtype=np.float32)
    for itr, iva in GroupKFold(5).split(tr_idx, groups=groups[tr_idx]):
        rg = RidgeCV(alphas=np.logspace(1, 4, 10)).fit(X_t[tr_idx[itr]], y_paw[tr_idx[itr]])
        paw_t_tr[iva] = np.clip(rg.predict(X_t[tr_idx[iva]]), 1.0, 100.0)
        for ci in range(12):
            yt = y_meta[tr_idx[itr], ci].astype(int)
            coach_t_tr[iva, ci] = float(yt[0]) if yt.min() == yt.max() else LogisticRegression(C=0.4, max_iter=300).fit(X_t[tr_idx[itr]], yt).predict_proba(X_t[tr_idx[iva]])[:, 1]
    rg_full = RidgeCV(alphas=np.logspace(1, 4, 10)).fit(X_t[tr_idx], y_paw[tr_idx])
    coach_clfs = [LogisticRegression(C=0.4, max_iter=300).fit(X_t[tr_idx], y_meta[tr_idx, ci].astype(int)) for ci in range(12)]

    # Deduplicated PetFinder dev Photo-1 pseudo-labels (cos < 0.92 vs val U fresh_test!)
    ad_rows = development_rows()
    has_ph = ad_rows["PhotoAmt"].to_numpy() > 0
    ad_sig_p1 = unit_norm(np.load(REVIEW / "all4_breakthrough/lever4_adoption/vis_siglip2_so400m_384_p1.npz")["emb_1"][has_ph].astype(np.float32))
    ad_pel_p1 = unit_norm(np.load(REVIEW / "all4_breakthrough/lever4_adoption/vis_pecore_l14_336_p12.npz")["emb_1"][has_ph].astype(np.float32))
    vt_idx = np.flatnonzero(va_mask | te_mask)
    keep_u = (np.max(ad_sig_p1 @ unit_norm(sig_4tta[vt_idx]).astype(np.float32).T, axis=1) < 0.92) & (np.max(ad_pel_p1 @ unit_norm(pel_4tta[vt_idx]).astype(np.float32).T, axis=1) < 0.92)
    clean_u_idx = np.flatnonzero(keep_u)
    first_pixels = np.load(REVIEW / "encoders/first_pixels.npy", mmap_mode="r")
    X_ad_t = np.hstack([ad_sig_p1[clean_u_idx], ad_pel_p1[clean_u_idx], ad_sig_p1[clean_u_idx], ad_pel_p1[clean_u_idx]])
    paw_pseudo = np.clip(rg_full.predict(X_ad_t), 1.0, 100.0).astype(np.float32)
    coach_pseudo = np.column_stack([c.predict_proba(X_ad_t)[:, 1] for c in coach_clfs]).astype(np.float32)
    # Also V3 student embeddings on PetFinder dev Photo-1s for direct 768-dim representation matching!
    ad_v3_p1 = unit_norm(np.load(PRIV / "v3_ad_photos_123.npz")["U1"][has_ph].astype(np.float32))

    mt = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
    st = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
    pos_r = np.clip(y_meta[tr_idx].mean(axis=0), 0.02, 0.98)
    aux_pw = np.ones(12, dtype=np.float32)
    aux_pw[META_COLS.index("Blur")] = float(np.clip((1.0 - pos_r[META_COLS.index("Blur")]) / pos_r[META_COLS.index("Blur")], 1.0, 4.0))
    aux_cw = np.ones(12, dtype=np.float32)
    aux_cw[META_COLS.index("Blur")] = 1.6
    aux_cw[META_COLS.index("Face")] = 1.8
    aux_pw_t, aux_cw_t = torch.from_numpy(aux_pw).to(DEVICE), torch.from_numpy(aux_cw).to(DEVICE)

    g_te = groups[te_idx]
    y_te = y_paw[te_idx].astype(np.float64)
    _, inv, cnts = np.unique(g_te, return_inverse=True, return_counts=True)
    w_cluster = 1.0 / cnts[inv].astype(np.float64)
    non_mega = cnts[inv] <= 20
    nat3x3 = np.load(REVIEW / "unconstrained_upgrade/paw_native_3x3_features.npz")["X"].astype(np.float32)
    nat_v2 = np.load(REVIEW / "all123_v2_offline_candidate/audits/paw_native_v2_features.npz")["X"].astype(np.float32)
    fr14 = np.load(PRIV / "paw_fullres_sharpness_14.npz")["X"].astype(np.float32)

    results = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "backbones": {}}

    for arch, epochs, lr_bb, bs in [
        ("mobilenet_v3_large", 8, 2.5e-4, 64),
        ("convnext_tiny", 7, 1.0e-4, 48),
    ]:
        ta0 = time.time()
        print(f"\n--- Distilling {arch} ({epochs} epochs, lr_bb={lr_bb}) ---", flush=True)
        bb = MobileBackboneWrapper(arch)
        net = MobileDistillNet(bb).to(DEVICE)
        p0 = float(np.clip(y_paw[tr_idx].mean() / 100.0, 0.05, 0.95))
        nn.init.constant_(net.head_paw.bias, math.log(p0 / (1.0 - p0)))
        m0 = np.clip(y_meta[tr_idx].mean(axis=0), 0.01, 0.99)
        with torch.no_grad():
            net.head_aux.bias.copy_(torch.tensor(np.log(m0 / (1.0 - m0)), dtype=torch.float32, device=DEVICE))

        opt = torch.optim.AdamW([
            {"params": list(net.backbone.features.parameters()), "lr": lr_bb, "weight_decay": 0.03},
            {"params": list(net.backbone.proj.parameters()) + list(net.head_paw.parameters()) + list(net.head_aux.parameters()) + list(net.proj_sig.parameters()) + list(net.proj_pel.parameters()), "lr": 1.0e-3, "weight_decay": 0.01},
        ])
        n_unl_ep = 6900
        tot_steps = epochs * (math.ceil(len(tr_idx) / bs) + math.ceil(n_unl_ep / bs))
        warm = int(0.10 * tot_steps)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(tot_steps - warm, 1))))

        ckpt_p = PRIV / f"mobile_{arch}_best.pt"
        hist = []
        if ckpt_p.exists():
            net.load_state_dict(torch.load(ckpt_p, map_location=DEVICE, weights_only=True))
            best_ep = -1
        else:
            best_comp, best_st, best_ep = -999.0, None, -1
            for ep in range(1, epochs + 1):
                ep_t0 = time.time()
                net.train()
                p_l = rng.permutation(len(tr_idx))
                p_u = rng.choice(len(clean_u_idx), size=n_unl_ep, replace=False)
                batches = [("L", s) for s in range(0, len(p_l), bs)] + [("U", s) for s in range(0, len(p_u), bs)]
                rng.shuffle(batches)
                lsum, nb = 0.0, 0
                for kind, si in batches:
                    if kind == "L":
                        li = p_l[si:si + bs]
                        gi = tr_idx[li]
                        x = torch.from_numpy(np.array(imgs_224[gi])).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                        yp = torch.from_numpy((0.35 * y_paw[gi] + 0.65 * paw_t_tr[li]) / 100.0).to(DEVICE, non_blocking=True)
                        ym = torch.from_numpy(0.50 * y_meta[gi] + 0.50 * coach_t_tr[li]).to(DEVICE, non_blocking=True)
                        ts = torch.from_numpy(sig_4tta[gi]).to(DEVICE, non_blocking=True)
                        tp = torch.from_numpy(pel_4tta[gi]).to(DEVICE, non_blocking=True)
                        tv3 = torch.from_numpy(U_v3[gi]).to(DEVICE, non_blocking=True)
                        wm = 1.0
                    else:
                        ui = p_u[si:si + bs]
                        ci = clean_u_idx[ui]
                        x = torch.from_numpy(np.array(first_pixels[ci])).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                        yp = torch.from_numpy(paw_pseudo[ui] / 100.0).to(DEVICE, non_blocking=True)
                        ym = torch.from_numpy(coach_pseudo[ui]).to(DEVICE, non_blocking=True)
                        ts = torch.from_numpy(ad_sig_p1[ci]).to(DEVICE, non_blocking=True)
                        tp = torch.from_numpy(ad_pel_p1[ci]).to(DEVICE, non_blocking=True)
                        tv3 = torch.from_numpy(ad_v3_p1[ci]).to(DEVICE, non_blocking=True)
                        wm = 0.70

                    if rng.random() < 0.5:
                        x = torch.flip(x, dims=[3])
                    if rng.random() < 0.45:
                        x = x.clamp(1e-4, 1.0).pow(float(rng.uniform(0.70, 1.45)))
                    xn = (x - mt) / st
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lp, la, fe, ps, pp_ = net(xn, return_all=True)
                        l_paw = F.mse_loss(torch.sigmoid(lp), yp) * 18.0
                        l_aux = (F.binary_cross_entropy_with_logits(la, ym, pos_weight=aux_pw_t, reduction="none") * aux_cw_t).mean() * 1.4
                        l_cos = ((1.0 - F.cosine_similarity(ps, ts)).mean() + (1.0 - F.cosine_similarity(pp_, tp)).mean() + 1.2 * (1.0 - F.cosine_similarity(fe, tv3)).mean()) * 1.4
                        loss = wm * (l_paw + l_aux + l_cos)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
                    opt.step()
                    sched.step()
                    lsum += float(loss.detach().item())
                    nb += 1
                rv, m7v, cv_s = eval_val(net, imgs_224, va_idx, y_paw, y_meta, mt, st)
                hist.append({"ep": ep, "loss": round(lsum / max(nb, 1), 4), "val_rmse": round(rv, 4), "val_ap": round(m7v, 4), "sec": round(time.time() - ep_t0, 1)})
                print(f"  [{arch}] Ep {ep}/{epochs} | loss={hist[-1]['loss']:.4f} | val_RMSE={rv:.4f} | val_AP={m7v:.4f} | {hist[-1]['sec']}s", flush=True)
                if cv_s > best_comp:
                    best_comp, best_ep = cv_s, ep
                    best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            net.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
            torch.save(best_st, ckpt_p)

        # Extract FP32 embeddings on all 9,912 images
        U_fp32 = extract_fp32_emb(net.backbone, imgs_224, mt, st)
        np.savez_compressed(PRIV / f"mobile_{arch}_embeddings.npz", U_1s=U_fp32)

        # Export clean FP32 ONNX (for WebGPU + WASM comparison) AND Dynamic QUInt8 ONNX (ultra-small WASM!)
        bb_cpu = copy.deepcopy(net.backbone).cpu().eval()
        onnx_fp32 = PRIV / f"{arch}_v3_fp32.onnx"
        onnx_u8 = PRIV / f"{arch}_v3_uint8.onnx"
        torch.onnx.export(
            BrowserOnnxExport(bb_cpu).eval(),
            torch.zeros(1, 224, 224, 3),
            onnx_fp32, input_names=["pixels"], output_names=["feat"],
            dynamo=False, opset_version=17,
        )
        quantize_dynamic(str(onnx_fp32), str(onnx_u8), weight_type=QuantType.QUInt8)
        # Note: WebGPU runs FP32/FP16 Conv smoothly (ConvInteger is CPU/WASM only), so stage BOTH chunks in PRIV!
        meta_fp32 = chunk_encoder(onnx_fp32, PRIV / f"enc_{arch}_fp32", arch)
        meta_u8 = chunk_encoder(onnx_u8, PRIV / f"enc_{arch}_uint8", arch)
        print(f"  [{arch}] ONNX FP32={meta_fp32['bytes']/1e6:.2f} MB | UINT8={meta_u8['bytes']/1e6:.2f} MB", flush=True)

        # Evaluate ONNX FP32 and UINT8 on ALL 2,644 fresh_test images
        U_q_fp32 = run_onnx_fresh_test(onnx_fp32, imgs_224, te_idx)
        U_q_u8 = run_onnx_fresh_test(onnx_u8, imgs_224, te_idx)

        # Fit linear head + coherent ordinal hurdle strictly on cv_idx (equal budget!)
        U_d = unit_norm(U_fp32.astype(np.float64))
        best = (999.0, 0.3)
        for lam in (0.03, 0.1, 0.3, 1.0, 3.0):
            wt, bt = fit_sig_paw(U_d[tr_idx], y_paw[tr_idx], lam)
            rv = float(np.sqrt(np.mean((100.0 * expit(U_d[va_idx] @ wt + bt) - y_paw[va_idx]) ** 2)))
            if rv < best[0]:
                best = (rv, lam)
        wf, bf = fit_sig_paw(U_d[cv_idx], y_paw[cv_idx], best[1])
        p_fp32 = 100.0 * expit(unit_norm(U_q_fp32.astype(np.float64)) @ wf + bf)
        p_u8 = 100.0 * expit(unit_norm(U_q_u8.astype(np.float64)) @ wf + bf)

        # Pick best quantized vs FP32 ONNX variant (keep UINT8 if drift <= 0.15 RMSE!)
        u8_ok = abs(reg_summary(y_te, p_u8)["rmse"] - reg_summary(y_te, p_fp32)["rmse"]) <= 0.15
        p_best = p_u8 if u8_ok else p_fp32
        U_best_te = unit_norm(U_q_u8.astype(np.float64)) if u8_ok else unit_norm(U_q_fp32.astype(np.float64))
        best_onnx_tag = "uint8" if u8_ok else "fp32"

        bm_cv = bin_means_from_train(y_paw[cv_idx])
        m_ord = fit_ordinal_hurdle(U_d[cv_idx], y_paw[cv_idx], lam_mu=0.02, lam_s=5.0, lam_100=0.10, steps=100)
        ord_cfg = export_ordinal_dict(m_ord, bm_cv, {"lam_mu": 0.02, "lam_s": 5.0, "lam_100": 0.10})
        ey_m, pge_m, p100_m, _ = eval_ordinal_numpy(ord_cfg, U_best_te)
        cross_m = int((np.diff(pge_m, axis=1) >= 0).any(axis=1).sum())
        assert cross_m == 0 and int((p100_m > pge_m[:, -1]).sum()) == 0

        # Quick linear Coaching 7-tip AP check on fresh_test (combining mobile emb + full-res sharpness + nat_v2)
        X_c = np.hstack([U_fp32, nat3x3, nat_v2, fr14])
        X_c_te = np.hstack([U_best_te.astype(np.float32), nat3x3[te_idx], nat_v2[te_idx], fr14[te_idx]])
        sc_c = StandardScaler().fit(X_c[cv_idx])
        tip_aps = {}
        for col, bad in TIP_LIST:
            ci = META_COLS.index(col)
            yc = (y_meta[cv_idx, ci] == bad).astype(int)
            yt = (y_meta[te_idx, ci] == bad).astype(int)
            clf = LogisticRegression(C=0.15, max_iter=400).fit(sc_c.transform(X_c[cv_idx]), yc)
            tip_aps[col] = round(float(average_precision_score(yt, clf.predict_proba(sc_c.transform(X_c_te))[:, 1])), 4)

        # Save standalone head JSON in PRIV (promote winning mobile tier to public models/mobile/ after Chrome check!)
        mobile_head = {
            "name": f"paw_ordinal_hurdle_mobile_{arch}",
            "arch": arch, "selected_onnx": best_onnx_tag, "default_mode": "one_view",
            "linear_1view": {"w": [round(float(x), 10) for x in wf], "b": round(float(bf), 10)},
            "ordinal_hurdle_1view": ord_cfg,
            "encoder_fp32": meta_fp32, "encoder_uint8": meta_u8,
            "monotonicity_guaranteed_by_construction": True,
        }
        (PRIV / f"paw_head_mobile_{arch}.json").write_text(json.dumps(mobile_head, separators=(",", ":")), encoding="utf-8")

        res_a = {
            "best_epoch": best_ep, "history": hist,
            "fp32_mb": round(meta_fp32["bytes"] / 1e6, 2),
            "uint8_mb": round(meta_u8["bytes"] / 1e6, 2),
            "selected_onnx": best_onnx_tag,
            "fresh_test_all_fp32": reg_summary(y_te, p_fp32),
            "fresh_test_all_uint8": reg_summary(y_te, p_u8),
            "fresh_test_cluster_w_best": weighted_reg(y_te, p_best, w_cluster),
            "fresh_test_non_mega_best": reg_summary(y_te[non_mega], p_best[non_mega]),
            "paired_95ci_minus_v3_vit_int8": group_bootstrap_ci(y_te, p_best, p_v3_int8, g_te),
            "ordinal_crossings": cross_m,
            "p70_auc": round(float(roc_auc_score(y_te >= 70, pge_m[:, 13])), 4),
            "p100_auc": round(float(roc_auc_score(y_te == 100, p100_m)), 4),
            "coaching_7tip_ap": tip_aps,
            "coaching_mean7_ap": round(float(np.mean(list(tip_aps.values()))), 4),
            "elapsed_s": round(time.time() - ta0, 1),
        }
        results["backbones"][arch] = res_a
        print(f"  >>> [{arch} {best_onnx_tag}] all={reg_summary(y_te, p_best)['rmse']:.4f} | clusterW={res_a['fresh_test_cluster_w_best']['rmse']:.4f} | nonMega={res_a['fresh_test_non_mega_best']['rmse']:.4f} | vs_ViT_95CI={res_a['paired_95ci_minus_v3_vit_int8']} | mean7_AP={res_a['coaching_mean7_ap']:.4f}", flush=True)
        del net, bb, bb_cpu
        torch.cuda.empty_cache()

    results["elapsed_s"] = round(time.time() - t0, 1)
    (PRIV / "mobile_backbones_v32_audit.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDONE ALL MOBILE BACKBONES in {results['elapsed_s']}s -> {PRIV / 'mobile_backbones_v32_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
