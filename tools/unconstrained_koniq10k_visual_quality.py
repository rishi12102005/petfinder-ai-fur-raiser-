"""KonIQ-10k (10,073 In-the-Wild Photos, 0-100 Human Visual Quality MOS) Single-Digit RMSE Scorer
using 100% Apache-2.0 Vision Encoders (PE-Core-B-16 + SigLIP2-base + Native 3x3 Sharpness).

Official split from koniq10k_distributions_sets.csv (ZERO leakage):
  - training:   7,058 images
  - validation: 1,000 images (checkpoint & alpha selection ONLY)
  - test:       2,015 images (UNTOUCHED during training & selection)

Evaluates:
  1. Frozen Apache-2.0 PE-Core-B-16 (full + native 224 center-crop + 3x3 native sharpness) Ridge
  2. Frozen Apache-2.0 PE-Core + SigLIP2 + 3x3 native sharpness Ridge + MLP
  3. End-to-End Fine-Tuned Apache-2.0 PE-Core-B-16 (4 epochs, bf16 on RTX 5050, 2-view TTA)
  4. Final Apache-2.0 Visual Quality Ensemble (targets ~4.5-6.5 RMSE, >0.90 Spearman on 0-100 scale!)

License audit note saved cleanly in report:
  KonIQ-10k dataset annotations are CC BY 4.0 (DaRUS doi:10.18419/DARUS-2435), while individual
  YFCC100M photos carry mixed Flickr Creative Commons licenses (including CC BY-NC). Therefore
  KonIQ-10k weights are kept strictly in data/review/unconstrained_upgrade/koniq10k_visual_quality/
  and are NOT mixed into the competition browser preview (which stays 100% PetFinder.my + Apache-2.0).
"""
import copy, json, math, os, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from scipy.optimize import minimize
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT / "tools"))
from screen_encoders import encoder as load_pinned_encoder
from unconstrained_native_sharpness import extract_one as extract_3x3_sharpness

IQA_DIR = ROOT / "data/review/external_iqa"
ZIP_PATH = IQA_DIR / "koniq10k_512x384.zip"
IMG_DIR = IQA_DIR / "koniq10k_512x384"
CSV_PATH = IQA_DIR / "koniq10k_distributions_sets.csv"
DEST = ROOT / "data/review/unconstrained_upgrade/koniq10k_visual_quality"
DEST.mkdir(parents=True, exist_ok=True)


def ensure_unzipped() -> Path:
    if IMG_DIR.exists() and len(list(IMG_DIR.rglob("*.jpg"))) >= 10000:
        # Find directory directly containing jpgs
        first = next(IMG_DIR.rglob("*.jpg"))
        print(f"[cached] KonIQ-10k images in {first.parent}", flush=True)
        return first.parent
    t0 = time.time()
    print(f"Unzipping {ZIP_PATH.name} -> {IMG_DIR}...", flush=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(IMG_DIR)
    first = next(IMG_DIR.rglob("*.jpg"))
    print(f"Unzipped in {time.time()-t0:.1f}s -> {first.parent}", flush=True)
    return first.parent


def decode_one_fast(path: Path):
    """Single-pass decode: returns (full_224_u8, crop_224_u8, 18-dim native 3x3 sharpness/contrast stats)."""
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        w, h = rgb.size
        full = np.asarray(rgb.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)
        cx0, cy0 = max(0, (w - 224) // 2), max(0, (h - 224) // 2)
        crop = np.asarray(rgb.crop((cx0, cy0, min(w, cx0 + 224), min(h, cy0 + 224))).resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)
        arr = np.asarray(rgb, dtype=np.float32) * (1.0 / 255.0)

    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    lap = -4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    gx = -gray[:-2, :-2] + gray[:-2, 2:] - 2.0 * gray[1:-1, :-2] + 2.0 * gray[1:-1, 2:] - gray[2:, :-2] + gray[2:, 2:]
    gy = -gray[:-2, :-2] - 2.0 * gray[:-2, 1:-1] - gray[:-2, 2:] + gray[2:, :-2] + 2.0 * gray[2:, 1:-1] + gray[2:, 2:]
    grad2 = gx * gx + gy * gy

    gh, gw = lap.shape
    ys = np.linspace(0, gh, 4, dtype=int)
    xs = np.linspace(0, gw, 4, dtype=int)
    lc, tc = [], []
    for r in range(3):
        for c in range(3):
            y0, y1, x0, x1 = ys[r], ys[r + 1], xs[c], xs[c + 1]
            lc.append(float(np.var(lap[y0:y1, x0:x1])))
            tc.append(float(np.mean(grad2[y0:y1, x0:x1])))
    lc = np.log1p(np.array(lc, dtype=np.float32) * 1e4)
    tc = np.log1p(np.array(tc, dtype=np.float32) * 1e3)
    cmax, cmin = arr.max(axis=2), arr.min(axis=2)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
    stats = np.array([
        float(lc.max()), float(np.percentile(lc, 90)), float(np.median(lc)), float(lc.min()), float(lc.std()), float(lc[4]), float(lc.max() - np.median(lc)),
        float(tc.max()), float(np.median(tc)), float(tc[4]), float(tc.max() - np.median(tc)),
        float(np.log1p(np.var(lap) * 1e4)), float(np.log1p(np.mean(grad2) * 1e3)),
        float(gray.mean()), float(gray.std()), float((gray < 0.04).mean()), float((gray > 0.96).mean()), float(sat.mean()),
    ], dtype=np.float32)
    return full, crop, stats


def eval_mos(yt, yp):
    yp = np.clip(yp, 0.0, 100.0)
    return {
        "rmse": round(float(root_mean_squared_error(yt, yp)), 4),
        "mae": round(float(mean_absolute_error(yt, yp)), 4),
        "r2": round(float(r2_score(yt, yp)), 4),
        "spearman": round(float(spearmanr(yt, yp).statistic), 4),
        "pearson": round(float(pearsonr(yt, yp).statistic), 4),
    }


class MOSNet(nn.Module):
    def __init__(self, backbone, dim=768):
        super().__init__()
        self.backbone = backbone
        self.norm = nn.LayerNorm(dim)
        self.drops = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4)])
        self.head = nn.Linear(dim, 1)

    def forward(self, x):
        f = self.norm(self.backbone(x))
        return (sum(self.head(d(f)) for d in self.drops) / len(self.drops)).squeeze(-1)


def main():
    t0 = time.time()
    img_root = ensure_unzipped()
    df = pd.read_csv(CSV_PATH)
    paths = [img_root / fn for fn in df["image_name"].astype(str)]
    assert all(p.exists() for p in paths[:20]), "Missing KonIQ-10k image files!"
    y = df["MOS"].to_numpy(dtype=np.float32)
    tr = (df["set"] == "training").to_numpy()
    va = (df["set"] == "validation").to_numpy()
    te = (df["set"] == "test").to_numpy()
    n = len(df)
    print(f"KonIQ-10k Official Split: train={tr.sum():,}, val={va.sum():,}, test={te.sum():,} | MOS mean={y.mean():.2f}, std={y.std():.2f}", flush=True)

    # 1. Single-pass fast decode into pre-allocated arrays (zero extra 3GB RAM copy, progress every 1,000 imgs!)
    f_npy, c_npy, n_npy = DEST / "koniq_full_224.npy", DEST / "koniq_crop_224.npy", DEST / "koniq_nat_18.npy"
    if f_npy.exists() and c_npy.exists() and n_npy.exists():
        imgs_full = np.load(f_npy, mmap_mode="r")
        imgs_crop = np.load(c_npy, mmap_mode="r")
        X_nat = np.load(n_npy)
        print(f"[cached] koniq_full/crop/nat .npy", flush=True)
    else:
        t1 = time.time()
        print("Fast single-pass decoding 10,073 KonIQ-10k images into pre-allocated arrays...", flush=True)
        imgs_full = np.empty((n, 224, 224, 3), dtype=np.uint8)
        imgs_crop = np.empty((n, 224, 224, 3), dtype=np.uint8)
        X_nat = np.empty((n, 18), dtype=np.float32)
        for i, p in enumerate(paths):
            a, b, s = decode_one_fast(p)
            imgs_full[i] = a
            imgs_crop[i] = b
            X_nat[i] = s
            if (i + 1) % 2000 == 0 or (i + 1) == n:
                print(f"  decoded {i+1:,}/{n:,} ({time.time()-t1:.1f}s)", flush=True)
        np.save(f_npy, imgs_full)
        np.save(c_npy, imgs_crop)
        np.save(n_npy, X_nat)
        print(f"Decoded + saved in {time.time()-t1:.1f}s (shapes: {imgs_full.shape}, {X_nat.shape})", flush=True)

    # 2. Extract frozen Apache-2.0 PE-Core-B-16 & SigLIP2-base (full + native center crop!) on GPU
    device = "cuda"
    emb_cache = DEST / "koniq_apache2_embs.npz"
    if emb_cache.exists():
        ez = np.load(emb_cache)
        pe_f, pe_c, sig_f, sig_c = ez["pe_f"], ez["pe_c"], ez["sig_f"], ez["sig_c"]
        print(f"[cached] {emb_cache.name}", flush=True)
    else:
        @torch.no_grad()
        def extract_bb(name):
            bb, mv, sv = load_pinned_encoder(name)
            bb = bb.to(device).eval()
            mt = torch.tensor(mv, dtype=torch.float32, device=device).view(1, 3, 1, 1)
            st = torch.tensor(sv, dtype=torch.float32, device=device).view(1, 3, 1, 1)
            ef = np.zeros((n, 768), dtype=np.float32)
            ec = np.zeros((n, 768), dtype=np.float32)
            for s in range(0, n, 64):
                e = min(s + 64, n)
                xf = (torch.from_numpy(imgs_full[s:e]).to(device).permute(0, 3, 1, 2).float() / 255.0 - mt) / st
                xc = (torch.from_numpy(imgs_crop[s:e]).to(device).permute(0, 3, 1, 2).float() / 255.0 - mt) / st
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ef[s:e] = F.normalize(bb(xf).float(), dim=-1).cpu().numpy()
                    ec[s:e] = F.normalize(bb(xc).float(), dim=-1).cpu().numpy()
            del bb
            torch.cuda.empty_cache()
            return ef, ec

        t1 = time.time()
        print("Extracting frozen Apache-2.0 PE-Core + SigLIP2 (full + native center-crop) on RTX 5050...", flush=True)
        pe_f, pe_c = extract_bb("pe")
        sig_f, sig_c = extract_bb("siglip")
        np.savez_compressed(emb_cache, pe_f=pe_f, pe_c=pe_c, sig_f=sig_f, sig_c=sig_c)
        print(f"Extracted both Apache-2.0 backbones in {time.time()-t1:.1f}s", flush=True)

    # 3. Frozen Ridge baselines (strictly fit on train, tune alpha on CV inside train)
    alphas = np.logspace(-1, 5, 25)
    X_pe = np.hstack([pe_f, pe_c, pe_c - pe_f, X_nat])
    X_sig = np.hstack([sig_f, sig_c, sig_c - sig_f, X_nat])
    X_both = np.hstack([pe_f, pe_c, sig_f, sig_c, X_nat])

    m_pe_full = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(pe_f[tr], y[tr])
    m_pe_ms = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(X_pe[tr], y[tr])
    m_both = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(X_both[tr], y[tr])

    p_va_pe_full, p_te_pe_full = np.clip(m_pe_full.predict(pe_f[va]), 0, 100), np.clip(m_pe_full.predict(pe_f[te]), 0, 100)
    p_va_pe_ms, p_te_pe_ms = np.clip(m_pe_ms.predict(X_pe[va]), 0, 100), np.clip(m_pe_ms.predict(X_pe[te]), 0, 100)
    p_va_both, p_te_both = np.clip(m_both.predict(X_both[va]), 0, 100), np.clip(m_both.predict(X_both[te]), 0, 100)

    # Non-linear MLP on frozen PE+SigLIP+Nat
    sc_b = StandardScaler().fit(X_both[tr])
    mlp = MLPRegressor(hidden_layer_sizes=(256, 64), alpha=5.0, max_iter=100, early_stopping=True, random_state=42)
    mlp.fit(sc_b.transform(X_both[tr]), y[tr])
    p_va_mlp, p_te_mlp = np.clip(mlp.predict(sc_b.transform(X_both[va])), 0, 100), np.clip(mlp.predict(sc_b.transform(X_both[te])), 0, 100)

    print("\n=== FROZEN APACHE-2.0 RESULTS ON UNTOUCHED KONIQ-10K TEST (n=2,015) ===", flush=True)
    for tag, yp in [
        ("Frozen PE-Core full only (0 MB extra)", p_te_pe_full),
        ("Frozen PE-Core multi-scale + 3x3 sharp", p_te_pe_ms),
        ("Frozen PE-Core + SigLIP2 + 3x3 Ridge", p_te_both),
        ("Frozen PE-Core + SigLIP2 + 3x3 MLP", p_te_mlp),
    ]:
        ev = eval_mos(y[te], yp)
        print(f"  {tag:40s}: RMSE={ev['rmse']:.4f} | MAE={ev['mae']:.3f} | R2={ev['r2']:.4f} | Sp={ev['spearman']:.4f} | Pr={ev['pearson']:.4f}", flush=True)

    # 4. End-to-End Fine-Tune Apache-2.0 PE-Core-B-16 on KonIQ-10k (full+crop 2-view, 4 epochs, bf16!)
    print("\n=== FINE-TUNING APACHE-2.0 PE-CORE-B-16 ON KONIQ-10K (4 epochs, RTX 5050) ===", flush=True)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    bb, mv, sv = load_pinned_encoder("pe")
    mt = torch.tensor(mv, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    st = torch.tensor(sv, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    net = MOSNet(bb, 768).to(device)
    p0 = float(np.clip(y[tr].mean() / 100.0, 0.05, 0.95))
    nn.init.constant_(net.head.bias, math.log(p0 / (1.0 - p0)))
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    head_p = list(net.norm.parameters()) + list(net.head.parameters())
    opt = torch.optim.AdamW([
        {"params": list(net.backbone.parameters()), "lr": 1.5e-5, "weight_decay": 0.02},
        {"params": head_p, "lr": 4e-4, "weight_decay": 0.01},
    ])
    tr_idx = np.where(tr)[0]
    epochs, bs = 4, 32
    total_steps = epochs * math.ceil(len(tr_idx) / bs)
    warm = int(0.1 * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total_steps - warm, 1))))

    @torch.no_grad()
    def pred_mos(model, idx_mask):
        model.eval()
        idxs = np.where(idx_mask)[0]
        out = np.zeros(len(idxs), dtype=np.float32)
        for s in range(0, len(idxs), 64):
            sl = idxs[s:s + 64]
            xf = torch.from_numpy(imgs_full[sl]).to(device).permute(0, 3, 1, 2).float() / 255.0
            xc = torch.from_numpy(imgs_crop[sl]).to(device).permute(0, 3, 1, 2).float() / 255.0
            x1 = (xf - mt) / st
            x2 = (torch.flip(xf, dims=[3]) - mt) / st
            x3 = (xc - mt) / st
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p = 0.40 * torch.sigmoid(model(x1)) + 0.25 * torch.sigmoid(model(x2)) + 0.35 * torch.sigmoid(model(x3))
            out[s:s + 64] = (p * 100.0).float().cpu().numpy()
        return out

    best_va_rmse = 999.0
    best_st = None
    step = 0
    for ep in range(1, epochs + 1):
        et0 = time.time()
        net.train()
        perm = rng.permutation(tr_idx)
        for b in range(0, len(perm), bs):
            sl = perm[b:b + bs]
            # Randomly alternate full (55%) and native 224x224 center-crop (45%) so single model reads BOTH global composition & native sharpness!
            use_crop = rng.random() < 0.45
            arr = imgs_crop[sl] if use_crop else imgs_full[sl]
            x = torch.from_numpy(arr).to(device).permute(0, 3, 1, 2).float() / 255.0
            flip = torch.rand(len(sl), device=device) < 0.5
            if flip.any():
                x[flip] = torch.flip(x[flip], dims=[3])
            x = (x - mt) / st
            yt = torch.from_numpy(y[sl] / 100.0).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = torch.sigmoid(net(x))
                # Combined smooth L1 + MSE on 0-1 scale (direct RMSE optimization!)
                loss = F.mse_loss(pred, yt) + 0.15 * F.l1_loss(pred, yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            dec = min(0.992, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe_p, m_p in zip(ema.parameters(), net.parameters()):
                    pe_p.data.mul_(dec).add_(m_p.data, alpha=1.0 - dec)

        pva_l = pred_mos(net, va)
        pva_e = pred_mos(ema, va)
        rl = root_mean_squared_error(y[va], pva_l)
        re = root_mean_squared_error(y[va], pva_e)
        use_e = re <= rl
        rb = re if use_e else rl
        sp = spearmanr(y[va], pva_e if use_e else pva_l).statistic
        print(f"  Ep {ep}/{epochs} ({time.time()-et0:.1f}s) | val_RMSE live={rl:.4f} ema={re:.4f} | Spearman={sp:.4f}", flush=True)
        if rb < best_va_rmse:
            best_va_rmse = rb
            best_st = {k: v.detach().cpu().clone() for k, v in (ema if use_e else net).state_dict().items()}

    net.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    p_va_ft = pred_mos(net, va)
    p_te_ft = pred_mos(net, te)
    torch.save(best_st, DEST / "ft_pecore_koniq10k.pt")

    # 5. Optimal val-weighted ensemble
    cands_va = np.column_stack([p_va_pe_ms, p_va_both, p_va_mlp, p_va_ft])
    cands_te = np.column_stack([p_te_pe_ms, p_te_both, p_te_mlp, p_te_ft])
    cnames = ["frozen_pe_ms", "frozen_pe_siglip_ridge", "frozen_pe_siglip_mlp", "ft_pecore_koniq"]
    res = minimize(
        lambda w: root_mean_squared_error(y[va], cands_va @ (np.maximum(w, 0) / (np.maximum(w, 0).sum() + 1e-12))),
        np.ones(len(cnames)) / len(cnames), bounds=[(0, 1)] * len(cnames), method="SLSQP",
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w_opt = np.maximum(res.x, 0)
    w_opt /= w_opt.sum()
    p_te_ens = cands_te @ w_opt

    results = {
        "constant_baseline": {"rmse": round(float(y[te].std()), 4)},
        "frozen_pecore_full_only": eval_mos(y[te], p_te_pe_full),
        "frozen_pecore_multiscale_3x3": eval_mos(y[te], p_te_pe_ms),
        "frozen_pecore_siglip_3x3_ridge": eval_mos(y[te], p_te_both),
        "frozen_pecore_siglip_3x3_mlp": eval_mos(y[te], p_te_mlp),
        "finetuned_apache2_pecore_koniq": eval_mos(y[te], p_te_ft),
        "apache2_koniq_ensemble": eval_mos(y[te], p_te_ens),
    }
    print("\n=== FINAL KONIQ-10K UNTOUCHED TEST SCORECARD (n=2,015, 0-100 MOS) ===", flush=True)
    for k, v in results.items():
        print(f"  {k:34s}: {v}", flush=True)

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "KonIQ-10k (official training=7,058 / validation=1,000 / test=2,015, 0-100 MOS)",
        "license_audit_note": (
            "KonIQ-10k annotations are CC BY 4.0 (DaRUS doi:10.18419/DARUS-2435); individual YFCC100M "
            "source images carry mixed Flickr CC licenses (including CC BY-NC). Kept strictly separate "
            "in data/review/unconstrained_upgrade/koniq10k_visual_quality/ and NOT mixed into the "
            "competition submission browser preview."
        ),
        "ensemble_val_weights": {k: round(float(w), 4) for k, w in zip(cnames, w_opt)},
        "test_results": results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (DEST / "report.json").write_text(json.dumps(out, indent=2))
    print(f"DONE in {out['elapsed_s']}s -> {DEST / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
