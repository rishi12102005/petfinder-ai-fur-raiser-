"""Step 3 & 4 (Pawpularity 16.x Gold Push): 5-Fold Full-Data (n=8,446) Stratified LoRA Fine-Tuning
of High-Res Apache-2.0 Large Backbones (SigLIP2-SO400M-384 and PE-Core-L-14-336) on RTX 5050 (8.55 GB).

Key design for 8.55 GB VRAM & Kaggle Gold Pawpularity accuracy:
  - Zero-dependency PyTorch LoRA (r=16, alpha=32, dropout=0.05) on all attention & MLP linear layers
  - Pure Pawpularity objective: BCEWithLogitsLoss(y/100) + 0.15 * MSE(sigmoid, y/100) + Mixup(0.4)
  - 5 stratified folds on ALL 8,446 (train+val) rows (exact folds_5_8446.npy)
  - Gradient checkpointing + bf16 + batch_size=8 x grad_accum=4 (effective BS=32)
  - Saves per-fold OOF & test predictions + fine-tuned embeddings (resume-safe!)

Usage:
  python tools/paw_gold_5fold_lora.py siglip400 3
  python tools/paw_gold_5fold_lora.py pecore_l 3
"""
import copy, json, math, os, sys, time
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
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT / "tools"))
from paw_gold_highres_extract_and_svr import load_pecore_l14_336, load_siglip2_so400m_384

PAW_DIR = ROOT / "data/petfinder-pawpularity-score"
PAW_IMG = PAW_DIR / "train"
TIPS_V2 = ROOT / "data/review/verified_photo_tips_v2"
DEST = ROOT / "data/review/paw_gold_push"
DEST.mkdir(parents=True, exist_ok=True)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b) * self.scale


def inject_lora(module: nn.Module, r=16, alpha=32.0, dropout=0.05, last_k_blocks=16):
    """Freeze all base params and inject LoRA onto the top transformer blocks."""
    for p in module.parameters():
        p.requires_grad_(False)

    # Locate block container (timm: .blocks, HF SigLIP2: .encoder.layers)
    blocks = None
    if hasattr(module, "blocks"):
        blocks = module.blocks
    elif hasattr(module, "encoder") and hasattr(module.encoder, "layers"):
        blocks = module.encoder.layers

    target_roots = list(blocks[-last_k_blocks:]) if blocks is not None else [module]
    n_injected = 0
    for root in target_roots:
        for name, child in list(root.named_modules()):
            if isinstance(child, nn.Linear) and min(child.in_features, child.out_features) >= 64:
                parts = name.split(".")
                parent = root
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                n_injected += 1
    return n_injected


class PawLoRANet(nn.Module):
    def __init__(self, backbone, dim: int, is_hf_siglip: bool):
        super().__init__()
        self.backbone = backbone
        self.is_hf_siglip = is_hf_siglip
        self.norm = nn.LayerNorm(dim)
        self.drops = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.head = nn.Linear(dim, 1)

    def forward(self, x, return_emb=False):
        feat = self.backbone(pixel_values=x).pooler_output if self.is_hf_siglip else self.backbone(x)
        fn = self.norm(feat)
        logit_p = (sum(self.head(d(fn)) for d in self.drops) / len(self.drops)).squeeze(-1)
        if return_emb:
            return logit_p, feat
        return logit_p


def load_or_cache_highres(all_ids: list[str], sz: int) -> np.ndarray:
    cache = DEST / f"paw_pixels_{sz}_u8.npy"
    if cache.exists():
        arr = np.load(cache, mmap_mode="r")
        if len(arr) == len(all_ids):
            print(f"[cached mmap] {cache.name} {arr.shape}", flush=True)
            return arr
    t0 = time.time()
    print(f"Pre-decoding {len(all_ids):,} Pawpularity images to {sz}x{sz} uint8 mmap...", flush=True)
    arr = np.empty((len(all_ids), sz, sz, 3), dtype=np.uint8)
    for i, pid in enumerate(all_ids):
        with Image.open(PAW_IMG / f"{pid}.jpg") as im:
            arr[i] = np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.uint8)
        if (i + 1) % 2500 == 0 or (i + 1) == len(all_ids):
            print(f"  decoded {i+1:,}/{len(all_ids):,} ({time.time()-t0:.1f}s)", flush=True)
    np.save(cache, arr)
    del arr
    return np.load(cache, mmap_mode="r")


def aug_gpu(x: torch.Tensor) -> torch.Tensor:
    B = x.shape[0]
    flip = torch.rand(B, device=x.device) < 0.5
    if flip.any():
        x[flip] = torch.flip(x[flip], dims=[3])
    bj = 1.0 + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.18
    cj = 1.0 + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.18
    mu = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mu) * cj + mu * bj
    return x.clamp_(0.0, 1.0)


@torch.no_grad()
def predict_2tta(model, imgs_mmap, idxs, mt, st, bs=16, device="cuda"):
    model.eval()
    n = len(idxs)
    preds = np.zeros(n, dtype=np.float32)
    embs = None
    for s in range(0, n, bs):
        sl = idxs[s:s + bs]
        x = torch.from_numpy(np.array(imgs_mmap[sl])).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        xo = (x - mt) / st
        xf = (torch.flip(x, dims=[3]) - mt) / st
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p1, e1 = model(xo, return_emb=True)
            p2, e2 = model(xf, return_emb=True)
        preds[s:s + len(sl)] = (0.5 * (torch.sigmoid(p1) + torch.sigmoid(p2)) * 100.0).float().cpu().numpy()
        e_avg = (0.5 * (F.normalize(e1.float(), dim=-1) + F.normalize(e2.float(), dim=-1))).cpu().numpy()
        if embs is None:
            embs = np.zeros((n, e_avg.shape[1]), dtype=np.float32)
        embs[s:s + len(sl)] = e_avg
    return preds, embs


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "siglip400"
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    assert tag in ("siglip400", "pecore_l")
    is_hf = (tag == "siglip400")
    sz = 384 if is_hf else 336
    dim = 1152 if is_hf else 1024

    t0 = time.time()
    out_dir = DEST / f"lora5f_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    paw = pd.read_csv(PAW_DIR / "train.csv")
    val_npz = np.load(TIPS_V2 / "val_predictions.npz", allow_pickle=True)
    test_npz = np.load(TIPS_V2 / "test_predictions.npz", allow_pickle=True)
    val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    paw_idx = paw.set_index("Id")
    train_ids = [pid for pid in paw_idx.index if pid not in set(val_ids) and pid not in set(test_ids)]
    all_ids = train_ids + val_ids + test_ids
    n_cv = len(train_ids) + len(val_ids)
    te_idx = np.arange(n_cv, len(all_ids))
    y = paw_idx.loc[all_ids, "Pawpularity"].to_numpy(dtype=np.float32)
    y_cv, y_te = y[:n_cv], y[n_cv:]

    folds = np.load(DEST / "folds_5_8446.npy")
    imgs = load_or_cache_highres(all_ids, sz)

    device = "cuda"
    mt = torch.tensor((0.5, 0.5, 0.5), dtype=torch.float32, device=device).view(1, 3, 1, 1)
    st = torch.tensor((0.5, 0.5, 0.5), dtype=torch.float32, device=device).view(1, 3, 1, 1)

    oof_preds = np.zeros(n_cv, dtype=np.float32)
    oof_embs = np.zeros((n_cv, dim), dtype=np.float32)
    te_preds_folds = np.zeros((5, len(te_idx)), dtype=np.float32)
    te_embs_sum = np.zeros((len(te_idx), dim), dtype=np.float32)

    for f in range(5):
        f_ckpt = out_dir / f"fold_{f}.npz"
        va_idx = np.where(folds == f)[0]
        tr_idx = np.where(folds != f)[0]
        if f_ckpt.exists():
            fz = np.load(f_ckpt)
            oof_preds[va_idx] = fz["va_pred"]
            oof_embs[va_idx] = fz["va_emb"]
            te_preds_folds[f] = fz["te_pred"]
            te_embs_sum += fz["te_emb"] / 5.0
            print(f"[cached] {tag} fold {f}: val_RMSE={root_mean_squared_error(y[va_idx], fz['va_pred']):.4f}", flush=True)
            continue

        ft0 = time.time()
        torch.manual_seed(42 + f)
        rng = np.random.default_rng(42 + f)

        bb, _, _, _ = load_siglip2_so400m_384(device) if is_hf else load_pecore_l14_336(device)
        # Enable gradient checkpointing to stay well under 8.55 GB VRAM!
        if hasattr(bb, "gradient_checkpointing_enable"):
            bb.gradient_checkpointing_enable()
        elif hasattr(bb, "set_grad_checkpointing"):
            bb.set_grad_checkpointing(True)
        n_inj = inject_lora(bb, r=16, alpha=32.0, dropout=0.05, last_k_blocks=12)
        net = PawLoRANet(bb, dim=dim, is_hf_siglip=is_hf).to(device)
        p0 = float(np.clip(y[tr_idx].mean() / 100.0, 0.05, 0.95))
        nn.init.constant_(net.head.bias, math.log(p0 / (1.0 - p0)))

        lora_params = [p for n_, p in net.backbone.named_parameters() if p.requires_grad]
        head_params = list(net.norm.parameters()) + list(net.head.parameters())
        opt = torch.optim.AdamW([
            {"params": lora_params, "lr": 1.2e-4, "weight_decay": 0.02},
            {"params": head_params, "lr": 6.0e-4, "weight_decay": 0.01},
        ])

        bs, accum = (8, 4) if is_hf else (8, 4)
        total_opt_steps = epochs * math.ceil(len(tr_idx) / (bs * accum))
        warm = max(1, int(0.12 * total_opt_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(total_opt_steps - warm, 1)))
        )

        print(f"\n=== {tag.upper()} FOLD {f}/4 (LoRA layers={n_inj}, trainable={sum(p.numel() for p in net.parameters() if p.requires_grad)/1e6:.2f}M) ===", flush=True)
        best_r, best_va_p, best_va_e, best_w = 999.0, None, None, None

        for ep in range(1, epochs + 1):
            et0 = time.time()
            net.train()
            perm = rng.permutation(tr_idx)
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for bi, b0 in enumerate(range(0, len(perm), bs)):
                sl = perm[b0:b0 + bs]
                x = torch.from_numpy(np.array(imgs[sl])).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                x = (aug_gpu(x) - mt) / st
                yt = torch.from_numpy(y[sl] / 100.0).to(device, non_blocking=True)
                if rng.random() < 0.40 and len(sl) > 1:
                    lam = float(rng.beta(0.4, 0.4))
                    sh = torch.randperm(len(sl), device=device)
                    x = lam * x + (1.0 - lam) * x[sh]
                    yt = lam * yt + (1.0 - lam) * yt[sh]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lp = net(x)
                    loss = (F.binary_cross_entropy_with_logits(lp, yt) + 0.15 * F.mse_loss(torch.sigmoid(lp), yt)) / accum
                loss.backward()
                loss_sum += float(loss.item() * accum) * len(sl)

                if (bi + 1) % accum == 0 or (b0 + bs >= len(perm)):
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

            vp, ve = predict_2tta(net, imgs, va_idx, mt, st, bs=16, device=device)
            vr = float(root_mean_squared_error(y[va_idx], vp))
            vsp = float(spearmanr(y[va_idx], vp).statistic)
            print(f"  Fold {f} Ep {ep}/{epochs} ({time.time()-et0:.1f}s) | loss={loss_sum/len(tr_idx):.4f} | val_RMSE={vr:.4f} | sp={vsp:.4f}", flush=True)
            if vr < best_r:
                best_r, best_va_p, best_va_e = vr, vp, ve
                best_w = {k: v.detach().cpu().clone() for k, v in net.state_dict().items() if "lora_" in k or k.startswith(("norm.", "head."))}

        # Load best fold LoRA+head weights -> predict untouched test with 2-view TTA
        cur_sd = net.state_dict()
        for k, v in best_w.items():
            cur_sd[k] = v.to(device)
        net.load_state_dict(cur_sd)
        tp, te = predict_2tta(net, imgs, te_idx, mt, st, bs=16, device=device)
        tr_rmse = float(root_mean_squared_error(y_te, tp))
        print(f"  >>> Fold {f} DONE ({time.time()-ft0:.0f}s): best_val_RMSE={best_r:.4f} | fold_test_RMSE={tr_rmse:.4f}", flush=True)

        np.savez_compressed(f_ckpt, va_pred=best_va_p, va_emb=best_va_e, te_pred=tp, te_emb=te)
        oof_preds[va_idx] = best_va_p
        oof_embs[va_idx] = best_va_e
        te_preds_folds[f] = tp
        te_embs_sum += te / 5.0

        del net, bb, opt, sched
        torch.cuda.empty_cache()

    te_avg = te_preds_folds.mean(axis=0)
    oof_rmse = float(root_mean_squared_error(y_cv, oof_preds))
    te_rmse = float(root_mean_squared_error(y_te, te_avg))
    te_sp = float(spearmanr(y_te, te_avg).statistic)
    te_pr = float(pearsonr(y_te, te_avg).statistic)
    te_r2 = float(r2_score(y_te, te_avg))

    print(f"\n=== FINAL 5-FOLD {tag.upper()} LoRA SCORECARD ===", flush=True)
    print(f"  5-Fold OOF RMSE (n=8,446):      {oof_rmse:.4f}", flush=True)
    print(f"  5-Fold Averaged UNTOUCHED TEST: RMSE={te_rmse:.4f} | R2={te_r2:.4f} | Spearman={te_sp:.4f} | Pearson={te_pr:.4f}", flush=True)

    np.savez_compressed(out_dir / "all_5fold.npz", oof_preds=oof_preds, oof_embs=oof_embs, te_preds=te_avg, te_embs=te_embs_sum)
    rep = {
        "model": tag,
        "license": "Apache-2.0",
        "resolution": sz,
        "epochs": epochs,
        "oof_5fold_rmse": round(oof_rmse, 4),
        "test_metrics": {
            "rmse": round(te_rmse, 4),
            "mae": round(float(mean_absolute_error(y_te, te_avg)), 4),
            "r2": round(te_r2, 4),
            "spearman": round(te_sp, 4),
            "pearson": round(te_pr, 4),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2))
    print(f"SAVED {out_dir / 'report.json'} in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
