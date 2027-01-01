"""5-Fold Full-Data (n=8,446) Stratified Pure-Pawpularity Fine-Tuning of Cached Apache-2.0 Base Backbones
(SigLIP2-base-patch16-224 and PE-Core-B-16) on RTX 5050 while Large-384/336 weights download.

Saves per-fold OOF & 2-view TTA untouched test predictions + fine-tuned 768d embeddings into
data/review/paw_gold_push/ft5f_<name>/ using the EXACT shared folds_5_8446.npy split!
"""
import copy, json, math, os, sys, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT / "tools"))
from screen_encoders import encoder as load_pinned_encoder
from unconstrained_finetune_multitask import augment_batch, load_or_build_pixels

PAW_DIR = ROOT / "data/petfinder-pawpularity-score"
TIPS_V2 = ROOT / "data/review/verified_photo_tips_v2"
DEST = ROOT / "data/review/paw_gold_push"
DEST.mkdir(parents=True, exist_ok=True)


class PurePawNet(nn.Module):
    def __init__(self, bb, dim=768):
        super().__init__()
        self.backbone = bb
        self.norm = nn.LayerNorm(dim)
        self.drops = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.head = nn.Linear(dim, 1)

    def forward(self, x, return_emb=False):
        feat = self.backbone(x)
        fn = self.norm(feat)
        lp = (sum(self.head(d(fn)) for d in self.drops) / len(self.drops)).squeeze(-1)
        return (lp, feat) if return_emb else lp


@torch.no_grad()
def pred_2tta(model, imgs, idxs, mt, st, bs=64, device="cuda"):
    model.eval()
    n = len(idxs)
    preds = np.zeros(n, dtype=np.float32)
    embs = np.zeros((n, 768), dtype=np.float32)
    for s in range(0, n, bs):
        sl = idxs[s:s + bs]
        x = torch.from_numpy(imgs[sl]).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        xo, xf = (x - mt) / st, (torch.flip(x, dims=[3]) - mt) / st
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p1, e1 = model(xo, return_emb=True)
            p2, e2 = model(xf, return_emb=True)
        preds[s:s + len(sl)] = (0.5 * (torch.sigmoid(p1) + torch.sigmoid(p2)) * 100.0).float().cpu().numpy()
        embs[s:s + len(sl)] = (0.5 * (F.normalize(e1.float(), dim=-1) + F.normalize(e2.float(), dim=-1))).cpu().numpy()
    return preds, embs


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "siglip"
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    assert name in ("siglip", "pe")

    t0 = time.time()
    out_dir = DEST / f"ft5f_{name}"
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

    fold_p = DEST / "folds_5_8446.npy"
    if fold_p.exists():
        folds = np.load(fold_p)
    else:
        bins = pd.qcut(y_cv, q=10, labels=False, duplicates="drop").astype(int)
        bins = np.where(y_cv == 100, 10, bins)
        folds = np.zeros(n_cv, dtype=np.int32)
        for fi, (_, va_i) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(n_cv), bins)):
            folds[va_i] = fi
        np.save(fold_p, folds)

    imgs = load_or_build_pixels(all_ids, sz=224)
    device = "cuda"

    oof_p = np.zeros(n_cv, dtype=np.float32)
    oof_e = np.zeros((n_cv, 768), dtype=np.float32)
    te_p_folds = np.zeros((5, len(te_idx)), dtype=np.float32)
    te_e_sum = np.zeros((len(te_idx), 768), dtype=np.float32)

    for f in range(5):
        f_ckpt = out_dir / f"fold_{f}.npz"
        va_idx = np.where(folds == f)[0]
        tr_idx = np.where(folds != f)[0]
        if f_ckpt.exists():
            fz = np.load(f_ckpt)
            oof_p[va_idx], oof_e[va_idx] = fz["va_pred"], fz["va_emb"]
            te_p_folds[f] = fz["te_pred"]
            te_e_sum += fz["te_emb"] / 5.0
            print(f"[cached] {name} fold {f}: val_RMSE={root_mean_squared_error(y[va_idx], fz['va_pred']):.4f}", flush=True)
            continue

        ft0 = time.time()
        torch.manual_seed(100 + f)
        rng = np.random.default_rng(100 + f)
        bb, mv, sv = load_pinned_encoder(name)
        mt = torch.tensor(mv, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        st = torch.tensor(sv, dtype=torch.float32, device=device).view(1, 3, 1, 1)

        net = PurePawNet(bb, 768).to(device)
        p0 = float(np.clip(y[tr_idx].mean() / 100.0, 0.05, 0.95))
        nn.init.constant_(net.head.bias, math.log(p0 / (1.0 - p0)))
        ema = copy.deepcopy(net).eval()
        for p in ema.parameters():
            p.requires_grad_(False)

        head_p = list(net.norm.parameters()) + list(net.head.parameters())
        bb_p = list(net.backbone.parameters())
        opt = torch.optim.AdamW([
            {"params": bb_p, "lr": 4.5e-6, "weight_decay": 0.05},
            {"params": head_p, "lr": 3.5e-4, "weight_decay": 0.01},
        ])
        bs = 32
        steps_ep = math.ceil(len(tr_idx) / bs)
        tot_steps = epochs * steps_ep
        warm = max(1, int(0.12 * tot_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(tot_steps - warm, 1)))
        )

        best_r, best_vp, best_ve, best_sd = 999.0, None, None, None
        step = 0
        for ep in range(1, epochs + 1):
            et0 = time.time()
            net.train()
            perm = rng.permutation(tr_idx)
            for bi, b0 in enumerate(range(0, len(perm), bs)):
                frz = (ep == 1 and bi < steps_ep // 3)
                for p in bb_p:
                    p.requires_grad_(not frz)
                sl = perm[b0:b0 + bs]
                x = torch.from_numpy(imgs[sl]).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                x = (augment_batch(x) - mt) / st
                yt = torch.from_numpy(y[sl] / 100.0).to(device, non_blocking=True)
                if rng.random() < 0.40 and len(sl) > 1:
                    lam = float(rng.beta(0.4, 0.4))
                    sh = torch.randperm(len(sl), device=device)
                    x = lam * x + (1.0 - lam) * x[sh]
                    yt = lam * yt + (1.0 - lam) * yt[sh]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lp = net(x)
                    loss = F.binary_cross_entropy_with_logits(lp, yt) + 0.15 * F.mse_loss(torch.sigmoid(lp), yt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                step += 1
                dec = min(0.992, (1 + step) / (10 + step))
                with torch.no_grad():
                    for pe_p, m_p in zip(ema.parameters(), net.parameters()):
                        pe_p.data.mul_(dec).add_(m_p.data, alpha=1.0 - dec)

            vpl, vel = pred_2tta(net, imgs, va_idx, mt, st, device=device)
            vpe, vee = pred_2tta(ema, imgs, va_idx, mt, st, device=device)
            rl, re = float(root_mean_squared_error(y[va_idx], vpl)), float(root_mean_squared_error(y[va_idx], vpe))
            use_e = re <= rl
            rb = re if use_e else rl
            print(f"  [{name}] Fold {f} Ep {ep}/{epochs} ({time.time()-et0:.1f}s) | val_RMSE live={rl:.4f} ema={re:.4f}", flush=True)
            if rb < best_r:
                best_r = rb
                best_vp, best_ve = (vpe, vee) if use_e else (vpl, vel)
                best_sd = {k: v.detach().cpu().clone() for k, v in (ema if use_e else net).state_dict().items()}

        net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        tp, te = pred_2tta(net, imgs, te_idx, mt, st, device=device)
        print(f"  >>> [{name}] Fold {f} DONE ({time.time()-ft0:.0f}s): best_val={best_r:.4f} | fold_test={root_mean_squared_error(y_te, tp):.4f}", flush=True)
        np.savez_compressed(f_ckpt, va_pred=best_vp, va_emb=best_ve, te_pred=tp, te_emb=te)
        oof_p[va_idx], oof_e[va_idx] = best_vp, best_ve
        te_p_folds[f] = tp
        te_e_sum += te / 5.0
        del net, ema, bb
        torch.cuda.empty_cache()

    te_avg = te_p_folds.mean(axis=0)
    oof_rmse = float(root_mean_squared_error(y_cv, oof_p))
    te_rmse = float(root_mean_squared_error(y_te, te_avg))
    te_sp = float(spearmanr(y_te, te_avg).statistic)
    print(f"\n=== FINAL 5-FOLD {name.upper()} PURE-PAW SCORECARD ===", flush=True)
    print(f"  5-Fold OOF RMSE (8,446): {oof_rmse:.4f} | UNTOUCHED TEST RMSE={te_rmse:.4f} | Spearman={te_sp:.4f}", flush=True)
    np.savez_compressed(out_dir / "all_5fold.npz", oof_preds=oof_p, oof_embs=oof_e, te_preds=te_avg, te_embs=te_e_sum)
    (out_dir / "report.json").write_text(json.dumps({
        "model": name, "license": "Apache-2.0", "epochs": epochs,
        "oof_5fold_rmse": round(oof_rmse, 4),
        "test_rmse": round(te_rmse, 4),
        "test_spearman": round(te_sp, 4),
        "test_r2": round(float(r2_score(y_te, te_avg)), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }, indent=2))


if __name__ == "__main__":
    main()
