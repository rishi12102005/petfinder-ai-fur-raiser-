"""Step 3 & 4 (v2): Dual-Mode Specialist GPU Fine-Tuning of Apache-2.0 Vision Backbones
(PE-Core-B-16 and SigLIP2-base-patch16-224) on PetFinder Pawpularity + 12 Coaching Targets.

Fixes the task-conflict discovered in v1 (where Pawpularity peaked at Ep 2 while Coaching AP
rocketed through Ep 6: Blur Val AP 0.369 -> 0.517, Face 0.649 -> 0.705, Eyes 0.729 -> 0.788):
  - mode='paw':   Gentle top-layer fine-tuning (bb_lr=4e-6, head_lr=3e-4, head-only warmup 0.5 ep,
                  strong WD=0.05, Mixup=0.4, aux_w=0.08, select by best Val RMSE)
  - mode='coach': Full-backbone fine-tuning (bb_lr=2.2e-5, head_lr=5e-4, aux_w=1.0, paw_w=0.15,
                  class-balanced pos_weight for rare defects, select by mean 7-tip Val AP)
  - Saves BOTH val and untouched test predictions + fine-tuned 768d embeddings (2-view TTA).
  - Also extracts & caches frozen embeddings on the fly when needed.

Usage:
  python tools/unconstrained_finetune_multitask.py siglip paw 5 42
  python tools/unconstrained_finetune_multitask.py pe coach 6 42
  python tools/unconstrained_finetune_multitask.py pe paw 5 42
  python tools/unconstrained_finetune_multitask.py siglip coach 6 42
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
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import average_precision_score, roc_auc_score, root_mean_squared_error

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT / "tools"))
from screen_encoders import encoder as load_pinned_encoder

PAW_DIR = ROOT / "data/petfinder-pawpularity-score"
PAW_IMG = PAW_DIR / "train"
TIPS_V2 = ROOT / "data/review/verified_photo_tips_v2"
DEST = ROOT / "data/review/unconstrained_upgrade"
DEST.mkdir(parents=True, exist_ok=True)

META_COLS = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]
WARNING_MAP = [
    ("Blur", "Blur", 1),
    ("Occlusion", "Occlusion", 1),
    ("Info", "Info", 1),
    ("Collage", "Collage", 1),
    ("not_Near", "Near", 0),
    ("not_Face", "Face", 0),
    ("not_Eyes", "Eyes", 0),
]


def load_or_build_pixels(all_ids: list[str], sz=224) -> np.ndarray:
    cache = DEST / f"paw_pixels_{sz}_rgb_u8.npy"
    if cache.exists():
        arr = np.load(cache)
        if len(arr) == len(all_ids):
            print(f"[cached] {cache.name} {arr.shape}", flush=True)
            return arr
    t0 = time.time()
    paths = [PAW_IMG / f"{pid}.jpg" for pid in all_ids]
    def dec(p):
        with Image.open(p) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB").resize((sz, sz), Image.Resampling.BILINEAR)
            return np.asarray(rgb, dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=8) as pool:
        arr = np.stack(list(pool.map(dec, paths)), axis=0)
    np.save(cache, arr)
    print(f"Cached {cache.name} in {time.time()-t0:.1f}s", flush=True)
    return arr


class MultiTaskPetNet(nn.Module):
    def __init__(self, backbone: nn.Module, dim: int = 768, n_aux: int = 12):
        super().__init__()
        self.backbone = backbone
        self.norm = nn.LayerNorm(dim)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.head_paw = nn.Linear(dim, 1)
        self.head_aux = nn.Linear(dim, n_aux)

    def forward(self, x, return_emb: bool = False):
        feat = self.backbone(x)
        feat_n = self.norm(feat)
        paw_logit = sum(self.head_paw(d(feat_n)) for d in self.dropouts) / len(self.dropouts)
        aux_logit = sum(self.head_aux(d(feat_n)) for d in self.dropouts) / len(self.dropouts)
        if return_emb:
            return paw_logit.squeeze(-1), aux_logit, feat
        return paw_logit.squeeze(-1), aux_logit


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    B = x.shape[0]
    flip = torch.rand(B, device=x.device) < 0.5
    if flip.any():
        x[flip] = torch.flip(x[flip], dims=[3])
    b_jit = 1.0 + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.20
    c_jit = 1.0 + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.20
    mean_img = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean_img) * c_jit + mean_img * b_jit
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    s_jit = 1.0 + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.20
    x = gray + (x - gray) * s_jit
    return x.clamp_(0.0, 1.0)


@torch.no_grad()
def predict_tta(model, imgs_u8: np.ndarray, mean_t, std_t, batch_size=64, device="cuda"):
    model.eval()
    n = len(imgs_u8)
    paw_out = np.zeros(n, dtype=np.float32)
    aux_out = np.zeros((n, 12), dtype=np.float32)
    emb_out = np.zeros((n, 768), dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        x = torch.from_numpy(imgs_u8[s:e]).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        x_orig = (x - mean_t) / std_t
        x_flip = (torch.flip(x, dims=[3]) - mean_t) / std_t
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p1, a1, e1 = model(x_orig, return_emb=True)
            p2, a2, e2 = model(x_flip, return_emb=True)
        paw_out[s:e] = (0.5 * (torch.sigmoid(p1) + torch.sigmoid(p2)) * 100.0).float().cpu().numpy()
        aux_out[s:e] = (0.5 * (torch.sigmoid(a1) + torch.sigmoid(a2))).float().cpu().numpy()
        emb_out[s:e] = (0.5 * (F.normalize(e1.float(), dim=-1) + F.normalize(e2.float(), dim=-1))).cpu().numpy()
    return paw_out, aux_out, emb_out


def eval_split(y_paw, y_meta, p_paw, p_aux):
    rmse = float(root_mean_squared_error(y_paw, p_paw))
    sp = float(spearmanr(y_paw, p_paw).statistic)
    pr = float(pearsonr(y_paw, p_paw).statistic)
    tips = {}
    aps = []
    for wname, col, bad_val in WARNING_MAP:
        ci = META_COLS.index(col)
        yt = (y_meta[:, ci] == bad_val).astype(int)
        yp = p_aux[:, ci] if bad_val == 1 else (1.0 - p_aux[:, ci])
        ap = float(average_precision_score(yt, yp))
        aps.append(ap)
        tips[wname] = {"ap": round(ap, 4), "auc": round(float(roc_auc_score(yt, yp)), 4)}
    return {
        "rmse": round(rmse, 4),
        "spearman": round(sp, 4),
        "pearson": round(pr, 4),
        "mean_7tip_ap": round(float(np.mean(aps)), 4),
        "tips": tips,
    }


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "siglip"
    mode = sys.argv[2] if len(sys.argv) > 2 else "paw"
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else (5 if mode == "paw" else 6)
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 42
    assert name in ("pe", "siglip"), f"Only Apache-2.0 models allowed here, got {name}"
    assert mode in ("paw", "coach")

    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()

    out_dir = DEST / f"ft_{name}_{mode}_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    paw = pd.read_csv(PAW_DIR / "train.csv")
    val_npz = np.load(TIPS_V2 / "val_predictions.npz", allow_pickle=True)
    test_npz = np.load(TIPS_V2 / "test_predictions.npz", allow_pickle=True)
    val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    val_set, test_set = set(val_ids), set(test_ids)
    paw_idx = paw.set_index("Id")
    train_ids = [pid for pid in paw_idx.index if pid not in val_set and pid not in test_set]
    all_ids = train_ids + val_ids + test_ids
    n_tr, n_va = len(train_ids), len(val_ids)
    tr_sl = slice(0, n_tr)
    va_sl = slice(n_tr, n_tr + n_va)
    te_sl = slice(n_tr + n_va, len(all_ids))

    df = paw_idx.loc[all_ids]
    y_paw = df["Pawpularity"].to_numpy(dtype=np.float32)
    y_meta = df[META_COLS].to_numpy(dtype=np.float32)
    imgs = load_or_build_pixels(all_ids, sz=224)

    device = "cuda"
    backbone, mean_v, std_v = load_pinned_encoder(name)
    mean_t = torch.tensor(mean_v, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std_v, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    # Also cache frozen embeddings ONCE for ensemble/Ridge baselines (takes ~18s!)
    frozen_cache = DEST / f"frozen_{name}_paw_224.npz"
    if not frozen_cache.exists():
        print(f"Caching frozen {name} embeddings on all {len(all_ids):,} Pawpularity images...", flush=True)
        bb_tmp = backbone.to(device).eval()
        f_emb = np.zeros((len(all_ids), 768), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(all_ids), 64):
                e = min(s + 64, len(all_ids))
                x = torch.from_numpy(imgs[s:e]).to(device).permute(0, 3, 1, 2).float() / 255.0
                xo = (x - mean_t) / std_t
                xf = (torch.flip(x, dims=[3]) - mean_t) / std_t
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    e1 = bb_tmp(xo)
                    e2 = bb_tmp(xf)
                f_emb[s:e] = (0.5 * (F.normalize(e1.float(), dim=-1) + F.normalize(e2.float(), dim=-1))).cpu().numpy()
        np.savez_compressed(frozen_cache, emb=f_emb, n_train=n_tr, n_val=n_va, n_test=len(test_ids))
        print(f"Cached {frozen_cache.name}", flush=True)

    model = MultiTaskPetNet(backbone, dim=768, n_aux=12).to(device)
    # Warm-init Pawpularity bias to logit(mean(y)/100) so step 1 starts calibrated!
    p0 = float(np.clip(y_paw[tr_sl].mean() / 100.0, 0.05, 0.95))
    nn.init.constant_(model.head_paw.bias, math.log(p0 / (1.0 - p0)))
    m0 = np.clip(y_meta[tr_sl].mean(axis=0), 0.01, 0.99)
    with torch.no_grad():
        model.head_aux.bias.copy_(torch.tensor(np.log(m0 / (1.0 - m0)), dtype=torch.float32, device=device))

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    if mode == "paw":
        bb_lr, head_lr, wd, paw_w, aux_w, mix_p = 4.0e-6, 3.0e-4, 0.05, 1.0, 0.08, 0.40
    else:
        bb_lr, head_lr, wd, paw_w, aux_w, mix_p = 2.0e-5, 5.0e-4, 0.02, 0.15, 1.0, 0.25

    head_params = list(model.norm.parameters()) + list(model.head_paw.parameters()) + list(model.head_aux.parameters())
    bb_params = list(model.backbone.parameters())
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": bb_lr, "weight_decay": wd},
        {"params": head_params, "lr": head_lr, "weight_decay": 0.01},
    ])

    bs = 32
    steps_per_ep = math.ceil(n_tr / bs)
    total_steps = epochs * steps_per_ep
    warmup_steps = int(0.12 * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(seed)

    best_score = 999.0 if mode == "paw" else -1.0
    best_state = None
    best_ep = -1
    history = []

    print(f"\n=== FINE-TUNING APACHE-2.0 {name.upper()} [mode={mode}] (bb_lr={bb_lr}, epochs={epochs}, seed={seed}) ===", flush=True)

    step = 0
    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        # In paw mode, freeze backbone for first half of epoch 1 so head aligns cleanly before moving backbone!
        perm = rng.permutation(n_tr)
        loss_sum = 0.0
        for bi, b_start in enumerate(range(0, n_tr, bs)):
            if mode == "paw":
                freeze_now = (ep == 1 and bi < steps_per_ep // 2)
                for p in bb_params:
                    p.requires_grad_(not freeze_now)
            idx = perm[b_start:b_start + bs]
            x = torch.from_numpy(imgs[idx]).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            x = augment_batch(x)
            x = (x - mean_t) / std_t
            yp = torch.from_numpy(y_paw[idx] / 100.0).to(device, non_blocking=True)
            ym = torch.from_numpy(y_meta[idx]).to(device, non_blocking=True)

            if rng.random() < mix_p and len(idx) > 1:
                lam = float(rng.beta(0.4, 0.4))
                shuf = torch.randperm(len(idx), device=device)
                x = lam * x + (1.0 - lam) * x[shuf]
                yp = lam * yp + (1.0 - lam) * yp[shuf]
                ym = lam * ym + (1.0 - lam) * ym[shuf]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_log, a_log = model(x)
                loss_paw = F.binary_cross_entropy_with_logits(p_log, yp)
                loss_aux = F.binary_cross_entropy_with_logits(a_log, ym)
                loss = paw_w * loss_paw + aux_w * loss_aux

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            loss_sum += float(loss.item()) * len(idx)

            ema_decay = min(0.992, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe_p, m_p in zip(ema_model.parameters(), model.parameters()):
                    pe_p.data.mul_(ema_decay).add_(m_p.data, alpha=1.0 - ema_decay)

        p_va_live, a_va_live, _ = predict_tta(model, imgs[va_sl], mean_t, std_t, device=device)
        p_va_ema, a_va_ema, _ = predict_tta(ema_model, imgs[va_sl], mean_t, std_t, device=device)
        m_live = eval_split(y_paw[va_sl], y_meta[va_sl], p_va_live, a_va_live)
        m_ema = eval_split(y_paw[va_sl], y_meta[va_sl], p_va_ema, a_va_ema)

        if mode == "paw":
            use_ema = m_ema["rmse"] <= m_live["rmse"]
            m_val = m_ema if use_ema else m_live
            cur = m_val["rmse"]
            improved = cur < best_score
        else:
            use_ema = m_ema["mean_7tip_ap"] >= m_live["mean_7tip_ap"]
            m_val = m_ema if use_ema else m_live
            cur = m_val["mean_7tip_ap"]
            improved = cur > best_score

        ep_s = time.time() - ep_t0
        print(
            f"  Ep {ep}/{epochs} ({ep_s:.1f}s) | loss={loss_sum/n_tr:.4f} | val_RMSE={m_val['rmse']:.4f} (live={m_live['rmse']:.4f}) "
            f"| sp={m_val['spearman']:.4f} | mean7AP={m_val['mean_7tip_ap']:.4f} "
            f"| Blur={m_val['tips']['Blur']['ap']:.3f} Face={m_val['tips']['not_Face']['ap']:.3f} Eyes={m_val['tips']['not_Eyes']['ap']:.3f}",
            flush=True,
        )
        history.append({"epoch": ep, "use_ema": use_ema, "val": m_val})

        if improved:
            best_score = cur
            best_ep = ep
            src_m = ema_model if use_ema else model
            best_state = {k: v.detach().cpu().clone() for k, v in src_m.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    p_va, a_va, e_va = predict_tta(model, imgs[va_sl], mean_t, std_t, device=device)
    p_te, a_te, e_te = predict_tta(model, imgs[te_sl], mean_t, std_t, device=device)
    m_va = eval_split(y_paw[va_sl], y_meta[va_sl], p_va, a_va)
    m_te = eval_split(y_paw[te_sl], y_meta[te_sl], p_te, a_te)

    print(f"\n>>> BEST {name.upper()} [{mode}] (selected on VAL ep={best_ep}):", flush=True)
    print(f"    VAL:  RMSE={m_va['rmse']:.4f} | sp={m_va['spearman']:.4f} | mean7AP={m_va['mean_7tip_ap']:.4f}", flush=True)
    print(f"    TEST: RMSE={m_te['rmse']:.4f} | sp={m_te['spearman']:.4f} | mean7AP={m_te['mean_7tip_ap']:.4f}", flush=True)
    for k, v in m_te["tips"].items():
        print(f"      {k:12s}: AP={v['ap']:.4f} | AUC={v['auc']:.4f}", flush=True)

    torch.save(best_state, out_dir / "best_model.pt")
    np.savez_compressed(
        out_dir / "preds_and_embs.npz",
        val_paw=p_va, val_aux=a_va, val_emb=e_va,
        test_paw=p_te, test_aux=a_te, test_emb=e_te,
    )
    report = {
        "model": name,
        "mode": mode,
        "license": "Apache-2.0",
        "seed": seed,
        "epochs": epochs,
        "best_epoch_by_val": best_ep,
        "val_metrics": m_va,
        "test_metrics": m_te,
        "history": history,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"SAVED {out_dir / 'report.json'} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
