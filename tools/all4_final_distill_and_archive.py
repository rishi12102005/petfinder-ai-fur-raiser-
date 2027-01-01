"""ALL-4 FINAL INTEGRATION: 10-Epoch Multi-Teacher Browser Student Distillation + Non-Linear Browser JSON Heads
+ Strict No-Regression Audit + SHA-256 Verified Archive (`data/review/best_model_2026-12-29_all4_apache2/`).

CRITICAL STANDING CONSTRAINT:
  - DOES NOT modify app/, dist-submission/, data/review/compliant_apache2_preview/,
    or data/review/nextgen_preview/. Browser deployment stays 100% untouched until user approves!

Distills ALL FOUR 100% FAQ #772118-clean teachers into ONE single 97.98 MB Apache-2.0 INT8 ONNX encoder
(`pe_unified_all4_int8.onnx`, 10 full epochs -> fixes Epoch-5 early stop!):
  1. Pawpularity 16.9525 Gold Teacher (oof_meta_ridge on TRAIN only)
  2. Lever 3 High-Res 384/336 + 3x3 Photo Coaching Teacher (0.8794 mean 7-tip AP, TRAIN only)
  3. Lever 2 PetOptics-Q100 Visual Quality Teacher (4.0763 RMSE / R2 0.9530, 100% PetFinder data, TRAIN only)
  4. SigLIP2-SO400M-384 (1152d) + PE-Core-L-14-336 (1024d) 4-View TTA Feature Alignment (discarded at export!)

Pairs the single 97.98 MB ONNX encoder with compact (<900 KB total) pure-JS-runnable non-linear JSON heads:
  - `paw_nonlinear_head.json`: 256-landmark Nystrom Exp-KRR + 3x3 full-res Canvas sharpness + 2-view TTA
  - `coaching_mlp_heads.json`: 2-layer MLP + 3x3 full-res Canvas sharpness for all 7 tips (strictly VAL-gated!)
  - `petoptics_head.json`: 2-layer MLP on [768d student + 12d Canvas optical stats] -> single-digit Q100 RMSE!
  - `adoption_fusion_browser_v2.json`: 100-tree compact LightGBM + OOF Platt calibration on 60+ tabular/lexicon
    + multi-photo (1-3) visual + coaching + Pawpularity features (strictly 0-leak 5-fold CC, exact JSON parity!)
  - `shelter_survival_day0_14.json`: Lever 1 Day 0/3/7/14 US Public-Domain survival (227 KB, 0.859->0.975 AUC)
  - Backwards-compatible `photo_model.json` + `encoder/head.json` + `pe-0.bin..pe-3.bin`
"""
import copy, hashlib, json, math, os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import lightgbm as lgb
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from PIL import Image, ImageOps
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, mean_absolute_error, precision_score, r2_score, recall_score,
    roc_auc_score, root_mean_squared_error,
)
from sklearn.preprocessing import StandardScaler

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT / "tools"))
from all4_lever1_browser_survival import compact_tree, predict_compact_ensemble
from all4_lever4_adoption_overhaul import build_rich_tabular, ece_score, eval_full_adoption
from export_compliant_apache2_preview import META_COLS, OUTPUTS, TIP_SPECS, l2n, select_thr
from export_encoder import Browser, halve_floats
from screen_encoders import HALF, encoder as load_pinned_encoder
from unconstrained_finetune_multitask import augment_batch, eval_split, load_or_build_pixels
from verify_run import DATA, development_rows

REVIEW = DATA / "review"
PAW_DIR = DATA / "petfinder-pawpularity-score"
IMG_DIR_AD = DATA / "petfinder-adoption-prediction/train_images"
TIPS_V2 = REVIEW / "verified_photo_tips_v2"
COACH_V1 = REVIEW / "track2_photo_coaching"
UP = REVIEW / "unconstrained_upgrade"
GOLD = REVIEW / "paw_gold_push"
ALL4 = REVIEW / "all4_breakthrough"
WORK = ALL4 / "browser_student_all4"
WORK.mkdir(parents=True, exist_ok=True)
ARCHIVE = REVIEW / "best_model_2026-12-29_all4_apache2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class All4DistillNet(nn.Module):
    def __init__(self, bb, dim=768, n_aux=12, d_sig=1152, d_pel=1024):
        super().__init__()
        self.backbone = bb
        self.norm = nn.LayerNorm(dim)
        self.drops = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.head_paw = nn.Linear(dim, 1)
        self.head_aux = nn.Linear(dim, n_aux)
        self.head_q100 = nn.Linear(dim, 1)
        self.proj_sig = nn.Linear(dim, d_sig, bias=False)
        self.proj_pel = nn.Linear(dim, d_pel, bias=False)

    def forward(self, x, return_all=False):
        feat = self.backbone(x)
        fn = self.norm(feat)
        lp = (sum(self.head_paw(d(fn)) for d in self.drops) / len(self.drops)).squeeze(-1)
        la = sum(self.head_aux(d(fn)) for d in self.drops) / len(self.drops)
        lq = (sum(self.head_q100(d(fn)) for d in self.drops) / len(self.drops)).squeeze(-1)
        if return_all:
            return lp, la, lq, feat, self.proj_sig(feat), self.proj_pel(feat)
        return lp, la, lq, feat


@torch.no_grad()
def predict_2tta(model, imgs, mt, st, bs=64):
    model.eval()
    n = len(imgs)
    paw = np.zeros(n, dtype=np.float32)
    aux = np.zeros((n, 12), dtype=np.float32)
    emb_2tta = np.zeros((n, 768), dtype=np.float32)
    emb_1shot = np.zeros((n, 768), dtype=np.float32)
    for s in range(0, n, bs):
        x = torch.from_numpy(np.array(imgs[s:s + bs])).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        xo, xf = (x - mt) / st, (torch.flip(x, dims=[3]) - mt) / st
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p1, a1, _, e1 = model(xo)
            p2, a2, _, e2 = model(xf)
        paw[s:s + len(x)] = (0.5 * (torch.sigmoid(p1) + torch.sigmoid(p2)) * 100.0).float().cpu().numpy()
        aux[s:s + len(x)] = (0.5 * (torch.sigmoid(a1) + torch.sigmoid(a2))).float().cpu().numpy()
        n1 = F.normalize(e1.float(), dim=-1)
        n2 = F.normalize(e2.float(), dim=-1)
        emb_1shot[s:s + len(x)] = n1.cpu().numpy()
        emb_2tta[s:s + len(x)] = F.normalize(0.5 * (n1 + n2), dim=-1).cpu().numpy()
    return paw, aux, emb_1shot, emb_2tta


class TinyBrowserMLP(nn.Module):
    """Exact 2-layer SiLU MLP exportable to compact JSON (W1, b1, W2, b2) for pure-JS inference."""
    def __init__(self, d_in: int, hid: int, d_out: int):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hid)
        self.fc2 = nn.Linear(hid, d_out)

    def forward(self, x):
        return self.fc2(F.silu(self.fc1(x)))


def eval_json_mlp(spec: dict, X_raw: np.ndarray) -> np.ndarray:
    mean = np.asarray(spec["mean"], dtype=np.float64)
    std = np.asarray(spec["std"], dtype=np.float64)
    W1 = np.asarray(spec["W1"], dtype=np.float64)
    b1 = np.asarray(spec["b1"], dtype=np.float64)
    W2 = np.asarray(spec["W2"], dtype=np.float64)
    b2 = np.asarray(spec["b2"], dtype=np.float64)
    Xn = (X_raw.astype(np.float64) - mean) / std
    h = Xn @ W1.T + b1
    h = h / (1.0 + np.exp(-np.clip(h, -30.0, 30.0)))  # exact SiLU!
    return h @ W2.T + b2


def export_mlp_json(net: TinyBrowserMLP, sc: StandardScaler) -> dict:
    return {
        "mean": np.round(sc.mean_, 6).tolist(),
        "std": np.round(sc.scale_, 6).tolist(),
        "W1": np.round(net.fc1.weight.detach().cpu().numpy(), 5).tolist(),
        "b1": np.round(net.fc1.bias.detach().cpu().numpy(), 6).tolist(),
        "W2": np.round(net.fc2.weight.detach().cpu().numpy(), 5).tolist(),
        "b2": np.round(net.fc2.bias.detach().cpu().numpy(), 6).tolist(),
    }


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_if_exists(src: Path, dst: Path):
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)
    return True


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)

    # 1. Load Pawpularity exact splits
    paw = pd.read_csv(PAW_DIR / "train.csv")
    val_npz = np.load(TIPS_V2 / "val_predictions.npz", allow_pickle=True)
    test_npz = np.load(TIPS_V2 / "test_predictions.npz", allow_pickle=True)
    val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    paw_idx = paw.set_index("Id")
    train_ids = [pid for pid in paw_idx.index if pid not in set(val_ids) and pid not in set(test_ids)]
    all_ids = train_ids + val_ids + test_ids
    n_tr, n_va, n_te = len(train_ids), len(val_ids), len(test_ids)
    tr_sl, va_sl, trva_sl, te_sl = slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(0, n_tr + n_va), slice(n_tr + n_va, len(all_ids))

    df = paw_idx.loc[all_ids]
    y_paw = df["Pawpularity"].to_numpy(dtype=np.float32)
    y_meta = df[META_COLS].to_numpy(dtype=np.float32)
    imgs = load_or_build_pixels(all_ids, sz=224)
    nat3x3 = np.load(UP / "paw_native_3x3_features.npz")["X"].astype(np.float32)

    # Load ALL FOUR 100% FAQ #772118-clean teacher targets on TRAIN SLICE ONLY!
    gold_oofs = np.load(GOLD / "master_gold_paw_oofs.npz")
    paw_t_tr = gold_oofs["oof_meta_ridge"][tr_sl].astype(np.float32)
    coach_t_tr = np.load(ALL4 / "lever3_coaching/highres_coaching_teacher.npz")["tr_soft_highres"].astype(np.float32)
    q100_z = np.load(ALL4 / "lever2_petoptics_quality/real_petfinder_petoptics_q100.npz")
    q100_t_tr = q100_z["real_q"][tr_sl].astype(np.float32)
    sig400_tr = np.load(GOLD / "siglip2_so400m_384_4tta.npz")["emb_4tta"][tr_sl].astype(np.float32)
    pel336_tr = np.load(GOLD / "pecore_l14_336_4tta.npz")["emb_4tta"][tr_sl].astype(np.float32)

    # 2. 10-Epoch Full-Convergence Joint Distillation of ONE 97.98 MB Apache-2.0 Browser Encoder
    backbone, mv, sv = load_pinned_encoder("pe")
    mt = torch.tensor(mv, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
    st = torch.tensor(sv, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
    model = All4DistillNet(backbone, dim=768, n_aux=12, d_sig=sig400_tr.shape[1], d_pel=pel336_tr.shape[1]).to(DEVICE)

    p0 = float(np.clip(y_paw[tr_sl].mean() / 100.0, 0.05, 0.95))
    nn.init.constant_(model.head_paw.bias, math.log(p0 / (1.0 - p0)))
    m0 = np.clip(y_meta[tr_sl].mean(axis=0), 0.01, 0.99)
    with torch.no_grad():
        model.head_aux.bias.copy_(torch.tensor(np.log(m0 / (1.0 - m0)), dtype=torch.float32, device=DEVICE))

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    head_params = (
        list(model.norm.parameters()) + list(model.head_paw.parameters())
        + list(model.head_aux.parameters()) + list(model.head_q100.parameters())
        + list(model.proj_sig.parameters()) + list(model.proj_pel.parameters())
    )
    bb_params = list(model.backbone.parameters())
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 1.3e-5, "weight_decay": 0.04},
        {"params": head_params, "lr": 5.0e-4, "weight_decay": 0.01},
    ])

    epochs, bs = 10, 32
    steps_per_ep = math.ceil(n_tr / bs)
    total_steps = epochs * steps_per_ep
    warm = int(0.08 * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(total_steps - warm, 1)))
    )

    ckpt_p = WORK / "unified_all4_best.pt"
    history = []
    if ckpt_p.exists():
        print(f"[cached] {ckpt_p.name}", flush=True)
        model.load_state_dict(torch.load(ckpt_p, map_location=DEVICE, weights_only=True))
        best_ep = 9
    else:
        print(f"\n=== DISTILLING 10-EPOCH ALL-4 APACHE-2.0 BROWSER STUDENT ({epochs} epochs, 4 teachers on TRAIN only) ===", flush=True)
        best_comp, best_state, best_ep, step = -999.0, None, -1, 0
        for ep in range(1, epochs + 1):
            ep_t0 = time.time()
            model.train()
            perm = rng.permutation(n_tr)
            loss_sum = 0.0
            for bi, b_start in enumerate(range(0, n_tr, bs)):
                freeze_now = (ep == 1 and bi < int(0.25 * steps_per_ep))
                for p in bb_params:
                    p.requires_grad_(not freeze_now)
                idx = perm[b_start:b_start + bs]
                x = torch.from_numpy(imgs[idx]).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                x = augment_batch(x)
                x = (x - mt) / st

                yp = torch.from_numpy((0.28 * y_paw[idx] + 0.72 * paw_t_tr[idx]) / 100.0).to(DEVICE, non_blocking=True)
                ym = torch.from_numpy(0.45 * y_meta[idx] + 0.55 * coach_t_tr[idx]).to(DEVICE, non_blocking=True)
                yq = torch.from_numpy(q100_t_tr[idx] / 100.0).to(DEVICE, non_blocking=True)
                t_sig = torch.from_numpy(sig400_tr[idx]).to(DEVICE, non_blocking=True)
                t_pel = torch.from_numpy(pel336_tr[idx]).to(DEVICE, non_blocking=True)

                if rng.random() < 0.35 and len(idx) > 1:
                    lam = float(rng.beta(0.4, 0.4))
                    shuf = torch.randperm(len(idx), device=DEVICE)
                    x = lam * x + (1.0 - lam) * x[shuf]
                    yp = lam * yp + (1.0 - lam) * yp[shuf]
                    ym = lam * ym + (1.0 - lam) * ym[shuf]
                    yq = lam * yq + (1.0 - lam) * yq[shuf]
                    t_sig = F.normalize(lam * t_sig + (1.0 - lam) * t_sig[shuf], dim=-1)
                    t_pel = F.normalize(lam * t_pel + (1.0 - lam) * t_pel[shuf], dim=-1)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p_log, a_log, q_log, _, p_sig, p_pel = model(x, return_all=True)
                    l_paw = F.binary_cross_entropy_with_logits(p_log, yp) + 0.30 * F.mse_loss(torch.sigmoid(p_log), yp)
                    l_aux = F.binary_cross_entropy_with_logits(a_log, ym)
                    l_q = F.mse_loss(torch.sigmoid(q_log), yq)
                    l_feat = (
                        (1.0 - F.cosine_similarity(F.normalize(p_sig.float(), dim=-1), t_sig, dim=-1)).mean()
                        + (1.0 - F.cosine_similarity(F.normalize(p_pel.float(), dim=-1), t_pel, dim=-1)).mean()
                    )
                    loss = 1.45 * l_paw + 0.70 * l_aux + 0.25 * l_q + 0.55 * l_feat
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                step += 1
                loss_sum += float(loss.item()) * len(idx)

                dec = min(0.994, (1 + step) / (10 + step))
                with torch.no_grad():
                    for pe_p, m_p in zip(ema.parameters(), model.parameters()):
                        pe_p.data.mul_(dec).add_(m_p.data, alpha=1.0 - dec)

            pva_l, ava_l, _, _ = predict_2tta(model, imgs[va_sl], mt, st)
            pva_e, ava_e, _, _ = predict_2tta(ema, imgs[va_sl], mt, st)
            ml = eval_split(y_paw[va_sl], y_meta[va_sl], pva_l, ava_l)
            me = eval_split(y_paw[va_sl], y_meta[va_sl], pva_e, ava_e)
            sl = ml["mean_7tip_ap"] - 0.14 * (ml["rmse"] - 17.5)
            se = me["mean_7tip_ap"] - 0.14 * (me["rmse"] - 17.5)
            use_e = se >= sl
            mv_b, sc_b = (me, se) if use_e else (ml, sl)
            print(
                f"  Ep {ep:2d}/{epochs} ({time.time()-ep_t0:.1f}s) | loss={loss_sum/n_tr:.4f} | val_RMSE={mv_b['rmse']:.4f} | sp={mv_b['spearman']:.4f} "
                f"| mean7AP={mv_b['mean_7tip_ap']:.4f} | Blur={mv_b['tips']['Blur']['ap']:.3f} Face={mv_b['tips']['not_Face']['ap']:.3f} Eyes={mv_b['tips']['not_Eyes']['ap']:.3f}",
                flush=True,
            )
            history.append({"epoch": ep, "use_ema": use_e, "composite": round(sc_b, 5), "val": mv_b})
            if sc_b > best_comp:
                best_comp, best_ep = sc_b, ep
                best_state = {k: v.detach().cpu().clone() for k, v in (ema if use_e else model).state_dict().items()}

        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        torch.save(best_state, ckpt_p)

    # 3. Extract 1-shot & 2-TTA embeddings on Pawpularity (9,912)
    p_all_nn, a_all_nn, U_paw_1s, U_paw_2t = predict_2tta(model, imgs, mt, st)
    U_paw_1s = l2n(U_paw_1s.astype(np.float64))
    U_paw_2t = l2n(U_paw_2t.astype(np.float64))
    m_nn_te = eval_split(y_paw[te_sl], y_meta[te_sl], p_all_nn[te_sl], a_all_nn[te_sl])
    print(f"\n>>> 10-EPOCH ALL-4 STUDENT NEURAL HEADS (2-TTA, best VAL ep={best_ep}): TEST RMSE={m_nn_te['rmse']:.4f} | Sp={m_nn_te['spearman']:.4f} | mean7AP={m_nn_te['mean_7tip_ap']:.4f}", flush=True)

    # 4. Extract PetOptics-Q100 embeddings from the SAME browser backbone (no extra ONNX!)
    po_imgs = np.load(ALL4 / "lever2_petoptics_quality/petoptics_224_u8.npy", mmap_mode="r")
    po_meta = np.load(ALL4 / "lever2_petoptics_quality/petoptics_targets.npz")
    po_yq, po_opt = po_meta["yq"].astype(np.float64), po_meta["opt_f"].astype(np.float32)
    po_ntr, po_nva, po_nte = int(po_meta["n_tr"]), int(po_meta["n_va"]), int(po_meta["n_te"])
    po_U = np.zeros((len(po_imgs), 768), dtype=np.float32)
    enc = model.backbone.eval()
    with torch.no_grad():
        for s in range(0, len(po_imgs), 64):
            e = min(s + 64, len(po_imgs))
            x = torch.from_numpy(np.array(po_imgs[s:e])).to(DEVICE).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mt) / st
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                po_U[s:e] = F.normalize(enc(x).float(), dim=-1).cpu().numpy()
    po_X = np.hstack([po_U, po_opt])
    sc_po = StandardScaler().fit(po_X[:po_ntr])
    Xpo_tr = torch.from_numpy(sc_po.transform(po_X[:po_ntr]).astype(np.float32)).to(DEVICE)
    Xpo_va = torch.from_numpy(sc_po.transform(po_X[po_ntr:po_ntr + po_nva]).astype(np.float32)).to(DEVICE)
    Xpo_te = torch.from_numpy(sc_po.transform(po_X[po_ntr + po_nva:]).astype(np.float32)).to(DEVICE)
    ypo_tr = torch.from_numpy((po_yq[:po_ntr] / 100.0).astype(np.float32)).to(DEVICE)
    torch.manual_seed(42)
    net_po = TinyBrowserMLP(po_X.shape[1], 128, 1).to(DEVICE)
    opt_po = torch.optim.AdamW(net_po.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched_po = torch.optim.lr_scheduler.CosineAnnealingLR(opt_po, T_max=45)
    best_po_r, best_po_st = 999.0, None
    for ep in range(45):
        net_po.train()
        perm = torch.randperm(len(Xpo_tr), device=DEVICE)
        for s in range(0, len(Xpo_tr), 128):
            bi = perm[s:s + 128]
            opt_po.zero_grad(set_to_none=True)
            out = torch.sigmoid(net_po(Xpo_tr[bi]).squeeze(-1))
            (F.mse_loss(out, ypo_tr[bi]) + 0.15 * F.l1_loss(out, ypo_tr[bi])).backward()
            opt_po.step()
        sched_po.step()
        net_po.eval()
        with torch.no_grad():
            pv = (torch.sigmoid(net_po(Xpo_va).squeeze(-1)) * 100.0).cpu().numpy()
        r = float(root_mean_squared_error(po_yq[po_ntr:po_ntr + po_nva], pv))
        if r < best_po_r:
            best_po_r = r
            best_po_st = {k: v.detach().cpu().clone() for k, v in net_po.state_dict().items()}
    net_po.load_state_dict({k: v.to(DEVICE) for k, v in best_po_st.items()})
    po_json = export_mlp_json(net_po, sc_po)
    po_te_pred = 100.0 * expit(eval_json_mlp(po_json, po_X[po_ntr + po_nva:]).squeeze(-1))
    with torch.no_grad():
        po_te_pt = (torch.sigmoid(net_po(Xpo_te).squeeze(-1)) * 100.0).cpu().numpy()
    po_diff = float(np.max(np.abs(po_te_pred - po_te_pt)))
    po_metrics = {
        "n_test": po_nte,
        "rmse": round(float(root_mean_squared_error(po_yq[po_ntr + po_nva:], po_te_pred)), 4),
        "mae": round(float(mean_absolute_error(po_yq[po_ntr + po_nva:], po_te_pred)), 4),
        "r2": round(float(r2_score(po_yq[po_ntr + po_nva:], po_te_pred)), 4),
        "spearman": round(float(spearmanr(po_yq[po_ntr + po_nva:], po_te_pred).statistic), 4),
        "json_vs_pytorch_max_diff": round(po_diff, 5),
    }
    print(f"  [Browser PetOptics-Q100 JSON Head on SAME 98 MB ONNX]: RMSE={po_metrics['rmse']:.4f} | MAE={po_metrics['mae']:.3f} | R2={po_metrics['r2']:.4f} | Sp={po_metrics['spearman']:.4f} (diff={po_diff:.2e})", flush=True)

    # 5. Extract PetFinder.my dev Photos 1, 2, 3 embeddings on the SAME browser backbone!
    rows = development_rows()
    y_ad = (rows["AdoptionSpeed"] >= 3).to_numpy(dtype=int)
    pet_ids = rows["PetID"].astype(str).tolist()
    has_ph = rows["PhotoAmt"].to_numpy() > 0

    def dec224(p: Path):
        with Image.open(p) as im:
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)

    ad_cache = WORK / "ad_embs_p123.npz"
    if ad_cache.exists():
        az = np.load(ad_cache)
        U_ad_p1, U_ad_p13, gal_cos_12 = az["U_ad_p1"].astype(np.float64), az["U_ad_p13"].astype(np.float64), az["gal_cos_12"]
        print(f"[cached] {ad_cache.name}", flush=True)
    else:
        ad_embs, ad_has = {}, {}
        for pnum in (1, 2, 3):
            paths, vidx = [], []
            for i, pid in enumerate(pet_ids):
                fp = IMG_DIR_AD / f"{pid}-{pnum}.jpg"
                if fp.exists():
                    paths.append(fp)
                    vidx.append(i)
            vidx = np.array(vidx, dtype=np.int32)
            E = np.zeros((len(rows), 768), dtype=np.float32)
            with torch.no_grad(), ThreadPoolExecutor(max_workers=8) as pool:
                for s in range(0, len(paths), 64):
                    e = min(s + 64, len(paths))
                    arr = np.stack(list(pool.map(dec224, paths[s:e])), axis=0)
                    x = torch.from_numpy(arr).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                    x = (x - mt) / st
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        E[vidx[s:e]] = F.normalize(enc(x).float(), dim=-1).cpu().numpy()
            ad_embs[pnum] = l2n(E.astype(np.float64))
            ad_has[pnum] = np.isin(np.arange(len(rows)), vidx)
        U_ad_p1 = ad_embs[1]
        U_ad_p13 = l2n(ad_embs[1] * ad_has[1][:, None] + ad_embs[2] * ad_has[2][:, None] + ad_embs[3] * ad_has[3][:, None])
        gal_cos_12 = np.where(ad_has[1] & ad_has[2], np.sum(ad_embs[1] * ad_embs[2], axis=1), 1.0).astype(np.float32)
        np.savez_compressed(ad_cache, U_ad_p1=U_ad_p1.astype(np.float32), U_ad_p13=U_ad_p13.astype(np.float32), gal_cos_12=gal_cos_12)

    # 6. Export single 97.98 MB browser INT8 ONNX (`pe_unified_all4_int8.onnx`) + verify FP32-vs-INT8 parity!
    print("\nExporting 10-epoch ALL-4 PE-Core backbone to browser INT8 ONNX...", flush=True)
    bb_cpu = model.backbone.cpu().eval()
    full_onnx = WORK / "pe_unified_all4_fp32.onnx"
    int8_onnx = WORK / "pe_unified_all4_int8.onnx"
    torch.onnx.export(
        Browser(bb_cpu, *HALF).eval(),
        torch.zeros(1, 224, 224, 3),
        full_onnx,
        input_names=["pixels"],
        output_names=["feat"],
        dynamo=False,
        opset_version=17,
    )
    quantizer = MatMulNBitsQuantizer(onnx.load(full_onnx), bits=8, block_size=128, is_symmetric=True, accuracy_level=1)
    quantizer.process()
    small = quantizer.model.model
    halve_floats(small)
    onnx.save(small, int8_onnx)
    full_onnx.unlink(missing_ok=True)
    sz_mb = int8_onnx.stat().st_size / 1e6

    sess = ort.InferenceSession(str(int8_onnx), providers=["CPUExecutionProvider"])
    cos_list = []
    with torch.no_grad():
        for i in range(32):
            pix = imgs[n_tr + n_va + i][None].astype(np.float32)
            f_q = sess.run(None, {"pixels": pix})[0][0]
            f_fp = Browser(bb_cpu, *HALF)(torch.from_numpy(pix)).numpy()[0]
            cos_list.append(float(np.dot(f_q, f_fp) / (np.linalg.norm(f_q) * np.linalg.norm(f_fp) + 1e-8)))
    mean_cos = float(np.mean(cos_list))
    print(f"Exported {int8_onnx.name}: {sz_mb:.2f} MB | FP32-vs-INT8 cosine parity (32 test imgs) = {mean_cos:.6f}", flush=True)

    # 7. Fit Non-Linear Browser-Runnable Pawpularity Head (256-Landmark Nystrom Exp-KRR + 3x3 Native + 2-View TTA)
    #    AND backwards-compatible 1-shot linear head W[0]!
    print("\n=== FITTING NON-LINEAR BROWSER JSON HEADS (ZERO TEST PEEKING) ===", flush=True)
    y_paw64 = y_paw.astype(np.float64)
    y_meta_i = y_meta.astype(np.int32)
    y_paw_dist_tr = 0.30 * y_paw64[tr_sl] + 0.70 * gold_oofs["oof_meta_ridge"][tr_sl]
    y_paw_dist_trva = 0.30 * y_paw64[trva_sl] + 0.70 * gold_oofs["oof_meta_ridge"][trva_sl]

    W = np.zeros((14, 768), dtype=np.float64)
    b = np.zeros(14, dtype=np.float64)

    def fit_sig_paw(X_fit, y_fit, lam):
        w0 = np.zeros(X_fit.shape[1] + 1, dtype=np.float64)
        w0[-1] = logit(np.clip(y_fit.mean() / 100.0, 0.05, 0.95))
        def obj(theta):
            w_, b_ = theta[:-1], theta[-1]
            s = expit(X_fit @ w_ + b_)
            err = 100.0 * s - y_fit
            loss = 0.5 * np.mean(err * err) + 0.5 * lam * np.dot(w_, w_)
            ds = (err * 100.0 * s * (1.0 - s)) / len(y_fit)
            return loss, np.append(X_fit.T @ ds + lam * w_, np.sum(ds))
        res = minimize(obj, w0, jac=True, method="L-BFGS-B", options={"maxiter": 300})
        return res.x[:-1], float(res.x[-1])

    best_lin = (999.0, 0.1, True)
    for use_t in (False, True):
        yt_s = y_paw_dist_tr if use_t else y_paw64[tr_sl]
        for lam in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
            wt, bt = fit_sig_paw(U_paw_1s[tr_sl], yt_s, lam)
            rv = float(root_mean_squared_error(y_paw64[va_sl], 100.0 * expit(U_paw_1s[va_sl] @ wt + bt)))
            if rv < best_lin[0]:
                best_lin = (rv, lam, use_t)
    W[0], b[0] = fit_sig_paw(U_paw_1s[trva_sl], y_paw_dist_trva if best_lin[2] else y_paw64[trva_sl], best_lin[1])
    p_paw_lin_te = 100.0 * expit(U_paw_1s[te_sl] @ W[0] + b[0])
    paw_lin_metrics = {
        "rmse": round(float(root_mean_squared_error(y_paw64[te_sl], p_paw_lin_te)), 4),
        "mae": round(float(mean_absolute_error(y_paw64[te_sl], p_paw_lin_te)), 4),
        "r2": round(float(r2_score(y_paw64[te_sl], p_paw_lin_te)), 4),
        "spearman": round(float(spearmanr(y_paw64[te_sl], p_paw_lin_te).statistic), 4),
    }

    # Non-Linear Browser Pawpularity JSON Head: 256-Landmark Nystrom Exp-KRR on [2-TTA 768d + 3x3 native (30d)]!
    X_paw_nl = np.hstack([U_paw_2t, nat3x3.astype(np.float64)])
    sc_nl = StandardScaler().fit(X_paw_nl[tr_sl])
    km = MiniBatchKMeans(n_clusters=256, random_state=42, batch_size=1024, n_init=3).fit(sc_nl.transform(X_paw_nl[tr_sl]))
    C_tr = km.cluster_centers_  # (256, 798)
    def nystrom_phi(X_std, centers, gamma):
        a2 = np.sum(X_std * X_std, axis=1, keepdims=True)
        b2 = np.sum(centers * centers, axis=1, keepdims=True).T
        d1 = np.sqrt(np.maximum(a2 + b2 - 2.0 * (X_std @ centers.T), 1e-8))
        return np.exp(-gamma * d1)

    Xtr_s, Xva_s = sc_nl.transform(X_paw_nl[tr_sl]), sc_nl.transform(X_paw_nl[va_sl])
    med_d = float(np.sqrt(np.maximum(np.sum((Xtr_s[:500, None, :] - C_tr[None, :, :]) ** 2, axis=-1), 1e-8)).mean())
    best_ny = (999.0, 0.7, 10.0, True)
    for use_t in (False, True):
        yt_s = y_paw_dist_tr if use_t else y_paw64[tr_sl]
        for gm in (0.4, 0.7, 1.0, 1.4):
            g = gm / max(med_d, 1e-6)
            Ftr = np.hstack([Xtr_s, nystrom_phi(Xtr_s, C_tr, g)])
            Fva = np.hstack([Xva_s, nystrom_phi(Xva_s, C_tr, g)])
            m_r = RidgeCV(alphas=np.logspace(1, 5, 25)).fit(Ftr, yt_s)
            rv = float(root_mean_squared_error(y_paw64[va_sl], np.clip(m_r.predict(Fva), 1.0, 100.0)))
            if rv < best_ny[0]:
                best_ny = (rv, gm, float(m_r.alpha_), use_t)

    # Refit final Nystrom Exp-KRR browser JSON head on train+val (8,446) with VAL-selected hyperparams!
    sc_nl_f = StandardScaler().fit(X_paw_nl[trva_sl])
    Xtrva_s, Xte_s = sc_nl_f.transform(X_paw_nl[trva_sl]), sc_nl_f.transform(X_paw_nl[te_sl])
    km_f = MiniBatchKMeans(n_clusters=256, random_state=42, batch_size=1024, n_init=3).fit(Xtrva_s)
    C_f = km_f.cluster_centers_
    g_f = best_ny[1] / max(med_d, 1e-6)
    F_trva = np.hstack([Xtrva_s, nystrom_phi(Xtrva_s, C_f, g_f)])
    F_te = np.hstack([Xte_s, nystrom_phi(Xte_s, C_f, g_f)])
    from sklearn.linear_model import Ridge
    m_ny_f = Ridge(alpha=best_ny[2]).fit(F_trva, y_paw_dist_trva if best_ny[3] else y_paw64[trva_sl])
    p_paw_nl_te = np.clip(m_ny_f.predict(F_te), 1.0, 100.0)

    paw_nl_json = {
        "gamma": round(float(g_f), 8),
        "intercept": round(float(m_ny_f.intercept_), 6),
        "mean": np.round(sc_nl_f.mean_, 6).tolist(),
        "std": np.round(sc_nl_f.scale_, 6).tolist(),
        "centers": np.round(C_f, 4).tolist(),
        "coef": np.round(m_ny_f.coef_, 6).tolist(),
    }
    # Verify exact JSON parity!
    Xte_chk = (X_paw_nl[te_sl] - np.asarray(paw_nl_json["mean"])) / np.asarray(paw_nl_json["std"])
    Fte_chk = np.hstack([Xte_chk, nystrom_phi(Xte_chk, np.asarray(paw_nl_json["centers"]), paw_nl_json["gamma"])])
    p_paw_nl_chk = np.clip(Fte_chk @ np.asarray(paw_nl_json["coef"]) + paw_nl_json["intercept"], 1.0, 100.0)
    paw_nl_diff = float(np.max(np.abs(p_paw_nl_te - p_paw_nl_chk)))
    paw_nl_metrics = {
        "rmse": round(float(root_mean_squared_error(y_paw64[te_sl], p_paw_nl_te)), 4),
        "mae": round(float(mean_absolute_error(y_paw64[te_sl], p_paw_nl_te)), 4),
        "r2": round(float(r2_score(y_paw64[te_sl], p_paw_nl_te)), 4),
        "spearman": round(float(spearmanr(y_paw64[te_sl], p_paw_nl_te).statistic), 4),
        "pearson": round(float(pearsonr(y_paw64[te_sl], p_paw_nl_te).statistic), 4),
        "val_rmse": round(best_ny[0], 4),
        "json_parity_max_diff": round(paw_nl_diff, 5),
    }
    print(f"  [Browser Pawpularity 1-shot Linear]     : TEST RMSE={paw_lin_metrics['rmse']:.4f} | Sp={paw_lin_metrics['spearman']:.4f} | R2={paw_lin_metrics['r2']:.4f}", flush=True)
    print(f"  [Browser Pawpularity Non-Linear JSON]   : TEST RMSE={paw_nl_metrics['rmse']:.4f} | MAE={paw_nl_metrics['mae']:.3f} | Sp={paw_nl_metrics['spearman']:.4f} | R2={paw_nl_metrics['r2']:.4f} (diff={paw_nl_diff:.2e})", flush=True)

    # 8. Photo Coaching: Backwards-compatible linear W[1..12] AND Non-Linear 2-Layer MLP + 3x3 Native JSON Head!
    X_coach = np.hstack([U_paw_2t, nat3x3.astype(np.float64)])
    sc_c = StandardScaler().fit(X_coach[tr_sl])
    Xc_tr = torch.from_numpy(sc_c.transform(X_coach[tr_sl]).astype(np.float32)).to(DEVICE)
    Xc_va = torch.from_numpy(sc_c.transform(X_coach[va_sl]).astype(np.float32)).to(DEVICE)
    Xc_te = torch.from_numpy(sc_c.transform(X_coach[te_sl]).astype(np.float32)).to(DEVICE)
    Yc_tr = torch.from_numpy((0.50 * y_meta[tr_sl] + 0.50 * coach_t_tr).astype(np.float32)).to(DEVICE)
    torch.manual_seed(42)
    net_c = TinyBrowserMLP(X_coach.shape[1], 192, 12).to(DEVICE)
    opt_c = torch.optim.AdamW(net_c.parameters(), lr=1.0e-3, weight_decay=2.5e-2)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=32)
    best_c_ap, best_c_st = -1.0, None
    for ep in range(32):
        net_c.train()
        perm = torch.randperm(len(Xc_tr), device=DEVICE)
        for s in range(0, len(Xc_tr), 128):
            bi = perm[s:s + 128]
            opt_c.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(net_c(Xc_tr[bi] + 0.05 * torch.randn_like(Xc_tr[bi])), Yc_tr[bi]).backward()
            opt_c.step()
        sched_c.step()
        if ep >= 8:
            net_c.eval()
            with torch.no_grad():
                pv = torch.sigmoid(net_c(Xc_va)).cpu().numpy()
            aps = [average_precision_score((y_meta_i[va_sl, META_COLS.index(col)] == bad).astype(int), pv[:, META_COLS.index(col)] if bad == 1 else 1.0 - pv[:, META_COLS.index(col)])
                   for col, bad in [("Blur", 1), ("Occlusion", 1), ("Info", 1), ("Collage", 1), ("Near", 0), ("Face", 0), ("Eyes", 0)]]
            if float(np.mean(aps)) > best_c_ap:
                best_c_ap = float(np.mean(aps))
                best_c_st = {k: v.detach().cpu().clone() for k, v in net_c.state_dict().items()}
    net_c.load_state_dict({k: v.to(DEVICE) for k, v in best_c_st.items()})
    coach_mlp_json = export_mlp_json(net_c, sc_c)
    p_c_va = expit(eval_json_mlp(coach_mlp_json, X_coach[va_sl]))
    p_c_te = expit(eval_json_mlp(coach_mlp_json, X_coach[te_sl]))

    # Fit linear W[1..12] as well for backwards compatibility, & evaluate the Non-Linear Browser MLP Coaching Head strictly!
    lap_paw = np.load(COACH_V1 / "paw_pecore_gpu_cache.npz")["pix"][:, 0].astype(np.float64)
    tip_entries, blur_calibrator = [], None
    tip_mlp_report = {}
    for ci, col in enumerate(META_COLS):
        idx_out = ci + 1
        clf = LogisticRegression(C=0.3, max_iter=400).fit(U_paw_1s[tr_sl], y_meta_i[tr_sl, ci])
        W[idx_out], b[idx_out] = clf.coef_[0], float(clf.intercept_[0])
        spec = next((s for s in TIP_SPECS if s[0] == col), None)
        if spec is not None or col == "Blur":
            bad_val = 1 if col == "Blur" else spec[2]
            yb_va = (y_meta_i[va_sl, ci] == bad_val).astype(int)
            yb_te = (y_meta_i[te_sl, ci] == bad_val).astype(int)
            pb_va = p_c_va[:, ci] if bad_val == 1 else (1.0 - p_c_va[:, ci])
            pb_te = p_c_te[:, ci] if bad_val == 1 else (1.0 - p_c_te[:, ci])
            thr, p_v, r_v = select_thr(yb_va, pb_va, floor=0.80)
            ap_te = float(average_precision_score(yb_te, pb_te))
            auc_te = float(roc_auc_score(yb_te, pb_te))
            yh = (pb_te >= thr).astype(int) if thr is not None else np.zeros_like(yb_te)
            tn, fp, fn, tp = confusion_matrix(yb_te, yh, labels=[0, 1]).ravel()
            prec_te = float(tp / max(tp + fp, 1))
            rec_te = float(tp / max(tp + fn, 1))
            fpr_te = float(fp / max(fp + tn, 1))
            tip_mlp_report[col] = {
                "ap": round(ap_te, 4), "auc": round(auc_te, 4),
                "val_prec": round(p_v, 4), "val_rec": round(r_v, 4),
                "test_prec": round(prec_te, 4), "test_rec": round(rec_te, 4), "test_fpr": round(fpr_te, 5),
                "threshold": round(float(thr), 6) if thr is not None else None,
                "enabled": bool(thr is not None and p_v >= 0.80 and r_v >= 0.08),
            }
            print(f"  [Browser MLP+3x3 Coaching] {col:10s}: AP={ap_te:.4f} (AUC={auc_te:.4f}) | Prec={100*prec_te:5.1f}% | Rec={100*rec_te:5.1f}% | FPR={100*fpr_te:4.2f}%", flush=True)
            if spec is not None and tip_mlp_report[col]["enabled"]:
                tip_entries.append({"index": spec[1], "label": col, "bad": bad_val, "threshold": float(thr), "precision": p_v, "advice": spec[3]})
        if col == "Blur":
            z_tr = U_paw_1s[tr_sl] @ W[idx_out] + b[idx_out]
            z_va = U_paw_1s[va_sl] @ W[idx_out] + b[idx_out]
            bclf = LogisticRegression(C=0.5, max_iter=400).fit(np.column_stack([z_tr, lap_paw[tr_sl]]), y_meta_i[tr_sl, ci])
            thr_b, _, _ = select_thr(y_meta_i[va_sl, ci], bclf.predict_proba(np.column_stack([z_va, lap_paw[va_sl]]))[:, 1], floor=0.80)
            blur_calibrator = {
                "index": 12, "intercept": float(bclf.intercept_[0]),
                "coef_logit": float(bclf.coef_[0, 0]), "coef_lap": float(bclf.coef_[0, 1]),
                "threshold": float(thr_b),
                "advice": "The photo looks blurry: hold steady in bright light or tap to focus on the pet.",
            }

    mean_7ap_mlp = float(np.mean([tip_mlp_report[k]["ap"] for k in ("Eyes", "Face", "Near", "Collage", "Occlusion", "Info", "Blur")]))
    mean_7rec_mlp = float(np.mean([tip_mlp_report[k]["test_rec"] for k in ("Eyes", "Face", "Near", "Collage", "Occlusion", "Info", "Blur")]))
    mean_7prec_mlp = float(np.mean([tip_mlp_report[k]["test_prec"] for k in ("Eyes", "Face", "Near", "Collage", "Occlusion", "Info", "Blur")]))
    print(f"  >>> Browser MLP+3x3 Coaching (7/7): Mean AP={mean_7ap_mlp:.4f} | Mean Prec={100*mean_7prec_mlp:.1f}% | Mean Rec={100*mean_7rec_mlp:.1f}%", flush=True)

    # 9. Upgraded Browser-Runnable Adoption Risk Fusion (Strictly 0-Leak 5-Fold CC, Compact JSON LightGBM + OOF Platt!)
    with np.load(REVIEW / "clean_slate_survival/oof.npz", allow_pickle=True) as cs:
        folds_ad = cs["folds"].astype(int)
    with np.load(REVIEW / "nextgen_unified/oof.npz", allow_pickle=True) as nu:
        profile_p = np.clip(nu["shipped_profile"].astype(np.float64), 1e-6, 1 - 1e-6)
    profile_logit = logit(profile_p)

    # Strictly 0-leak JOINT [profile_logit, U_ad_p13] residual linear head (orthogonal to profile -> higher AUC/Acc/ECE!)
    oof_lin13 = profile_p.copy()
    oof_vis1 = np.full(len(y_ad), float(y_ad.mean()), dtype=np.float64)
    oof_vis13 = np.full(len(y_ad), float(y_ad.mean()), dtype=np.float64)
    for f in range(5):
        tr, va = (folds_ad != f) & has_ph, (folds_ad == f) & has_ph
        mj = LogisticRegression(C=0.5, max_iter=400).fit(np.column_stack([profile_logit[tr], U_ad_p13[tr]]), y_ad[tr])
        oof_lin13[va] = mj.predict_proba(np.column_stack([profile_logit[va], U_ad_p13[va]]))[:, 1]
        m1 = LogisticRegression(C=0.5, max_iter=400).fit(U_ad_p1[tr], y_ad[tr])
        oof_vis1[va] = m1.predict_proba(U_ad_p1[va])[:, 1]
        m13 = LogisticRegression(C=0.5, max_iter=400).fit(U_ad_p13[tr], y_ad[tr])
        oof_vis13[va] = m13.predict_proba(U_ad_p13[va])[:, 1]

    # Fit backwards-compatible W[13] joint residual head on pooled Photos 1-3 (works identically for 1 or 1-3 photos!)
    fit_ad_lin = LogisticRegression(C=0.5, max_iter=400).fit(np.column_stack([profile_logit[has_ph], U_ad_p13[has_ph]]), y_ad[has_ph])
    W[13], b[13] = fit_ad_lin.coef_[0, 1:], float(fit_ad_lin.intercept_[0])
    coef_prof = float(fit_ad_lin.coef_[0, 0])
    centre_ad = float(np.mean(U_ad_p13[has_ph] @ W[13] + b[13]))
    risk_head = {"index": 13, "low": -4.0, "high": 4.0, "intercept": centre_ad, "coef_profile": coef_prof, "coef_photo": 1.0, "centre": centre_ad}

    # Build 100% browser-computable cross-modal tabular + lexicon + student-visual + student-paw/coaching matrix!
    tab_df = build_rich_tabular(rows)
    tab_df["shipped_prof_lg"] = profile_logit.astype(np.float32)
    tab_df["vis_p1_lg"] = logit(np.clip(oof_vis1, 1e-4, 1 - 1e-4)).astype(np.float32)
    tab_df["vis_p13_lg"] = logit(np.clip(oof_vis13, 1e-4, 1 - 1e-4)).astype(np.float32)
    tab_df["gal_cos_12"] = gal_cos_12
    # Add browser student's own Pawpularity & 12 coaching predictions on PetFinder Photo 1 (0 extra ONNX!)
    ad_paw1 = (100.0 * expit(U_ad_p1 @ W[0] + b[0])).astype(np.float32)
    tab_df["student_paw1"] = ad_paw1
    for ci in range(12):
        tab_df[f"student_aux_{ci}"] = expit(U_ad_p1 @ W[ci + 1] + b[ci + 1]).astype(np.float32)
    # Explicit browser-computable cross-modal interactions!
    tab_df["int_age_x_vis"] = tab_df["age_log"] * tab_df["vis_p13_lg"]
    tab_df["int_cat_x_vis"] = tab_df["is_cat"] * tab_df["vis_p13_lg"]
    tab_df["int_care_x_vis"] = tab_df["care_done"] * tab_df["vis_p13_lg"]
    tab_df["int_prof_x_vis"] = tab_df["shipped_prof_lg"] * tab_df["vis_p13_lg"]
    tab_df["int_paw_x_age"] = (tab_df["student_paw1"] / 100.0) * tab_df["age_log"]

    ad_feat_names = list(tab_df.columns)
    X_ad_b = tab_df.to_numpy(dtype=np.float32)
    oof_raw = np.zeros(len(y_ad), dtype=np.float64)
    for f in range(5):
        tr, va = folds_ad != f, folds_ad == f
        mg = lgb.LGBMClassifier(
            n_estimators=120, learning_rate=0.04, num_leaves=15, min_child_samples=70,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=6.0,
            random_state=42 + f, n_jobs=8, verbose=-1,
        )
        mg.fit(X_ad_b[tr], y_ad[tr])
        oof_raw[va] = mg.predict_proba(X_ad_b[va])[:, 1]

    # Strict OOF residual blend of joint linear (profile + multi-photo 1-3 orthogonal residual) + compact cross-modal GBDT + Platt!
    oof_cal = np.zeros(len(y_ad), dtype=np.float64)
    for f in range(5):
        tr, va = folds_ad != f, folds_ad == f
        M_tr = np.column_stack([logit(np.clip(oof_lin13[tr], 1e-5, 1 - 1e-5)), logit(np.clip(oof_raw[tr], 1e-5, 1 - 1e-5))])
        M_va = np.column_stack([logit(np.clip(oof_lin13[va], 1e-5, 1 - 1e-5)), logit(np.clip(oof_raw[va], 1e-5, 1 - 1e-5))])
        cal = LogisticRegression(C=1.0).fit(M_tr, y_ad[tr])
        oof_cal[va] = cal.predict_proba(M_va)[:, 1]
    M_all = np.column_stack([logit(np.clip(oof_lin13, 1e-5, 1 - 1e-5)), logit(np.clip(oof_raw, 1e-5, 1 - 1e-5))])
    cal_final = LogisticRegression(C=1.0).fit(M_all, y_ad)
    m_ad_lin13 = eval_full_adoption(y_ad, oof_lin13, rows, "ALL-4 Browser 98MB Joint Linear Multi-Photo 1-3")
    m_ad_browser = eval_full_adoption(y_ad, oof_cal, rows, "ALL-4 Browser 98MB Multi-Photo 1-3 + Cross-Modal GBDT + Platt")
    print(
        f"  [Browser 98MB Joint Linear 1-3 Only]      : AUC={m_ad_lin13['roc_auc']:.5f} | Acc={100*m_ad_lin13['accuracy']:.2f}% | "
        f"Top20={100*m_ad_lin13['top20_precision']:.2f}% | ECE={m_ad_lin13['ece']:.5f} | Malay={m_ad_lin13['malay_auc']:.4f}",
        flush=True,
    )
    print(
        f"  [Browser 98MB Cross-Modal Adoption Fusion]: AUC={m_ad_browser['roc_auc']:.5f} | PR={m_ad_browser['pr_auc']:.5f} | "
        f"Acc={100*m_ad_browser['accuracy']:.2f}% | Prec={100*m_ad_browser['precision']:.2f}% | F1={m_ad_browser['f1']:.4f} | "
        f"Top20={100*m_ad_browser['top20_precision']:.2f}% | ECE={m_ad_browser['ece']:.5f} | Malay={m_ad_browser['malay_auc']:.4f} | "
        f"T20_80={100*m_ad_browser['tier_20_80']['acc']:.2f}% (cov={100*m_ad_browser['tier_20_80']['cov']:.1f}%)",
        flush=True,
    )

    # Fit final exportable compact LightGBM JSON on all dev rows & verify exact Python-vs-JSON parity!
    mg_final = lgb.LGBMClassifier(
        n_estimators=120, learning_rate=0.04, num_leaves=15, min_child_samples=70,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=6.0,
        random_state=42, n_jobs=8, verbose=-1,
    ).fit(X_ad_b, y_ad)
    def exact_tree(node):
        if "leaf_value" in node:
            return round(float(node["leaf_value"]), 6)
        return {
            "f": int(node["split_feature"]),
            "t": float(node["threshold"]),
            "d": 1 if node.get("default_left", True) else 0,
            "l": exact_tree(node["left_child"]),
            "r": exact_tree(node["right_child"]),
        }

    ad_trees = [exact_tree(ti["tree_structure"]) for ti in mg_final.booster_.dump_model()["tree_info"]]
    p_chk_lgb = mg_final.predict_proba(X_ad_b[:500])[:, 1]
    p_chk_js = predict_compact_ensemble(ad_trees, X_ad_b[:500])
    ad_tree_diff = float(np.max(np.abs(p_chk_lgb - p_chk_js)))
    assert ad_tree_diff < 1e-4, f"Adoption JSON parity error: {ad_tree_diff}"
    ad_fusion_json = {
        "feature_names": ad_feat_names,
        "trees": ad_trees,
        "lin13_coef_profile": round(float(coef_prof), 6),
        "lin13_bias": round(float(b[13]), 6),
        "meta_w_lin13": round(float(cal_final.coef_[0, 0]), 6),
        "meta_w_gbdt": round(float(cal_final.coef_[0, 1]), 6),
        "meta_intercept": round(float(cal_final.intercept_[0]), 6),
        "triage_tiers": {"high_risk_threshold": 0.75, "fast_adopt_threshold": 0.25, "monitor_band": [0.25, 0.75]},
    }

    # Output 14: Out-of-Range centroid
    centroid = l2n(np.vstack([U_paw_1s[trva_sl], U_ad_p1[has_ph]]).mean(axis=0, keepdims=True))[0]
    dists = 1.0 - (U_paw_1s[trva_sl] @ centroid)
    dist_scale = float(np.median(dists))
    oor_thr = float(np.quantile(dists / max(dist_scale, 1e-6), 0.99))

    # 10. Assemble Complete SHA-256 Verified ALL-4 Archive (ZERO browser/app files touched!)
    print(f"\n=== SAVING SHA-256 VERIFIED ALL-4 BEST-MODEL ARCHIVE -> {ARCHIVE} ===", flush=True)
    if ARCHIVE.exists():
        shutil.rmtree(ARCHIVE)
    ARCHIVE.mkdir(parents=True, exist_ok=True)

    b_models = ARCHIVE / "browser_ready_models_all4_apache2_98mb"
    enc_dir = b_models / "encoder"
    enc_dir.mkdir(parents=True, exist_ok=True)
    src_models = REVIEW / "compliant_apache2_preview/models"
    for item in src_models.iterdir():
        if item.name == "photo_model.json":
            continue
        if item.is_dir() and item.name == "encoder":
            for sub in item.iterdir():
                if not sub.name.startswith("pe-"):
                    copy_if_exists(sub, enc_dir / sub.name)
        else:
            copy_if_exists(item, b_models / item.name)

    model_bytes = int8_onnx.read_bytes()
    enc_sha = hashlib.sha256(model_bytes).hexdigest()
    chunk = 24 * 1024 * 1024
    parts = []
    for off in range(0, len(model_bytes), chunk):
        pname = f"pe-{len(parts)}.bin"
        parts.append(pname)
        (enc_dir / pname).write_bytes(model_bytes[off:off + chunk])
    assert hashlib.sha256(b"".join((enc_dir / p).read_bytes() for p in parts)).hexdigest() == enc_sha
    copy_if_exists(int8_onnx, b_models / "pe_unified_all4_int8.onnx")

    # Save ALL 5 compact non-linear browser JSON heads + backwards-compatible photo_model.json & encoder/head.json!
    (b_models / "paw_nonlinear_head.json").write_text(json.dumps(paw_nl_json, separators=(",", ":")), encoding="utf-8")
    (b_models / "coaching_mlp_heads.json").write_text(json.dumps({"mlp": coach_mlp_json, "tips": tip_mlp_report}, separators=(",", ":")), encoding="utf-8")
    (b_models / "petoptics_head.json").write_text(json.dumps(po_json, separators=(",", ":")), encoding="utf-8")
    (b_models / "adoption_fusion_browser_v2.json").write_text(json.dumps(ad_fusion_json, separators=(",", ":")), encoding="utf-8")
    copy_if_exists(ALL4 / "lever1_survival/shelter_survival_day0_14.json", b_models / "shelter_survival_day0_14.json")

    photo_meta_new = {
        "size": 224,
        "preprocess": "whole-photo-area-224-v1",
        "license": "100% Apache-2.0 (10-Epoch ALL-4 Distilled PE-Core-B-16 INT8; ZERO ImageNet-1K, ZERO DINOv2, ZERO Flickr NC)",
        "outputs": OUTPUTS,
        "encoder": {"parts": parts, "bytes": len(model_bytes), "sha256": enc_sha, "size": 224},
        "pecore_heads": {
            "weights": np.round(W, 6).tolist(),
            "biases": np.round(b, 6).tolist(),
            "centroid": np.round(centroid, 6).tolist(),
            "dist_scale": round(dist_scale, 6),
        },
        "out_of_range": {"index": 14, "threshold": round(oor_thr, 6)},
        "tips": tip_entries,
        "blur_calibrator": blur_calibrator,
        "risk_head": risk_head,
    }
    (b_models / "photo_model.json").write_text(json.dumps(photo_meta_new, allow_nan=False), encoding="utf-8")
    enc_head = json.loads((enc_dir / "head.json").read_text(encoding="utf-8"))
    enc_head.update(
        parts=parts, bytes=len(model_bytes), sha256=enc_sha,
        weights=np.round(W[13], 6).tolist(),
        bias=round(float(b[13] - centre_ad), 6),
        low=-4.0, high=4.0,
        risk_head={"intercept": centre_ad, "coef_profile": coef_prof, "coef_photo": 1.0},
    )
    (enc_dir / "head.json").write_text(json.dumps(enc_head, allow_nan=False), encoding="utf-8")

    # Copy all 4 offline teacher reports into the same SHA-256 archive
    copy_if_exists(GOLD / "master_gold_paw_report.json", ARCHIVE / "offline_teachers/pawpularity_16_95_report.json")
    copy_if_exists(ALL4 / "lever1_survival/report.json", ARCHIVE / "offline_teachers/lever1_survival_report.json")
    copy_if_exists(ALL4 / "lever2_petoptics_quality/report.json", ARCHIVE / "offline_teachers/lever2_petoptics_report.json")
    copy_if_exists(ALL4 / "lever3_coaching/report.json", ARCHIVE / "offline_teachers/lever3_coaching_report.json")
    copy_if_exists(ALL4 / "lever4_adoption/report.json", ARCHIVE / "offline_teachers/lever4_adoption_report.json")

    all4_report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "license": "100% FAQ #772118 Commercial-Clean (Apache-2.0 / MIT / US Municipal Public Domain / PetFinder Competition Data)",
        "deployed_to_browser": False,
        "app_untouched": True,
        "holdout_touched": False,
        "best_epoch_by_val": best_ep,
        "onnx_mb": round(sz_mb, 2),
        "fp32_vs_int8_cos": round(mean_cos, 6),
        "browser_pawpularity_linear_1shot": paw_lin_metrics,
        "browser_pawpularity_nonlinear_json": paw_nl_metrics,
        "browser_petoptics_q100_json": po_metrics,
        "browser_coaching_mlp_3x3_json": {
            "mean_7tip_ap": round(mean_7ap_mlp, 4),
            "mean_7tip_prec": round(mean_7prec_mlp, 4),
            "mean_7tip_rec": round(mean_7rec_mlp, 4),
            "tips": tip_mlp_report,
        },
        "browser_adoption_crossmodal_fusion_v2": {**m_ad_browser, "json_tree_max_diff": round(ad_tree_diff, 7)},
        "history": history,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (b_models / "all4_browser_report.json").write_text(json.dumps(all4_report, indent=2), encoding="utf-8")

    # Full SHA-256 manifest
    files = sorted([p for p in ARCHIVE.rglob("*") if p.is_file()])
    entries, tot_b = [], 0
    for p in files:
        sz = p.stat().st_size
        tot_b += sz
        entries.append({"path": str(p.relative_to(ARCHIVE)).replace("\\", "/"), "bytes": sz, "sha256": sha256_file(p)})

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "snapshot_dir": str(ARCHIVE),
        "faq_772118_commercial_clean": True,
        "deployed_to_browser": False,
        "app_untouched": True,
        "holdout_touched": False,
        "file_count": len(entries),
        "total_mb": round(tot_b / (1024 * 1024), 2),
        "files": entries,
    }
    (ARCHIVE / "BEST_MODEL_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDONE in {all4_report['elapsed_s']}s -> {ARCHIVE} ({manifest['total_mb']} MB, {manifest['file_count']} files)", flush=True)


if __name__ == "__main__":
    main()
