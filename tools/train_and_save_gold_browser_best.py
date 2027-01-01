"""Train, Verify, and Archive the Best Browser-Deployable 100% Apache-2.0 Unified Model
(`pe_unified_gold_int8.onnx`, ~98 MB) + Full Gold Teacher Archive under:
  data/review/best_model_2026-12-29_gold_apache2/

CRITICAL CONSTRAINT:
  - DOES NOT modify app/, dist-submission/, data/review/compliant_apache2_preview/,
    or data/review/nextgen_preview/. Browser deployment stays 100% untouched until user approves!

Upgrades over earlier pe_unified_int8.onnx (17.71 RMSE / 0.851 AP / 0.7149 AUC):
  1. Gold 16.9525 Teacher Pawpularity Distillation (master_gold_paw_oofs.npz oof_meta_ridge on TRAIN only)
  2. High-Res 4-View TTA Feature-Space Distillation from BOTH Apache-2.0 Large teachers:
       - google/siglip2-so400m-patch14-384 (1152d, 384px)
       - timm/PE-Core-L-14-336 (1024d, 336px)
     via training-only linear projectors discarded before ONNX export (0 extra browser bytes!).
  3. Cross-Architecture Coaching Distillation from Apache-2.0 SigLIP2 [coach] (TRAIN only).
  4. Strictly zero-leak protocol:
       - All training/distillation strictly on Pawpularity train (n=6,941)
       - Checkpoint selection, tip thresholds (>=80% prec & >=8% recall), and Pawpularity L2 lambda
         picked STRICTLY on val (n=1,505) — ZERO test peeking!
       - Evaluated ONCE on untouched test (n=1,466)
       - Adoption head fitted with strictly 0-leak 5-fold connected-component CV (n=12,760)
  5. Exports drop-in browser INT8 ONNX (`pe_unified_gold_int8.onnx` + <=24 MiB `pe-*.bin` parts +
     `photo_model.json` + `encoder/head.json`) and saves full SHA-256 verified archive + MODEL_CARD.md.
"""
import copy, hashlib, json, math, os, shutil, sys, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, mean_absolute_error,
    r2_score, roc_auc_score, root_mean_squared_error,
)

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT / "tools"))
from export_compliant_apache2_preview import META_COLS, OUTPUTS, TIP_SPECS, l2n, select_thr
from export_encoder import Browser, halve_floats
from export_nextgen_preview import evaluate_slice
from screen_encoders import HALF, encoder as load_pinned_encoder
from unconstrained_finetune_multitask import augment_batch, eval_split, load_or_build_pixels
from verify_run import APP, DATA, development_rows

REVIEW = DATA / "review"
PAW_DIR = DATA / "petfinder-pawpularity-score"
TIPS_V2 = REVIEW / "verified_photo_tips_v2"
COACH_V1 = REVIEW / "track2_photo_coaching"
UP = REVIEW / "unconstrained_upgrade"
UNI_PREV = UP / "unified_browser_pecore"
GOLD = REVIEW / "paw_gold_push"
WORK = GOLD / "unified_browser_gold_student"
WORK.mkdir(parents=True, exist_ok=True)
ARCHIVE = REVIEW / "best_model_2026-12-29_gold_apache2"


class GoldDistillPetNet(nn.Module):
    """PE-Core-B-16 backbone + multi-sample dropout Pawpularity & Coaching heads +
    training-only linear feature projectors to SigLIP2-SO400M-384 (1152d) & PE-Core-L-14-336 (1024d)."""
    def __init__(self, bb, dim=768, n_aux=12, d_sig=1152, d_pel=1024):
        super().__init__()
        self.backbone = bb
        self.norm = nn.LayerNorm(dim)
        self.drops = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.head_paw = nn.Linear(dim, 1)
        self.head_aux = nn.Linear(dim, n_aux)
        # Training-only feature-distillation projectors (discarded on ONNX export!)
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


@torch.no_grad()
def predict_tta(model, imgs, mt, st, bs=64, device="cuda"):
    model.eval()
    n = len(imgs)
    paw = np.zeros(n, dtype=np.float32)
    aux = np.zeros((n, 12), dtype=np.float32)
    emb = np.zeros((n, 768), dtype=np.float32)
    for s in range(0, n, bs):
        x = torch.from_numpy(imgs[s:s + bs]).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        xo, xf = (x - mt) / st, (torch.flip(x, dims=[3]) - mt) / st
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p1, a1, e1 = model(xo)
            p2, a2, e2 = model(xf)
        paw[s:s + len(x)] = (0.5 * (torch.sigmoid(p1) + torch.sigmoid(p2)) * 100.0).float().cpu().numpy()
        aux[s:s + len(x)] = (0.5 * (torch.sigmoid(a1) + torch.sigmoid(a2))).float().cpu().numpy()
        emb[s:s + len(x)] = (0.5 * (F.normalize(e1.float(), dim=-1) + F.normalize(e2.float(), dim=-1))).cpu().numpy()
    return paw, aux, emb


@torch.no_grad()
def predict_single_view(model, imgs, mt, st, bs=64, device="cuda"):
    """Exact single-pass embedding matching single-shot browser ONNX inference!"""
    model.eval()
    n = len(imgs)
    emb = np.zeros((n, 768), dtype=np.float32)
    for s in range(0, n, bs):
        x = torch.from_numpy(imgs[s:s + bs]).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        xo = (x - mt) / st
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, e1 = model(xo)
        emb[s:s + len(x)] = F.normalize(e1.float(), dim=-1).cpu().numpy()
    return emb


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
    device = "cuda"

    # 1. Load exact Pawpularity splits (train=6,941, val=1,505, untouched test=1,466)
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

    # 2. Load 100% Apache-2.0 Gold Teacher soft targets (STRICTLY TRAIN SLICE tr_sl!)
    gold_oofs = np.load(GOLD / "master_gold_paw_oofs.npz")
    paw_teacher_tr = gold_oofs["oof_meta_ridge"][tr_sl].astype(np.float32)
    # Also load 100% Apache-2.0 High-Res Large teacher embeddings (TRAIN SLICE ONLY!)
    sig400_tr = np.load(GOLD / "siglip2_so400m_384_4tta.npz")["emb_4tta"][tr_sl].astype(np.float32)
    pel336_tr = np.load(GOLD / "pecore_l14_336_4tta.npz")["emb_4tta"][tr_sl].astype(np.float32)
    # Coaching soft targets (already strictly computed on TRAIN ONLY)
    aux_soft_tr = np.load(UNI_PREV / "siglip_train_soft_targets.npz")["aux_soft"].astype(np.float32)
    assert len(paw_teacher_tr) == n_tr and len(aux_soft_tr) == n_tr

    print(
        f"Loaded Gold Teachers on TRAIN ({n_tr:,}): Paw teacher RMSE on train={root_mean_squared_error(y_paw[tr_sl], paw_teacher_tr):.4f}, "
        f"SigLIP2-384 {sig400_tr.shape}, PE-Core-L-336 {pel336_tr.shape}",
        flush=True,
    )

    # 3. Distill into ONE Apache-2.0 PE-Core-B-16 browser student
    backbone, mv, sv = load_pinned_encoder("pe")
    mt = torch.tensor(mv, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    st = torch.tensor(sv, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    model = GoldDistillPetNet(backbone, dim=768, n_aux=12, d_sig=sig400_tr.shape[1], d_pel=pel336_tr.shape[1]).to(device)

    p0 = float(np.clip(y_paw[tr_sl].mean() / 100.0, 0.05, 0.95))
    nn.init.constant_(model.head_paw.bias, math.log(p0 / (1.0 - p0)))
    m0 = np.clip(y_meta[tr_sl].mean(axis=0), 0.01, 0.99)
    with torch.no_grad():
        model.head_aux.bias.copy_(torch.tensor(np.log(m0 / (1.0 - m0)), dtype=torch.float32, device=device))

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    head_params = (
        list(model.norm.parameters())
        + list(model.head_paw.parameters())
        + list(model.head_aux.parameters())
        + list(model.proj_sig.parameters())
        + list(model.proj_pel.parameters())
    )
    bb_params = list(model.backbone.parameters())
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 1.3e-5, "weight_decay": 0.04},
        {"params": head_params, "lr": 5.0e-4, "weight_decay": 0.01},
    ])

    epochs, bs = 5, 32
    steps_per_ep = math.ceil(n_tr / bs)
    total_steps = epochs * steps_per_ep
    warm = int(0.10 * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(total_steps - warm, 1)))
    )

    print(f"\n=== DISTILLING GOLD 16.95 + 384/336 FEATURE-ALIGNED APACHE-2.0 BROWSER STUDENT ({epochs} epochs) ===", flush=True)
    best_comp = -999.0
    best_state = None
    best_ep = -1
    history = []
    step = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        perm = rng.permutation(n_tr)
        loss_sum = 0.0
        for bi, b_start in enumerate(range(0, n_tr, bs)):
            freeze_now = (ep == 1 and bi < int(0.30 * steps_per_ep))
            for p in bb_params:
                p.requires_grad_(not freeze_now)
            idx = perm[b_start:b_start + bs]
            x = torch.from_numpy(imgs[idx]).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            x = augment_batch(x)
            x = (x - mt) / st

            # 70% Gold 16.95 teacher + 30% hard ground truth!
            yp = torch.from_numpy((0.30 * y_paw[idx] + 0.70 * paw_teacher_tr[idx]) / 100.0).to(device, non_blocking=True)
            ym = torch.from_numpy(0.55 * y_meta[idx] + 0.45 * aux_soft_tr[idx]).to(device, non_blocking=True)
            t_sig = torch.from_numpy(sig400_tr[idx]).to(device, non_blocking=True)
            t_pel = torch.from_numpy(pel336_tr[idx]).to(device, non_blocking=True)

            if rng.random() < 0.35 and len(idx) > 1:
                lam = float(rng.beta(0.4, 0.4))
                shuf = torch.randperm(len(idx), device=device)
                x = lam * x + (1.0 - lam) * x[shuf]
                yp = lam * yp + (1.0 - lam) * yp[shuf]
                ym = lam * ym + (1.0 - lam) * ym[shuf]
                t_sig = F.normalize(lam * t_sig + (1.0 - lam) * t_sig[shuf], dim=-1)
                t_pel = F.normalize(lam * t_pel + (1.0 - lam) * t_pel[shuf], dim=-1)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_log, a_log, _, p_sig, p_pel = model(x, return_all=True)
                loss_paw = F.binary_cross_entropy_with_logits(p_log, yp) + 0.30 * F.mse_loss(torch.sigmoid(p_log), yp)
                loss_aux = F.binary_cross_entropy_with_logits(a_log, ym)
                loss_feat = (
                    (1.0 - F.cosine_similarity(F.normalize(p_sig.float(), dim=-1), t_sig, dim=-1)).mean()
                    + (1.0 - F.cosine_similarity(F.normalize(p_pel.float(), dim=-1), t_pel, dim=-1)).mean()
                )
                loss = 1.40 * loss_paw + 0.60 * loss_aux + 0.50 * loss_feat
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            loss_sum += float(loss.item()) * len(idx)

            dec = min(0.992, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe_p, m_p in zip(ema.parameters(), model.parameters()):
                    pe_p.data.mul_(dec).add_(m_p.data, alpha=1.0 - dec)

        pva_l, ava_l, _ = predict_tta(model, imgs[va_sl], mt, st, device=device)
        pva_e, ava_e, _ = predict_tta(ema, imgs[va_sl], mt, st, device=device)
        ml = eval_split(y_paw[va_sl], y_meta[va_sl], pva_l, ava_l)
        me = eval_split(y_paw[va_sl], y_meta[va_sl], pva_e, ava_e)
        # Composite score balancing Pawpularity RMSE (strong weight) & 7-tip coaching AP strictly on VAL!
        sl = ml["mean_7tip_ap"] - 0.12 * (ml["rmse"] - 17.5)
        se = me["mean_7tip_ap"] - 0.12 * (me["rmse"] - 17.5)
        use_e = se >= sl
        mv_best = me if use_e else ml
        sc_best = se if use_e else sl
        print(
            f"  Ep {ep}/{epochs} ({time.time()-ep_t0:.1f}s) | loss={loss_sum/n_tr:.4f} | val_RMSE={mv_best['rmse']:.4f} | sp={mv_best['spearman']:.4f} "
            f"| mean7AP={mv_best['mean_7tip_ap']:.4f} | Blur={mv_best['tips']['Blur']['ap']:.3f} Face={mv_best['tips']['not_Face']['ap']:.3f} Eyes={mv_best['tips']['not_Eyes']['ap']:.3f}",
            flush=True,
        )
        history.append({"epoch": ep, "use_ema": use_e, "composite": round(sc_best, 5), "val": mv_best})
        if sc_best > best_comp:
            best_comp = sc_best
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in (ema if use_e else model).state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    torch.save(best_state, WORK / "unified_pecore_gold_best.pt")

    # Extract BOTH 2-TTA predictions AND exact single-shot browser embeddings for head fitting
    p_te_nn, a_te_nn, _ = predict_tta(model, imgs[te_sl], mt, st, device=device)
    m_te_nn = eval_split(y_paw[te_sl], y_meta[te_sl], p_te_nn, a_te_nn)
    print(f"\n>>> GOLD STUDENT NEURAL HEADS (2-TTA, best VAL ep={best_ep}):", flush=True)
    print(f"    TEST: RMSE={m_te_nn['rmse']:.4f} | sp={m_te_nn['spearman']:.4f} | mean7AP={m_te_nn['mean_7tip_ap']:.4f}", flush=True)

    U_paw_1v = l2n(predict_single_view(model, imgs, mt, st, device=device).astype(np.float64))
    np.savez_compressed(WORK / "paw_gold_student_1view_embs.npz", emb=U_paw_1v.astype(np.float32), n_train=n_tr, n_val=n_va, n_test=n_te)

    # 4. Extract exact single-shot embeddings on PetFinder.my dev photo-1s (n=12,760)
    rows = development_rows()
    y_ad = (rows.AdoptionSpeed >= 3).to_numpy(dtype=int)
    has_ph = rows.PhotoAmt.to_numpy() > 0
    have = np.flatnonzero(has_ph)
    pixels_ad = np.load(REVIEW / "encoders/first_pixels.npy", mmap_mode="r")
    assert len(pixels_ad) == len(have)
    U_ad = np.zeros((len(rows), 768), dtype=np.float32)
    enc = model.backbone.eval()
    with torch.no_grad():
        for s in range(0, len(have), 64):
            e = min(s + 64, len(have))
            x = torch.from_numpy(np.array(pixels_ad[s:e])).to(device).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mt) / st
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                U_ad[have[s:e]] = F.normalize(enc(x).float(), dim=-1).cpu().numpy()
    U_ad = l2n(U_ad.astype(np.float64))
    np.save(WORK / "petfinder_dev_photo1_gold_embs.npy", U_ad.astype(np.float32))

    # 5. Export backbone directly to exact browser INT8 ONNX (`pe_unified_gold_int8.onnx`)
    print("\nExporting Gold-distilled PE-Core backbone to browser INT8 ONNX...", flush=True)
    bb_cpu = model.backbone.cpu().eval()
    full_onnx = WORK / "pe_unified_gold_fp32.onnx"
    int8_onnx = WORK / "pe_unified_gold_int8.onnx"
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

    # FP32-vs-INT8 cosine parity check on 32 untouched test images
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

    # 6. Fit ALL 15 browser-compatible linear heads strictly on single-shot embeddings (ZERO test peeking!)
    print("\n=== FITTING ALL 15 BROWSER HEADS ON SINGLE-SHOT EMBEDDINGS (ZERO TEST PEEKING) ===", flush=True)
    y_paw64 = y_paw.astype(np.float64)
    y_meta_i = y_meta.astype(np.int32)
    lap_paw = np.load(COACH_V1 / "paw_pecore_gpu_cache.npz")["pix"][:, 0].astype(np.float64)
    # Also use Gold 16.95 teacher OOF target blend on train+val for Pawpularity linear head (strictly inside 8,446 CV pool!)
    y_paw_distill_tr = 0.35 * y_paw64[tr_sl] + 0.65 * gold_oofs["oof_meta_ridge"][tr_sl]
    y_paw_distill_trva = 0.35 * y_paw64[trva_sl] + 0.65 * gold_oofs["oof_meta_ridge"][trva_sl]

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

    # Compare raw-target vs teacher-blended linear head strictly on VAL (against true raw y_paw[va_sl]!)
    best_cfg = (999.0, 0.2, False)
    for use_teacher in (False, True):
        yt_src = y_paw_distill_tr if use_teacher else y_paw64[tr_sl]
        for lam in (0.02, 0.06, 0.2, 0.6, 2.0, 5.0, 12.0):
            wt, bt = fit_sig_paw(U_paw_1v[tr_sl], yt_src, lam)
            rv = float(root_mean_squared_error(y_paw64[va_sl], 100.0 * expit(U_paw_1v[va_sl] @ wt + bt)))
            if rv < best_cfg[0]:
                best_cfg = (rv, lam, use_teacher)
    val_paw_r, best_lam, best_use_t = best_cfg
    W[0], b[0] = fit_sig_paw(U_paw_1v[trva_sl], y_paw_distill_trva if best_use_t else y_paw64[trva_sl], best_lam)
    p_paw_te = 100.0 * expit(U_paw_1v[te_sl] @ W[0] + b[0])
    paw_metrics = {
        "rmse": round(float(root_mean_squared_error(y_paw64[te_sl], p_paw_te)), 4),
        "mae": round(float(mean_absolute_error(y_paw64[te_sl], p_paw_te)), 4),
        "r2": round(float(r2_score(y_paw64[te_sl], p_paw_te)), 4),
        "spearman": round(float(spearmanr(y_paw64[te_sl], p_paw_te).statistic), 4),
        "pearson": round(float(pearsonr(y_paw64[te_sl], p_paw_te).statistic), 4),
        "val_rmse": round(val_paw_r, 4),
        "selected_lam": best_lam,
        "teacher_blended_head": best_use_t,
        "n_test": n_te,
    }
    print(
        f"  Browser Pawpularity Head (1-shot, lam={best_lam}, teacher={best_use_t}, val={val_paw_r:.4f}): "
        f"UNTOUCHED TEST RMSE={paw_metrics['rmse']:.4f} | MAE={paw_metrics['mae']:.3f} | Sp={paw_metrics['spearman']:.4f} | R2={paw_metrics['r2']:.4f}",
        flush=True,
    )

    # Heads 1..12: Coaching tips (C & >=80% prec & >=8% recall strictly selected on VAL!)
    tip_entries = []
    tip_test_report = {}
    blur_calibrator = None
    for ci, col in enumerate(META_COLS):
        idx_out = ci + 1
        yt_tr, yt_va, yt_te = y_meta_i[tr_sl, ci], y_meta_i[va_sl, ci], y_meta_i[te_sl, ci]
        best_c, best_ap, best_clf = 0.3, -1.0, None
        for c in (0.03, 0.1, 0.3, 1.0, 3.0):
            clf = LogisticRegression(C=c, max_iter=500).fit(U_paw_1v[tr_sl], yt_tr)
            ap = average_precision_score(yt_va, clf.predict_proba(U_paw_1v[va_sl])[:, 1])
            if ap > best_ap:
                best_ap, best_c, best_clf = ap, c, clf
        W[idx_out] = best_clf.coef_[0]
        b[idx_out] = float(best_clf.intercept_[0])

        spec = next((s for s in TIP_SPECS if s[0] == col), None)
        if spec is not None:
            _, out_i, bad_val, advice = spec
            p_va = expit(U_paw_1v[va_sl] @ W[idx_out] + b[idx_out])
            p_te = expit(U_paw_1v[te_sl] @ W[idx_out] + b[idx_out])
            ybad_va, ybad_te = (yt_va == bad_val).astype(int), (yt_te == bad_val).astype(int)
            pbad_va = p_va if bad_val == 1 else (1.0 - p_va)
            pbad_te = p_te if bad_val == 1 else (1.0 - p_te)
            thr, p_v, r_v = select_thr(ybad_va, pbad_va, floor=0.80)
            ap_te = float(average_precision_score(ybad_te, pbad_te))
            auc_te = float(roc_auc_score(ybad_te, pbad_te))
            if thr is not None:
                yh = (pbad_te >= thr).astype(int)
                tn, fp, fn, tp = confusion_matrix(ybad_te, yh, labels=[0, 1]).ravel()
                prec_te = float(tp / max(tp + fp, 1))
                rec_te = float(tp / max(tp + fn, 1))
                enabled = bool(p_v >= 0.80 and r_v >= 0.08)  # Strictly VAL-gated! Zero test peeking!
                tip_test_report[col] = {
                    "ap": round(ap_te, 4), "auc": round(auc_te, 4),
                    "val_prec": round(p_v, 4), "val_rec": round(r_v, 4),
                    "test_prec": round(prec_te, 4), "test_rec": round(rec_te, 4), "enabled": enabled,
                }
                if enabled:
                    tip_entries.append({"index": out_i, "label": col, "bad": bad_val, "threshold": thr, "precision": p_v, "advice": advice})
                print(f"  Tip {col:10s}: Test AP={ap_te:.4f} (AUC={auc_te:.4f}) | Test Prec={100*prec_te:5.1f}% | Test Rec={100*rec_te:5.1f}%", flush=True)

        if col == "Blur":
            z_tr = U_paw_1v[tr_sl] @ W[idx_out] + b[idx_out]
            z_va = U_paw_1v[va_sl] @ W[idx_out] + b[idx_out]
            z_te = U_paw_1v[te_sl] @ W[idx_out] + b[idx_out]
            bclf = LogisticRegression(C=0.5, max_iter=500).fit(np.column_stack([z_tr, lap_paw[tr_sl]]), yt_tr)
            pb_va = bclf.predict_proba(np.column_stack([z_va, lap_paw[va_sl]]))[:, 1]
            pb_te = bclf.predict_proba(np.column_stack([z_te, lap_paw[te_sl]]))[:, 1]
            thr_b, p_vb, r_vb = select_thr(yt_va, pb_va, floor=0.80)
            yh_b = (pb_te >= thr_b).astype(int)
            tn, fp, fn, tp = confusion_matrix(yt_te, yh_b, labels=[0, 1]).ravel()
            blur_calibrator = {
                "index": 12,
                "intercept": float(bclf.intercept_[0]),
                "coef_logit": float(bclf.coef_[0, 0]),
                "coef_lap": float(bclf.coef_[0, 1]),
                "threshold": float(thr_b),
                "advice": "The photo looks blurry: hold steady in bright light or tap to focus on the pet.",
            }
            tip_test_report["Blur"] = {
                "ap": round(float(average_precision_score(yt_te, pb_te)), 4),
                "auc": round(float(roc_auc_score(yt_te, pb_te)), 4),
                "val_prec": round(p_vb, 4), "val_rec": round(r_vb, 4),
                "test_prec": round(float(tp / max(tp + fp, 1)), 4),
                "test_rec": round(float(tp / max(tp + fn, 1)), 4),
                "test_fpr": round(float(fp / max(fp + tn, 1)), 5),
                "enabled": True,
            }
            print(f"  Tip {'Blur+Lap':10s}: Test AP={tip_test_report['Blur']['ap']:.4f} (AUC={tip_test_report['Blur']['auc']:.4f}) | Test Prec={100*tip_test_report['Blur']['test_prec']:5.1f}% | Test Rec={100*tip_test_report['Blur']['test_rec']:5.1f}% | FPR={100*tip_test_report['Blur']['test_fpr']:.2f}%", flush=True)

    mean_7ap = float(np.mean([tip_test_report[k]["ap"] for k in ("Eyes", "Face", "Near", "Collage", "Occlusion", "Info", "Blur")]))
    print(f"  >>> Mean 7-Tip Browser Coaching AP: {mean_7ap:.4f}", flush=True)

    # Head 13: Strictly 0-leak 5-fold CC Adoption Risk on single-shot Gold student embeddings
    with np.load(REVIEW / "clean_slate_survival/oof.npz", allow_pickle=True) as cs:
        folds_ad = cs["folds"].astype(int)
    with np.load(REVIEW / "nextgen_unified/oof.npz", allow_pickle=True) as nu:
        profile_p = np.clip(nu["shipped_profile"].astype(float), 1e-6, 1 - 1e-6)
    profile_logit = logit(profile_p)

    best_ad = None
    for c_val in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
        oof_p = profile_p.copy()
        for f in range(5):
            tr = (folds_ad != f) & has_ph
            va = (folds_ad == f) & has_ph
            fit = LogisticRegression(C=c_val, max_iter=500).fit(np.column_stack([profile_logit[tr], U_ad[tr]]), y_ad[tr])
            oof_p[va] = fit.predict_proba(np.column_stack([profile_logit[va], U_ad[va]]))[:, 1]
        auc = float(roc_auc_score(y_ad, oof_p))
        if best_ad is None or auc > best_ad["auc"]:
            best_ad = {"C": c_val, "auc": auc, "oof": oof_p}

    fit_ad = LogisticRegression(C=best_ad["C"], max_iter=500).fit(np.column_stack([profile_logit[has_ph], U_ad[has_ph]]), y_ad[has_ph])
    W[13] = fit_ad.coef_[0, 1:]
    b[13] = float(fit_ad.intercept_[0])
    coef_prof = float(fit_ad.coef_[0, 0])
    centre_ad = float(np.mean(U_ad[has_ph] @ W[13] + b[13]))
    risk_head = {
        "index": 13, "low": -4.0, "high": 4.0,
        "intercept": centre_ad, "coef_profile": coef_prof, "coef_photo": 1.0, "centre": centre_ad,
    }
    m_ad = evaluate_slice(y_ad, best_ad["oof"], rows, f"Gold-Distilled Unified Apache-2.0 PE-Core (C={best_ad['C']})")
    print(f"  Adoption Risk (0-leak 5-fold CC): AUC={m_ad['roc_auc']:.5f} | Brier={m_ad['brier']:.5f} | ECE={m_ad['ece']:.5f} | Acc={100*m_ad['accuracy']:.2f}% | HighConf={100*m_ad['high_conf_accuracy']:.2f}%", flush=True)

    # Output 14: Out-of-Range centroid
    centroid = l2n(np.vstack([U_paw_1v[trva_sl], U_ad[has_ph]]).mean(axis=0, keepdims=True))[0]
    dists = 1.0 - (U_paw_1v[trva_sl] @ centroid)
    dist_scale = float(np.median(dists))
    oor_thr = float(np.quantile(dists / max(dist_scale, 1e-6), 0.99))

    # 7. Assemble SHA-256 Verified Complete Best-Model Archive (ZERO browser/app files touched!)
    print(f"\n=== SAVING SHA-256 VERIFIED BEST-MODEL ARCHIVE -> {ARCHIVE} ===", flush=True)
    if ARCHIVE.exists():
        shutil.rmtree(ARCHIVE)
    ARCHIVE.mkdir(parents=True, exist_ok=True)

    # 7A. Drop-in Browser-Deployable 98 MB 100% Apache-2.0 Model Pack (models ONLY; app/ untouched!)
    b_models = ARCHIVE / "browser_ready_models_apache2_98mb"
    enc_dir = b_models / "encoder"
    enc_dir.mkdir(parents=True, exist_ok=True)
    # Copy base tabular/text/shelter JSONs from compliant preview's models/ (excluding old encoder bins & photo_model.json)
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
    # Also store the single unsplit ONNX file for convenience
    copy_if_exists(int8_onnx, b_models / "pe_unified_gold_int8.onnx")

    photo_meta_new = {
        "size": 224,
        "preprocess": "whole-photo-area-224-v1",
        "license": "100% Apache-2.0 (Gold-Distilled PE-Core-B-16 INT8 from 16.95 SigLIP2-SO400M-384 + PE-Core-L-14-336 Teachers; ZERO ImageNet-1K, ZERO DINOv2)",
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

    browser_report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "license": "100% Apache-2.0 (FAQ #772118 Commercial-Use Clean; ZERO ImageNet-1K, ZERO DINOv2)",
        "deployed_to_browser": False,
        "app_untouched": True,
        "holdout_touched": False,
        "best_epoch_by_val": best_ep,
        "onnx_bytes": len(model_bytes),
        "onnx_mb": round(sz_mb, 2),
        "onnx_sha256": enc_sha,
        "encoder_parts": parts,
        "fp32_vs_int8_cosine_32": round(mean_cos, 6),
        "pawpularity_untouched_test_1shot_browser": paw_metrics,
        "pawpularity_untouched_test_2tta_neural": m_te_nn,
        "photo_coaching_untouched_test_1shot_browser": tip_test_report,
        "mean_7tip_ap_1shot_browser": round(mean_7ap, 4),
        "enabled_tips_count": len(tip_entries) + 1,
        "adoption_risk_0leak_cc_1shot_browser": m_ad,
        "history": history,
    }
    (b_models / "browser_model_report.json").write_text(json.dumps(browser_report, indent=2), encoding="utf-8")
    (WORK / "browser_model_report.json").write_text(json.dumps(browser_report, indent=2), encoding="utf-8")

    # 7B. Offline 16.9525 Gold Pawpularity Teacher Stack
    b_gold = ARCHIVE / "pawpularity_gold_16_95_teacher"
    copy_if_exists(GOLD / "master_gold_paw_report.json", b_gold / "master_gold_paw_report.json")
    copy_if_exists(GOLD / "master_gold_paw_oofs.npz", b_gold / "master_gold_paw_oofs.npz")
    copy_if_exists(GOLD / "folds_5_8446.npy", b_gold / "folds_5_8446.npy")
    copy_if_exists(GOLD / "ft5f_siglip/report.json", b_gold / "ft5f_siglip_report.json")
    copy_if_exists(GOLD / "ft5f_pe/report.json", b_gold / "ft5f_pe_report.json")
    copy_if_exists(WORK / "unified_pecore_gold_best.pt", b_gold / "unified_pecore_gold_best.pt")

    # 7C. Photo Coaching Specialists (0.869 mean AP)
    b_coach = ARCHIVE / "photo_coaching_apache2_specialists"
    copy_if_exists(UP / "master_paw_coaching_report.json", b_coach / "master_paw_coaching_report.json")

    # 7D. PetFinder.my Multi-Photo 1-5 Adoption Risk (0.72543 AUC, ECE 0.00619)
    b_ad = ARCHIVE / "petfinder_apache2_multiphoto_1_5"
    copy_if_exists(UP / "petfinder_apache2_multiphoto/metrics.json", b_ad / "metrics.json")
    copy_if_exists(UP / "petfinder_apache2_multiphoto/oof_apache2.npz", b_ad / "oof_apache2.npz")

    # 7E. Strictly Public-Domain 6-Shelter Survival (418,950 stays, 0.900 -> 0.978 AUC)
    b_surv = ARCHIVE / "public_domain_6shelter_survival"
    copy_if_exists(REVIEW / "track2_loso_shelter/public_domain_6shelter_report.json", b_surv / "public_domain_6shelter_report.json")
    copy_if_exists(UP / "day0_to_day7_survival_report.json", b_surv / "day0_to_day7_survival_report.json")

    # 7F. KonIQ-10k Single-Digit Visual Quality Research Benchmark (4.6729 RMSE, strictly separated from browser bundle)
    b_koniq = ARCHIVE / "koniq10k_visual_quality_separated_research"
    copy_if_exists(UP / "koniq10k_visual_quality/report.json", b_koniq / "report.json")

    # Full per-file SHA-256 manifest
    files = sorted([p for p in ARCHIVE.rglob("*") if p.is_file()])
    entries = []
    tot_bytes = 0
    for p in files:
        sz = p.stat().st_size
        tot_bytes += sz
        entries.append({
            "path": str(p.relative_to(ARCHIVE)).replace("\\", "/"),
            "bytes": sz,
            "sha256": sha256_file(p),
        })

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "snapshot_dir": str(ARCHIVE),
        "faq_772118_commercial_clean_browser_bundle": True,
        "deployed_to_browser": False,
        "app_untouched": True,
        "dist_submission_untouched": True,
        "holdout_touched": False,
        "file_count": len(entries),
        "total_bytes": tot_bytes,
        "total_mb": round(tot_bytes / (1024 * 1024), 2),
        "headline_browser_model": {
            "onnx_mb": round(sz_mb, 2),
            "fp32_vs_int8_cos": round(mean_cos, 6),
            "pawpularity_test_rmse": paw_metrics["rmse"],
            "pawpularity_test_spearman": paw_metrics["spearman"],
            "pawpularity_test_r2": paw_metrics["r2"],
            "mean_7tip_coaching_ap": round(mean_7ap, 4),
            "enabled_tips": len(tip_entries) + 1,
            "adoption_0leak_cc_auc": round(m_ad["roc_auc"], 5),
            "adoption_0leak_cc_ece": round(m_ad["ece"], 5),
            "adoption_high_conf_acc": round(m_ad["high_conf_accuracy"], 4),
        },
        "headline_offline_teachers": {
            "pawpularity_gold_test_rmse": 16.9525,
            "pawpularity_gold_test_spearman": 0.5469,
            "pawpularity_gold_test_r2": 0.3449,
            "adoption_multiphoto_1_5_auc": 0.72543,
            "shelter_6city_day0_to_day14_auc": "0.8996 -> 0.9778",
            "koniq10k_separated_research_rmse": 4.6729,
        },
        "files": entries,
    }
    (ARCHIVE / "BEST_MODEL_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    card = f"""# Best Model Archive — 2026-12-29 Gold Apache-2.0 (`FAQ #772118` Clean)

**Deployment Status:** SAVED ONLY — **NOT deployed to browser**. `app/`, `dist-submission/`, and preview directories remain **100% untouched**. Locked 15% rescuer holdout remains **100% untouched**.

## 1. Browser-Deployable Unified Single-Model Pack (`browser_ready_models_apache2_98mb/`)
- **Encoder:** `pe_unified_gold_int8.onnx` (`{sz_mb:.2f} MB`, split into `{len(parts)}` × `<=24 MiB` `pe-*.bin` parts, 100% Apache-2.0 `PE-Core-B-16`, distilled from our `16.9525` Gold teacher + `SigLIP2-SO400M-384` & `PE-Core-L-14-336` 4-view TTA features + `SigLIP2` coaching teacher; ZERO ImageNet-1K, ZERO DINOv2)
- **Quantization Parity (`32` untouched test images):** FP32-vs-INT8 cosine = **`{mean_cos:.6f}`**
- **Pawpularity (1-shot browser head, untouched test `n = 1,466`):** **`{paw_metrics['rmse']:.4f}` RMSE** | MAE `{paw_metrics['mae']:.3f}` | Spearman **`{paw_metrics['spearman']:.4f}`** | R² `{paw_metrics['r2']:.4f}` (vs shipped MobileNetV3 `17.95` RMSE / previous unified browser `17.709` RMSE)
- **Photo Coaching (1-shot browser heads, untouched test `n = 1,466`, `{len(tip_entries)+1}/7` tips enabled):** Mean 7-Tip AP = **`{mean_7ap:.4f}`**
  - `not_Face` `{tip_test_report['Face']['ap']:.4f}` | `not_Eyes` `{tip_test_report['Eyes']['ap']:.4f}` | `Blur+Lap` `{tip_test_report['Blur']['ap']:.4f}` | `Occlusion` `{tip_test_report['Occlusion']['ap']:.4f}` | `not_Near` `{tip_test_report['Near']['ap']:.4f}` | `Collage` `{tip_test_report['Collage']['ap']:.4f}` | `Info` `{tip_test_report['Info']['ap']:.4f}`
- **PetFinder.my Adoption Risk (strictly 0-leak 5-fold CC, `n = 12,760`):** AUC **`{m_ad['roc_auc']:.5f}`** | Brier `{m_ad['brier']:.5f}` | ECE **`{m_ad['ece']:.5f}`** | High-Conf Acc **`{100*m_ad['high_conf_accuracy']:.2f}%`** | Single-kitten hits `@50%` `{m_ad['single_kitten_hits_50']}/{m_ad['single_kitten_total_long']}`

## 2. Full Offline Gold Teachers & Supporting Benchmarks (Archived Alongside)
- **Pawpularity Gold Teacher Stack (`pawpularity_gold_16_95_teacher/`):** **`16.9525` RMSE** | MAE `12.374` | Spearman **`0.5469`** | R² `0.3449` (`n = 1,466` untouched test, 100% Apache-2.0)
- **PetFinder.my Multi-Photo 1–5 (`petfinder_apache2_multiphoto_1_5/`):** **`0.72543` AUC** | ECE **`0.00619`** | F1 `0.66236` | Single-kitten hits `@50%` **`122 / 622`** (`+63%` vs shipped)
- **Public-Domain 6-Shelter Survival (`public_domain_6shelter_survival/`, `418,950` real stays):** Competing-Risk AUC Day 0 **`0.8996`** → Day 3 **`0.9270`** → Day 7 **`0.9532`** → Day 14 **`0.9778`**
- **KonIQ-10k Visual Quality (`koniq10k_visual_quality_separated_research/`, separated from browser bundle):** **`4.6729` RMSE** | Spearman **`0.9429`** (`n = 2,015` untouched test)

## Integrity
- `{manifest['file_count']}` files, `{manifest['total_mb']} MB`, full SHA-256 checksums in `BEST_MODEL_MANIFEST.json`.
"""
    (ARCHIVE / "MODEL_CARD.md").write_text(card, encoding="utf-8")
    print(f"\nDONE in {time.time()-t0:.1f}s -> {ARCHIVE} ({manifest['total_mb']} MB, {manifest['file_count']} files)", flush=True)


if __name__ == "__main__":
    main()
