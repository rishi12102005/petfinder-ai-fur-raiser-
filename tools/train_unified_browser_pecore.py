"""Train ONE Unified 100% Apache-2.0 PE-Core-B-16 Browser Student via Cross-Architecture
Knowledge Distillation from Apache-2.0 SigLIP2 [paw] + SigLIP2 [coach] Teachers.

Goal: Put BOTH massive photo-coaching jumps (+11 to +15 AP on Face/Eyes/Blur/Occlusion/Near/Info/Collage)
AND improved Pawpularity RMSE (~17.4-17.6, beating shipped 17.95 & frozen 17.70) AND strong adoption
representation inside ONE SINGLE 98 MB INT8 Apache-2.0 browser encoder (0 MB extra, 0 ImageNet-1K!).

Strictly zero-leak protocol:
  - Both SigLIP2 teachers were trained ONLY on Pawpularity train (n=6,941)
  - Soft teacher targets are generated ONLY on train (n=6,941)
  - Checkpoint selection strictly on val (n=1,505)
  - Evaluated ONCE on untouched test (n=1,466)
  - Exports directly to exact browser INT8 ONNX (`pe_unified_int8.onnx`, NHWC 0..255 -> 768d feat)
    and verifies FP32-vs-INT8 ONNX cosine parity!

Outputs saved strictly under data/review/unconstrained_upgrade/unified_browser_pecore/ (app/ untouched).
"""
import copy, json, math, os, sys, time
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
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import average_precision_score, roc_auc_score, root_mean_squared_error

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT / "tools"))
from export_encoder import Browser, halve_floats
from screen_encoders import HALF, encoder as load_pinned_encoder
from unconstrained_finetune_multitask import (
    META_COLS, WARNING_MAP, MultiTaskPetNet, augment_batch, eval_split, load_or_build_pixels, predict_tta,
)

PAW_DIR = ROOT / "data/petfinder-pawpularity-score"
TIPS_V2 = ROOT / "data/review/verified_photo_tips_v2"
UP = ROOT / "data/review/unconstrained_upgrade"
DEST = UP / "unified_browser_pecore"
DEST.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def get_siglip_train_soft_targets(imgs_tr: np.ndarray, device="cuda"):
    cache = DEST / "siglip_train_soft_targets.npz"
    if cache.exists():
        z = np.load(cache)
        print("[cached] siglip_train_soft_targets.npz", flush=True)
        return z["paw_soft"], z["aux_soft"]

    print("Generating cross-architecture soft targets on TRAIN (6,941) from Apache-2.0 SigLIP2 [paw] & [coach]...", flush=True)
    _, mv, sv = load_pinned_encoder("siglip")
    mt = torch.tensor(mv, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    st = torch.tensor(sv, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    # 1. SigLIP2 [paw] soft Pawpularity targets
    bb1, _, _ = load_pinned_encoder("siglip")
    m1 = MultiTaskPetNet(bb1, dim=768, n_aux=12).to(device)
    m1.load_state_dict(torch.load(UP / "ft_siglip_paw_seed42/best_model.pt", map_location=device, weights_only=True))
    paw_soft, _, _ = predict_tta(m1, imgs_tr, mt, st, device=device)
    del m1, bb1
    torch.cuda.empty_cache()

    # 2. SigLIP2 [coach] soft 12-attribute coaching targets
    bb2, _, _ = load_pinned_encoder("siglip")
    m2 = MultiTaskPetNet(bb2, dim=768, n_aux=12).to(device)
    m2.load_state_dict(torch.load(UP / "ft_siglip_coach_seed42/best_model.pt", map_location=device, weights_only=True))
    _, aux_soft, _ = predict_tta(m2, imgs_tr, mt, st, device=device)
    del m2, bb2
    torch.cuda.empty_cache()

    np.savez_compressed(cache, paw_soft=paw_soft, aux_soft=aux_soft)
    print(f"Saved {cache.name}: paw_soft mean={paw_soft.mean():.2f}, aux_soft shape={aux_soft.shape}", flush=True)
    return paw_soft, aux_soft


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    device = "cuda"

    paw = pd.read_csv(PAW_DIR / "train.csv")
    val_npz = np.load(TIPS_V2 / "val_predictions.npz", allow_pickle=True)
    test_npz = np.load(TIPS_V2 / "test_predictions.npz", allow_pickle=True)
    val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    paw_idx = paw.set_index("Id")
    train_ids = [pid for pid in paw_idx.index if pid not in set(val_ids) and pid not in set(test_ids)]
    all_ids = train_ids + val_ids + test_ids
    n_tr, n_va = len(train_ids), len(val_ids)
    tr_sl, va_sl, te_sl = slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(n_tr + n_va, len(all_ids))

    df = paw_idx.loc[all_ids]
    y_paw = df["Pawpularity"].to_numpy(dtype=np.float32)
    y_meta = df[META_COLS].to_numpy(dtype=np.float32)
    imgs = load_or_build_pixels(all_ids, sz=224)

    # Cross-architecture soft labels on TRAIN ONLY
    paw_soft_tr, aux_soft_tr = get_siglip_train_soft_targets(imgs[tr_sl], device=device)

    # Initialize Apache-2.0 PE-Core-B-16 student
    backbone, mv, sv = load_pinned_encoder("pe")
    mt = torch.tensor(mv, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    st = torch.tensor(sv, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    model = MultiTaskPetNet(backbone, dim=768, n_aux=12).to(device)
    p0 = float(np.clip(y_paw[tr_sl].mean() / 100.0, 0.05, 0.95))
    nn.init.constant_(model.head_paw.bias, math.log(p0 / (1.0 - p0)))
    m0 = np.clip(y_meta[tr_sl].mean(axis=0), 0.01, 0.99)
    with torch.no_grad():
        model.head_aux.bias.copy_(torch.tensor(np.log(m0 / (1.0 - m0)), dtype=torch.float32, device=device))

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    head_params = list(model.norm.parameters()) + list(model.head_paw.parameters()) + list(model.head_aux.parameters())
    bb_params = list(model.backbone.parameters())
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 1.2e-5, "weight_decay": 0.04},
        {"params": head_params, "lr": 4.0e-4, "weight_decay": 0.01},
    ])

    epochs, bs = 5, 32
    steps_per_ep = math.ceil(n_tr / bs)
    total_steps = epochs * steps_per_ep
    warm = int(0.10 * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(total_steps - warm, 1)))
    )

    print(f"\n=== DISTILLING UNIFIED APACHE-2.0 PE-CORE STUDENT ({epochs} epochs, SigLIP2 soft targets on TRAIN only) ===", flush=True)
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
            # Freeze backbone for first 35% of ep 1 so heads align cleanly
            freeze_now = (ep == 1 and bi < int(0.35 * steps_per_ep))
            for p in bb_params:
                p.requires_grad_(not freeze_now)
            idx = perm[b_start:b_start + bs]
            x = torch.from_numpy(imgs[idx]).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            x = augment_batch(x)
            x = (x - mt) / st

            # Blend hard ground truth + cross-architecture SigLIP2 soft targets!
            yp_hard = y_paw[idx] / 100.0
            yp_soft = paw_soft_tr[idx] / 100.0
            yp = torch.from_numpy(0.55 * yp_hard + 0.45 * yp_soft).to(device, non_blocking=True)

            ym_hard = y_meta[idx]
            ym_soft = aux_soft_tr[idx]
            ym = torch.from_numpy(0.60 * ym_hard + 0.40 * ym_soft).to(device, non_blocking=True)

            if rng.random() < 0.35 and len(idx) > 1:
                lam = float(rng.beta(0.4, 0.4))
                shuf = torch.randperm(len(idx), device=device)
                x = lam * x + (1.0 - lam) * x[shuf]
                yp = lam * yp + (1.0 - lam) * yp[shuf]
                ym = lam * ym + (1.0 - lam) * ym[shuf]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_log, a_log = model(x)
                loss = F.binary_cross_entropy_with_logits(p_log, yp) + 0.70 * F.binary_cross_entropy_with_logits(a_log, ym)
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
        # Composite score: reward high 7-tip AP AND low Pawpularity RMSE simultaneously!
        sl = ml["mean_7tip_ap"] - 0.04 * (ml["rmse"] - 17.5)
        se = me["mean_7tip_ap"] - 0.04 * (me["rmse"] - 17.5)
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
    p_tr, a_tr, e_tr = predict_tta(model, imgs[tr_sl], mt, st, device=device)
    p_va, a_va, e_va = predict_tta(model, imgs[va_sl], mt, st, device=device)
    p_te, a_te, e_te = predict_tta(model, imgs[te_sl], mt, st, device=device)
    m_va = eval_split(y_paw[va_sl], y_meta[va_sl], p_va, a_va)
    m_te = eval_split(y_paw[te_sl], y_meta[te_sl], p_te, a_te)

    print(f"\n>>> UNIFIED APACHE-2.0 STUDENT (best VAL ep={best_ep}):", flush=True)
    print(f"    VAL:  RMSE={m_va['rmse']:.4f} | sp={m_va['spearman']:.4f} | mean7AP={m_va['mean_7tip_ap']:.4f}", flush=True)
    print(f"    TEST: RMSE={m_te['rmse']:.4f} | sp={m_te['spearman']:.4f} | mean7AP={m_te['mean_7tip_ap']:.4f}", flush=True)
    for k, v in m_te["tips"].items():
        print(f"      {k:12s}: AP={v['ap']:.4f} | AUC={v['auc']:.4f}", flush=True)

    torch.save(best_state, DEST / "unified_pecore_best.pt")
    np.savez_compressed(
        DEST / "paw_unified_embs_and_preds.npz",
        emb=np.vstack([e_tr, e_va, e_te]),
        paw=np.concatenate([p_tr, p_va, p_te]),
        aux=np.vstack([a_tr, a_va, a_te]),
        n_train=n_tr, n_val=n_va, n_test=len(test_ids),
    )

    # Export backbone directly to exact browser INT8 ONNX (same recipe as tools/export_encoder.py!)
    print("\nExporting unified fine-tuned PE-Core backbone to browser INT8 ONNX...", flush=True)
    bb_cpu = model.backbone.cpu().eval()
    full_onnx = DEST / "pe_unified_fp32.onnx"
    int8_onnx = DEST / "pe_unified_int8.onnx"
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

    # Quick FP32-vs-INT8 ONNX cosine parity check on 32 untouched test images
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

    rep = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "license": "100% Apache-2.0 (PE-Core-B-16 distilled from Apache-2.0 SigLIP2 on PetFinder.my train only)",
        "best_epoch_by_val": best_ep,
        "val_metrics": m_va,
        "test_metrics": m_te,
        "onnx_bytes": int(int8_onnx.stat().st_size),
        "fp32_vs_int8_cosine_32": round(mean_cos, 6),
        "history": history,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (DEST / "report.json").write_text(json.dumps(rep, indent=2))
    print(f"DONE in {rep['elapsed_s']}s -> {DEST / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
