"""ALL-123 STEP 2: Semi-Supervised Noisy-Student Distillation on ~19,350 Real Malaysian
PetFinder.my Photos (6,941 Labeled Pawpularity Train [2x] + ~12,400 Deduplicated
PetFinder.my Adoption Dev Photo-1s — ZERO AdoptionSpeed Label Leakage!).

100% Apache-2.0 / FAQ #772118 Commercial-Clean:
  - Backbone: timm/PE-Core-B-16 (Apache-2.0, 97.98 MB INT8 ONNX export)
  - Teachers: Step-1 Multi-Layer Spatial 384/336 + Censored Distributional Pawpularity
              + Upgraded Spatial Coaching + PetOptics-Q100 + 384/336 Feature Alignment
  - ZERO AdoptionSpeed labels fed into backbone training -> 5-fold CC adoption stays 100% zero-leak!
  - Best checkpoint selected STRICTLY on Pawpularity val (n=1,505).

Outputs saved strictly under data/review/all123_ethical_push/ (app/ untouched).
"""
import copy, json, math, os, sys, time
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
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from PIL import Image, ImageOps

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT / "tools"))
from export_compliant_apache2_preview import META_COLS, l2n
from export_encoder import Browser, halve_floats
from screen_encoders import HALF, encoder as load_pinned_encoder
from unconstrained_finetune_multitask import augment_batch, eval_split, load_or_build_pixels
from verify_run import DATA, development_rows

REVIEW = DATA / "review"
PAW_DIR = DATA / "petfinder-pawpularity-score"
IMG_DIR_AD = DATA / "petfinder-adoption-prediction/train_images"
TIPS_V2 = REVIEW / "verified_photo_tips_v2"
GOLD = REVIEW / "paw_gold_push"
ALL4 = REVIEW / "all4_breakthrough"
DEST = REVIEW / "all123_ethical_push"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class NoisyStudentPetNet(nn.Module):
    def __init__(self, bb, dim=768, n_aux=12, d_sig=1152, d_pel=1024):
        super().__init__()
        self.backbone = bb
        self.norm = nn.LayerNorm(dim)
        self.drops = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.head_paw = nn.Linear(dim, 1)
        self.head_aux = nn.Linear(dim, n_aux)
        self.head_q100 = nn.Linear(dim, 1)
        # Training-only alignment projectors (discarded before ONNX export!)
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
    emb_1s = np.zeros((n, 768), dtype=np.float32)
    emb_2t = np.zeros((n, 768), dtype=np.float32)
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
        emb_1s[s:s + len(x)] = n1.cpu().numpy()
        emb_2t[s:s + len(x)] = F.normalize(0.5 * (n1 + n2), dim=-1).cpu().numpy()
    return paw, aux, emb_1s, emb_2t


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)

    # 1. Exact Pawpularity split ordering
    paw = pd.read_csv(PAW_DIR / "train.csv")
    val_npz = np.load(TIPS_V2 / "val_predictions.npz", allow_pickle=True)
    test_npz = np.load(TIPS_V2 / "test_predictions.npz", allow_pickle=True)
    val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    paw_idx = paw.set_index("Id")
    train_ids = [pid for pid in paw_idx.index if pid not in set(val_ids) and pid not in set(test_ids)]
    all_ids = train_ids + val_ids + test_ids
    n_tr, n_va, n_te = len(train_ids), len(val_ids), len(test_ids)
    tr_sl, va_sl, te_sl = slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(n_tr + n_va, len(all_ids))

    df = paw_idx.loc[all_ids]
    y_paw = df["Pawpularity"].to_numpy(dtype=np.float32)
    y_meta = df[META_COLS].to_numpy(dtype=np.float32)
    imgs_paw = load_or_build_pixels(all_ids, sz=224)

    # 2. Load Step-1 teachers + deduplicated PetFinder dev Photo-1 pseudo-labels!
    st1 = np.load(DEST / "step1_teachers_and_pseudo.npz")
    paw_t_tr = st1["oof_dist_blend"][tr_sl].astype(np.float32)
    coach_t_tr = st1["tr_coach_soft"].astype(np.float32)
    q100_t_tr = np.load(ALL4 / "lever2_petoptics_quality/real_petfinder_petoptics_q100.npz")["real_q"][tr_sl].astype(np.float32)
    sig400_tr = np.load(GOLD / "siglip2_so400m_384_4tta.npz")["emb_4tta"][tr_sl].astype(np.float32)
    pel336_tr = np.load(GOLD / "pecore_l14_336_4tta.npz")["emb_4tta"][tr_sl].astype(np.float32)

    keep_ad_mask = st1["keep_ad_mask"].astype(bool)
    clean_ad_idx = np.flatnonzero(keep_ad_mask)
    paw_pseudo = st1["paw_pseudo"].astype(np.float32)
    coach_pseudo = st1["coach12_pseudo"].astype(np.float32)
    ad_sig_clean = st1["ad_sig_clean"].astype(np.float32)
    ad_pel_clean = st1["ad_pel_clean"].astype(np.float32)
    first_pixels = np.load(REVIEW / "encoders/first_pixels.npy", mmap_mode="r")
    n_unl = len(clean_ad_idx)
    print(
        f"=== ALL-123 STEP 2: NOISY-STUDENT ON {n_tr:,}x2 LABELED + {n_unl:,} CLEAN DEV PHOTO-1s "
        f"= {2*n_tr + n_unl:,} SAMPLES/EPOCH ===",
        flush=True,
    )

    # 3. Initialize 100% Apache-2.0 PE-Core-B-16 Student
    backbone, mv, sv = load_pinned_encoder("pe")
    mt = torch.tensor(mv, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
    st = torch.tensor(sv, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
    model = NoisyStudentPetNet(backbone, dim=768, n_aux=12, d_sig=sig400_tr.shape[1], d_pel=pel336_tr.shape[1]).to(DEVICE)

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
        {"params": bb_params, "lr": 1.4e-5, "weight_decay": 0.04},
        {"params": head_params, "lr": 5.0e-4, "weight_decay": 0.01},
    ])

    epochs, bs = 8, 32
    unl_weight = float(os.environ.get("NS_UNL_WEIGHT", "0.75"))
    lab_batches_ep = math.ceil((2 * n_tr) / bs)
    unl_batches_ep = math.ceil(n_unl / bs)
    tot_batches_ep = lab_batches_ep + unl_batches_ep
    total_steps = epochs * tot_batches_ep
    warm = int(0.08 * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(total_steps - warm, 1)))
    )

    ckpt_p = DEST / "unified_ns_best.pt"
    history = []
    if ckpt_p.exists():
        print(f"[cached] {ckpt_p.name}", flush=True)
        model.load_state_dict(torch.load(ckpt_p, map_location=DEVICE, weights_only=True))
        best_ep = -1
    else:
        best_comp, best_state, best_ep, step = -999.0, None, -1, 0
        for ep in range(1, epochs + 1):
            ep_t0 = time.time()
            model.train()
            # Build interleaved labeled (2x) + unlabeled batch list
            perm_l = np.concatenate([rng.permutation(n_tr), rng.permutation(n_tr)])
            perm_u = rng.permutation(n_unl)
            schedule = [("L", i) for i in range(0, len(perm_l), bs)] + [("U", i) for i in range(0, len(perm_u), bs)]
            rng.shuffle(schedule)
            loss_sum = 0.0
            n_seen = 0
            for bi, (kind, start) in enumerate(schedule):
                freeze_now = (ep == 1 and bi < int(0.15 * len(schedule)))
                for p in bb_params:
                    p.requires_grad_(not freeze_now)
                if kind == "L":
                    idx = perm_l[start:start + bs]
                    x = torch.from_numpy(np.array(imgs_paw[idx])).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                    yp = torch.from_numpy((0.25 * y_paw[idx] + 0.75 * paw_t_tr[idx]) / 100.0).to(DEVICE, non_blocking=True)
                    ym = torch.from_numpy(0.45 * y_meta[idx] + 0.55 * coach_t_tr[idx]).to(DEVICE, non_blocking=True)
                    yq = torch.from_numpy(q100_t_tr[idx] / 100.0).to(DEVICE, non_blocking=True)
                    t_sig = torch.from_numpy(sig400_tr[idx]).to(DEVICE, non_blocking=True)
                    t_pel = torch.from_numpy(pel336_tr[idx]).to(DEVICE, non_blocking=True)
                    has_q = True
                    w_mult = 1.0
                else:
                    idx = perm_u[start:start + bs]
                    pix_idx = clean_ad_idx[idx]
                    x = torch.from_numpy(np.array(first_pixels[pix_idx])).to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                    yp = torch.from_numpy(paw_pseudo[idx] / 100.0).to(DEVICE, non_blocking=True)
                    ym = torch.from_numpy(coach_pseudo[idx]).to(DEVICE, non_blocking=True)
                    yq = None
                    t_sig = torch.from_numpy(ad_sig_clean[idx]).to(DEVICE, non_blocking=True)
                    t_pel = torch.from_numpy(ad_pel_clean[idx]).to(DEVICE, non_blocking=True)
                    has_q = False
                    w_mult = unl_weight

                x = augment_batch(x)
                x = (x - mt) / st
                if rng.random() < 0.30 and len(idx) > 1:
                    lam = float(rng.beta(0.4, 0.4))
                    shuf = torch.randperm(len(idx), device=DEVICE)
                    x = lam * x + (1.0 - lam) * x[shuf]
                    yp = lam * yp + (1.0 - lam) * yp[shuf]
                    ym = lam * ym + (1.0 - lam) * ym[shuf]
                    if has_q:
                        yq = lam * yq + (1.0 - lam) * yq[shuf]
                    t_sig = F.normalize(lam * t_sig + (1.0 - lam) * t_sig[shuf], dim=-1)
                    t_pel = F.normalize(lam * t_pel + (1.0 - lam) * t_pel[shuf], dim=-1)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p_log, a_log, q_log, _, p_sig, p_pel = model(x, return_all=True)
                    l_paw = F.binary_cross_entropy_with_logits(p_log, yp) + 0.30 * F.mse_loss(torch.sigmoid(p_log), yp)
                    l_aux = F.binary_cross_entropy_with_logits(a_log, ym)
                    l_feat = (
                        (1.0 - F.cosine_similarity(F.normalize(p_sig.float(), dim=-1), t_sig, dim=-1)).mean()
                        + (1.0 - F.cosine_similarity(F.normalize(p_pel.float(), dim=-1), t_pel, dim=-1)).mean()
                    )
                    loss = w_mult * (1.45 * l_paw + 0.70 * l_aux + 0.55 * l_feat)
                    if has_q:
                        loss = loss + 0.25 * F.mse_loss(torch.sigmoid(q_log), yq)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                step += 1
                loss_sum += float(loss.item()) * len(idx)
                n_seen += len(idx)

                dec = min(0.994, (1 + step) / (10 + step))
                with torch.no_grad():
                    for pe_p, m_p in zip(ema.parameters(), model.parameters()):
                        pe_p.data.mul_(dec).add_(m_p.data, alpha=1.0 - dec)

            pva_l, ava_l, _, _ = predict_2tta(model, imgs_paw[va_sl], mt, st)
            pva_e, ava_e, _, _ = predict_2tta(ema, imgs_paw[va_sl], mt, st)
            ml = eval_split(y_paw[va_sl], y_meta[va_sl], pva_l, ava_l)
            me = eval_split(y_paw[va_sl], y_meta[va_sl], pva_e, ava_e)
            sl = ml["mean_7tip_ap"] - 0.14 * (ml["rmse"] - 17.25)
            se = me["mean_7tip_ap"] - 0.14 * (me["rmse"] - 17.25)
            use_e = se >= sl
            mv_b, sc_b = (me, se) if use_e else (ml, sl)
            print(
                f"  Ep {ep:2d}/{epochs} ({time.time()-ep_t0:.1f}s) | loss={loss_sum/n_seen:.4f} | val_RMSE={mv_b['rmse']:.4f} | sp={mv_b['spearman']:.4f} "
                f"| mean7AP={mv_b['mean_7tip_ap']:.4f} | Blur={mv_b['tips']['Blur']['ap']:.3f} Face={mv_b['tips']['not_Face']['ap']:.3f} Eyes={mv_b['tips']['not_Eyes']['ap']:.3f}",
                flush=True,
            )
            history.append({"epoch": ep, "use_ema": use_e, "composite": round(sc_b, 5), "val": mv_b})
            if sc_b > best_comp:
                best_comp, best_ep = sc_b, ep
                best_state = {k: v.detach().cpu().clone() for k, v in (ema if use_e else model).state_dict().items()}
                torch.save(best_state, ckpt_p)

            # Plan safety guard: abort cleanly if pseudo-labels cause >0.15 RMSE drift by Epoch 4
            if ep == 4 and mv_b["rmse"] > 17.41:
                print(f"ABORT/REPLAN TRIGGER: Ep 4 val_RMSE={mv_b['rmse']:.4f} > 17.41 (unl_weight={unl_weight})", flush=True)
                (DEST / "step2_history_aborted.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
                sys.exit(2)

        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    # 4. Evaluate neural heads & extract student embeddings across Pawpularity, PetOptics-Q100, and PetFinder dev Photos 1-3!
    p_all_nn, a_all_nn, U_paw_1s, U_paw_2t = predict_2tta(model, imgs_paw, mt, st)
    m_nn_te = eval_split(y_paw[te_sl], y_meta[te_sl], p_all_nn[te_sl], a_all_nn[te_sl])
    print(f"\n>>> NOISY-STUDENT NEURAL HEADS (2-TTA, best VAL ep={best_ep}): TEST RMSE={m_nn_te['rmse']:.4f} | Sp={m_nn_te['spearman']:.4f} | mean7AP={m_nn_te['mean_7tip_ap']:.4f}", flush=True)

    # Extract PetOptics-Q100 embeddings (8,742)
    po_imgs = np.load(ALL4 / "lever2_petoptics_quality/petoptics_224_u8.npy", mmap_mode="r")
    po_U = np.zeros((len(po_imgs), 768), dtype=np.float32)
    enc = model.backbone.eval()
    with torch.no_grad():
        for s in range(0, len(po_imgs), 64):
            e = min(s + 64, len(po_imgs))
            x = torch.from_numpy(np.array(po_imgs[s:e])).to(DEVICE).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mt) / st
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                po_U[s:e] = F.normalize(enc(x).float(), dim=-1).cpu().numpy()

    # Extract PetFinder.my dev Photos 1, 2, 3 embeddings (0% holdout!)
    rows = development_rows()
    pet_ids = rows["PetID"].astype(str).tolist()
    def dec224(p: Path):
        with Image.open(p) as im:
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)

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
        ad_embs[pnum] = l2n(E)
        ad_has[pnum] = np.isin(np.arange(len(rows)), vidx)
        print(f"  Extracted PetFinder dev photo-{pnum} ({len(paths):,} imgs)", flush=True)

    U_ad_p1 = ad_embs[1]
    U_ad_p13 = l2n(ad_embs[1] * ad_has[1][:, None] + ad_embs[2] * ad_has[2][:, None] + ad_embs[3] * ad_has[3][:, None])
    gal_cos_12 = np.where(ad_has[1] & ad_has[2], np.sum(ad_embs[1] * ad_embs[2], axis=1), 1.0).astype(np.float32)

    np.savez(
        DEST / "student_ns_caches.npz",
        p_all_nn=p_all_nn, a_all_nn=a_all_nn,
        U_paw_1s=U_paw_1s, U_paw_2t=U_paw_2t,
        po_U=po_U,
        U_ad_p1=U_ad_p1, U_ad_p13=U_ad_p13, gal_cos_12=gal_cos_12,
    )

    # 5. Export browser INT8 ONNX (`pe_unified_ns_int8.onnx`) + verify FP32-vs-INT8 cosine parity!
    print("\nExporting Noisy-Student PE-Core backbone to browser INT8 ONNX...", flush=True)
    bb_cpu = model.backbone.cpu().eval()
    full_onnx = DEST / "pe_unified_ns_fp32.onnx"
    int8_onnx = DEST / "pe_unified_ns_int8.onnx"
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
            pix = imgs_paw[n_tr + n_va + i][None].astype(np.float32)
            f_q = sess.run(None, {"pixels": pix})[0][0]
            f_fp = Browser(bb_cpu, *HALF)(torch.from_numpy(pix)).numpy()[0]
            cos_list.append(float(np.dot(f_q, f_fp) / (np.linalg.norm(f_q) * np.linalg.norm(f_fp) + 1e-8)))
    mean_cos = float(np.mean(cos_list))
    print(f"Exported {int8_onnx.name}: {sz_mb:.2f} MB | FP32-vs-INT8 cosine parity (32 test imgs) = {mean_cos:.6f}", flush=True)

    rep = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "license": "100% Apache-2.0 (PE-Core-B-16 Noisy-Student distilled on Pawpularity train + deduplicated PetFinder dev Photo-1s)",
        "n_labeled_train": n_tr,
        "n_clean_unlabeled_dev_p1": n_unl,
        "unl_weight": unl_weight,
        "best_epoch_by_val": best_ep,
        "onnx_mb": round(sz_mb, 2),
        "fp32_vs_int8_cos_32": round(mean_cos, 6),
        "neural_heads_2tta_test": m_nn_te,
        "history": history,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (DEST / "step2_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"DONE in {rep['elapsed_s']}s -> {DEST / 'step2_report.json'}", flush=True)


if __name__ == "__main__":
    main()
