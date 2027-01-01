"""Step 2 (Pawpularity 16.x Gold Push): 4-View TTA High-Resolution Embedding Extraction
for Apache-2.0 SigLIP2-SO400M-patch14-384 (384x384, 1152d) and PE-Core-L-14-336 (336x336, 1024d),
plus 5-Fold Full-Data (n=8,446) Stratified RBF-SVR + Ridge + Meta-Stacker.

Strictly zero-leak protocol:
  - Test set: EXACT untouched n=1,466 test_ids from verified_photo_tips_v2 (NEVER touched during CV/tuning)
  - CV pool:  ALL n=8,446 (train + val) stratified into 5 folds by Pawpularity deciles + y==100 stratum
  - Every SVR / Ridge / scaler / blend weight is fitted strictly on 5-fold OOF inside the 8,446 pool
  - Test predictions = average of all 5 fold models!

Outputs saved under data/review/paw_gold_push/ (app/ untouched).
"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from safetensors.torch import load_file
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from transformers import AutoModel

ROOT = Path("D:/petfinder-ai-fur-good")
PAW_DIR = ROOT / "data/petfinder-pawpularity-score"
PAW_IMG = PAW_DIR / "train"
TIPS_V2 = ROOT / "data/review/verified_photo_tips_v2"
COACH_V1 = ROOT / "data/review/track2_photo_coaching"
UP = ROOT / "data/review/unconstrained_upgrade"
DEST = ROOT / "data/review/paw_gold_push"
DEST.mkdir(parents=True, exist_ok=True)


def l2n(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def load_siglip2_so400m_384(device="cuda"):
    m = AutoModel.from_pretrained("google/siglip2-so400m-patch14-384", local_files_only=True)
    vm = m.vision_model.to(device).eval()
    del m
    return vm, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), 384


def load_pecore_l14_336(device="cuda"):
    sf = hf_hub_download("timm/PE-Core-L-14-336", "open_clip_model.safetensors", local_files_only=True)
    state = load_file(sf)
    state = {k.removeprefix("visual.trunk."): v for k, v in state.items() if k.startswith("visual.")}
    model = timm.create_model("vit_pe_core_large_patch14_336", pretrained=False, num_classes=0)
    from timm.models.eva import checkpoint_filter_fn
    state = checkpoint_filter_fn(state, model)
    model.load_state_dict({k: v for k, v in state.items() if not k.startswith("head.")})
    return model.to(device).eval(), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), 336


def make_3views(path: Path, sz: int):
    """Returns 3 uint8 RGB arrays: (squashed_full, aspect_letterbox_pad, central_88pct_crop).
    View 4 (hflip of full) is done free on GPU!"""
    with Image.open(path) as src:
        rgb = ImageOps.exif_transpose(src).convert("RGB")
        w, h = rgb.size
        v_full = np.asarray(rgb.resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.uint8)
        # Aspect-preserving letterbox on neutral gray (128,128,128)
        sc = sz / max(w, h)
        nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
        rsz = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
        pad = Image.new("RGB", (sz, sz), (128, 128, 128))
        pad.paste(rsz, ((sz - nw) // 2, (sz - nh) // 2))
        v_pad = np.asarray(pad, dtype=np.uint8)
        # Central 88% portrait crop
        cw, ch = max(8, int(round(w * 0.88))), max(8, int(round(h * 0.88)))
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        v_crop = np.asarray(rgb.crop((x0, y0, x0 + cw, y0 + ch)).resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.uint8)
    return v_full, v_pad, v_crop


@torch.no_grad()
def extract_4tta(tag: str, loader_fn, paths: list[Path], is_hf_siglip=False, bs=24):
    cache = DEST / f"{tag}_4tta.npz"
    if cache.exists():
        z = np.load(cache)
        print(f"[cached] {cache.name} {z['emb_4tta'].shape}", flush=True)
        return z["emb_4tta"], z["emb_full"], z["emb_pad"], z["emb_crop"]

    t0 = time.time()
    device = "cuda"
    model, mv, sv, sz = loader_fn(device)
    mt = torch.tensor(mv, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    st = torch.tensor(sv, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    # Probe dim
    dummy = torch.zeros(1, 3, sz, sz, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out0 = model(pixel_values=dummy).pooler_output if is_hf_siglip else model(dummy)
    dim = int(out0.shape[-1])
    n = len(paths)
    e_full = np.zeros((n, dim), dtype=np.float32)
    e_pad = np.zeros((n, dim), dtype=np.float32)
    e_crop = np.zeros((n, dim), dtype=np.float32)
    e_4tta = np.zeros((n, dim), dtype=np.float32)

    print(f"Extracting {tag} ({sz}x{sz}, {dim}d, 4-view TTA) for {n:,} images on RTX 5050...", flush=True)

    def fwd(u8_batch):
        x = torch.from_numpy(u8_batch).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        x = (x - mt) / st
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            feat = model(pixel_values=x).pooler_output if is_hf_siglip else model(x)
        return F.normalize(feat.float(), dim=-1)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for s in range(0, n, bs):
            e = min(s + bs, n)
            views = list(pool.map(lambda p: make_3views(p, sz), paths[s:e]))
            b_full = np.stack([v[0] for v in views], axis=0)
            b_pad = np.stack([v[1] for v in views], axis=0)
            b_crop = np.stack([v[2] for v in views], axis=0)
            b_flip = b_full[:, :, ::-1, :].copy()

            f1 = fwd(b_full)
            f2 = fwd(b_flip)
            f3 = fwd(b_pad)
            f4 = fwd(b_crop)
            f_avg = F.normalize(0.30 * f1 + 0.30 * f2 + 0.25 * f3 + 0.15 * f4, dim=-1)

            e_full[s:e] = f1.cpu().numpy()
            e_pad[s:e] = f3.cpu().numpy()
            e_crop[s:e] = f4.cpu().numpy()
            e_4tta[s:e] = f_avg.cpu().numpy()

            if (e % 2000 < bs) or (e == n):
                el = time.time() - t0
                print(f"  {tag}: {e:,}/{n:,} ({el:.0f}s, {e/max(el,1e-3):.1f} img/s)", flush=True)

    del model
    torch.cuda.empty_cache()
    np.savez_compressed(cache, emb_4tta=e_4tta, emb_full=e_full, emb_pad=e_pad, emb_crop=e_crop)
    print(f"Saved {cache.name} in {time.time()-t0:.1f}s", flush=True)
    return e_4tta, e_full, e_pad, e_crop


def eval_paw(yt, yp):
    yp = np.clip(yp, 1.0, 100.0)
    return {
        "rmse": round(float(root_mean_squared_error(yt, yp)), 4),
        "mae": round(float(mean_absolute_error(yt, yp)), 4),
        "r2": round(float(r2_score(yt, yp)), 4),
        "spearman": round(float(spearmanr(yt, yp).statistic), 4),
        "pearson": round(float(pearsonr(yt, yp).statistic), 4),
    }


def run_5fold_svr_and_ridge(tag, X_trva, y_trva, X_te, folds, svr_cs=(12.0, 20.0, 32.0)):
    """Strictly 5-fold CV inside 8,446 pool -> OOF & averaged 5-fold test predictions."""
    n_cv, n_te = len(y_trva), len(X_te)
    # 1. 5-fold Ridge
    oof_r = np.zeros(n_cv, dtype=np.float64)
    te_r = np.zeros(n_te, dtype=np.float64)
    alphas = np.logspace(0, 5, 25)
    for f in range(5):
        tr, va = folds != f, folds == f
        sc = StandardScaler().fit(X_trva[tr])
        m = RidgeCV(alphas=alphas).fit(sc.transform(X_trva[tr]), y_trva[tr])
        oof_r[va] = np.clip(m.predict(sc.transform(X_trva[va])), 1.0, 100.0)
        te_r += np.clip(m.predict(sc.transform(X_te)), 1.0, 100.0) / 5.0

    # 2. 5-fold RBF-SVR (select C strictly by 5-fold OOF RMSE!)
    best_c, best_rmse, best_oof_s, best_te_s = None, 999.0, None, None
    for c in svr_cs:
        oof_s = np.zeros(n_cv, dtype=np.float64)
        te_s = np.zeros(n_te, dtype=np.float64)
        for f in range(5):
            tr, va = folds != f, folds == f
            sc = StandardScaler().fit(X_trva[tr])
            m = SVR(kernel="rbf", C=c, epsilon=0.5, cache_size=1000).fit(sc.transform(X_trva[tr]), y_trva[tr])
            oof_s[va] = np.clip(m.predict(sc.transform(X_trva[va])), 1.0, 100.0)
            te_s += np.clip(m.predict(sc.transform(X_te)), 1.0, 100.0) / 5.0
        r = float(root_mean_squared_error(y_trva, oof_s))
        if r < best_rmse:
            best_rmse, best_c, best_oof_s, best_te_s = r, c, oof_s, te_s

    print(
        f"  [{tag:30s}] 5-fold OOF Ridge={root_mean_squared_error(y_trva, oof_r):.4f} | "
        f"SVR(C={best_c:g})={best_rmse:.4f}",
        flush=True,
    )
    return oof_r, te_r, best_oof_s, best_te_s, best_c


def main():
    t0 = time.time()
    paw = pd.read_csv(PAW_DIR / "train.csv")
    val_npz = np.load(TIPS_V2 / "val_predictions.npz", allow_pickle=True)
    test_npz = np.load(TIPS_V2 / "test_predictions.npz", allow_pickle=True)
    val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    paw_idx = paw.set_index("Id")
    train_ids = [pid for pid in paw_idx.index if pid not in set(val_ids) and pid not in set(test_ids)]
    all_ids = train_ids + val_ids + test_ids
    n_cv = len(train_ids) + len(val_ids)
    cv_sl, te_sl = slice(0, n_cv), slice(n_cv, len(all_ids))
    paths = [PAW_IMG / f"{pid}.jpg" for pid in all_ids]
    y = paw_idx.loc[all_ids, "Pawpularity"].to_numpy(dtype=np.float64)
    y_cv, y_te = y[cv_sl], y[te_sl]

    # Build & save shared 5-fold stratified split on 8,446 CV pool (deciles + y==100 stratum!)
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
    print(f"Shared 5-fold CV pool: n_cv={n_cv:,}, untouched test={len(test_ids):,}", flush=True)

    # 1. Extract 4-view TTA Apache-2.0 High-Res Large backbones!
    sig400_4, sig400_f, sig400_p, sig400_c = extract_4tta("siglip2_so400m_384", load_siglip2_so400m_384, paths, is_hf_siglip=True, bs=16)
    pel_4, pel_f, pel_p, pel_c = extract_4tta("pecore_l14_336", load_pecore_l14_336, paths, is_hf_siglip=False, bs=24)

    # Load existing 224 base Apache-2.0 embeddings + 3x3 native sharpness
    peb = l2n(np.load(COACH_V1 / "paw_pecore_gpu_cache.npz")["emb_full"].astype(np.float32))
    sigb = l2n(np.load(UP / "frozen_siglip_paw_224.npz")["emb"].astype(np.float32))
    nat = np.load(UP / "paw_native_3x3_features.npz")["X"].astype(np.float32)

    # 2. Run 5-fold RBF-SVR + Ridge across all high-res Apache-2.0 representations
    print("\n=== 5-FOLD FULL-DATA (8,446) RBF-SVR & RIDGE BENCHMARK ===", flush=True)
    X_sig400 = np.hstack([sig400_4, sig400_p - sig400_f, sig400_c - sig400_f])
    X_pel = np.hstack([pel_4, pel_p - pel_f, pel_c - pel_f])
    X_large_both = np.hstack([sig400_4, pel_4, nat])
    X_all4 = np.hstack([sig400_4, pel_4, peb, sigb, nat])

    oof_dict, te_dict = {}, {}
    for tag, X in [
        ("siglip2_so400m_384_4tta", sig400_4),
        ("siglip2_so400m_384_multiview", X_sig400),
        ("pecore_l14_336_4tta", pel_4),
        ("pecore_l14_336_multiview", X_pel),
        ("large_both_384_336_nat", X_large_both),
        ("all4_apache2_backbones_nat", X_all4),
    ]:
        or_, tr_, os_, ts_, bc = run_5fold_svr_and_ridge(tag, X[cv_sl], y_cv, X[te_sl], folds)
        oof_dict[f"{tag}_ridge"] = or_
        te_dict[f"{tag}_ridge"] = tr_
        oof_dict[f"{tag}_svr"] = os_
        te_dict[f"{tag}_svr"] = ts_

    # 3. SLSQP optimal non-negative blend fitted strictly on 5-fold OOF (8,446)!
    names = list(oof_dict.keys())
    O = np.column_stack([oof_dict[k] for k in names])
    T = np.column_stack([te_dict[k] for k in names])
    res = minimize(
        lambda w: root_mean_squared_error(y_cv, O @ (np.maximum(w, 0) / (np.maximum(w, 0).sum() + 1e-12))),
        np.ones(len(names)) / len(names), bounds=[(0, 1)] * len(names), method="SLSQP",
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w_opt = np.maximum(res.x, 0)
    w_opt /= w_opt.sum()
    oof_ens = O @ w_opt
    te_ens = T @ w_opt

    print("\n=== UNTOUCHED TEST SCORECARD (n=1,466) — 100% APACHE-2.0 HIGH-RES 4-TTA + 5-FOLD RBF-SVR ===", flush=True)
    summary = {}
    for k in names:
        ev_cv = round(float(root_mean_squared_error(y_cv, oof_dict[k])), 4)
        ev_te = eval_paw(y_te, te_dict[k])
        summary[k] = {"oof_5fold_rmse": ev_cv, "test": ev_te}
        print(f"  {k:36s}: 5f_OOF={ev_cv:.4f} | TEST RMSE={ev_te['rmse']:.4f} | Sp={ev_te['spearman']:.4f} | R2={ev_te['r2']:.4f}", flush=True)

    ev_ens_cv = round(float(root_mean_squared_error(y_cv, oof_ens)), 4)
    ev_ens_te = eval_paw(y_te, te_ens)
    summary["apache2_highres_svr_ridge_ensemble"] = {"oof_5fold_rmse": ev_ens_cv, "test": ev_ens_te}
    print(f"\n>>> HIGH-RES APACHE-2.0 ENSEMBLE: 5f_OOF={ev_ens_cv:.4f} | UNTOUCHED TEST RMSE={ev_ens_te['rmse']:.4f} | MAE={ev_ens_te['mae']:.3f} | Sp={ev_ens_te['spearman']:.4f} | Pr={ev_ens_te['pearson']:.4f} | R2={ev_ens_te['r2']:.4f}", flush=True)
    print("    OOF weights:", {k: round(float(v), 4) for k, v in zip(names, w_opt) if v > 0.005}, flush=True)

    np.savez_compressed(DEST / "highres_svr_ridge_oofs.npz", folds=folds, y_cv=y_cv, y_te=y_te, **{f"oof_{k}": oof_dict[k] for k in names}, **{f"te_{k}": te_dict[k] for k in names}, oof_ens=oof_ens, te_ens=te_ens)
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "license": "100% Apache-2.0 (SigLIP2-SO400M-384 + PE-Core-L-14-336 + SigLIP2-B-224 + PE-Core-B-224)",
        "n_cv_5fold": n_cv,
        "n_test_untouched": len(test_ids),
        "oof_weights": {k: round(float(v), 4) for k, v in zip(names, w_opt)},
        "results": summary,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (DEST / "highres_svr_report.json").write_text(json.dumps(out, indent=2))
    print(f"DONE in {out['elapsed_s']}s -> {DEST / 'highres_svr_report.json'}", flush=True)


if __name__ == "__main__":
    main()
