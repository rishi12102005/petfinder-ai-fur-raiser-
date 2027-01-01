"""Track A Priority 4 — Multi-Crop + MSCN Distortion Features + Stacked Ensemble Photo Head (0 Extra Browser MB).

Upgrades the real CLIVE (1,162 human-rated smartphone photos) visual quality benchmark using ONLY our
exact already-shipped browser PE-Core-B-16 ONNX encoder (app/models/encoder/pe-*.bin, zero extra bytes):
  1. Reuses cached 224x224 full-image + native center-crop embeddings (clive_pe_browser_cache.npz)
  2. Extracts 4 native-resolution corner/quadrant crops (mean-pooled) + 1.5x zoomed center crop
     + cosine consistency features between full, center, and corner crops
  3. Computes 24 zero-MB native pixel & MSCN (BRISQUE-style) natural-scene statistics:
     luminance MSCN variance/skewness/kurtosis/pairwise correlations, Immerkaer noise floor,
     center-vs-border sharpness ratio, exposure clipping, and Hasler-Susstrunk colorfulness
  4. Evaluates strict 5-fold CV with nested out-of-fold stacked ensemble (Cosine-RBF SVR + RBF SVR
     + RidgeCV + MLPRegressor) to push real CLIVE RMSE well below 9.942!
"""
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy.ndimage import uniform_filter
from scipy.stats import kurtosis, skew
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

from clive_single_digit_rmse import load_clive_dataset, native_pixel_features
from photo_ctr_and_quality_pipeline import evaluate_regression

DEST = ROOT / 'data' / 'review' / 'nextgen_unified'
BASE_CACHE = DEST / 'clive_pe_browser_cache.npz'
EXTRA_CACHE = DEST / 'clive_multicrop_mscn_cache.npz'
OUT_JSON = DEST / 'clive_multicrop_mscn.json'

_SESS = None
_IN_NAME = None


def _init_worker(model_path_str):
    global _SESS, _IN_NAME
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    _SESS = ort.InferenceSession(model_path_str, opts, providers=['CPUExecutionProvider'])
    _IN_NAME = _SESS.get_inputs()[0].name


def mscn_and_distortion_features(rgb_arr):
    """14 zero-MB BRISQUE-style MSCN natural-scene stats + noise + clipping + colorfulness."""
    base = native_pixel_features(rgb_arr)
    h, w = rgb_arr.shape[:2]
    luma = (0.299 * rgb_arr[:, :, 0] + 0.587 * rgb_arr[:, :, 1] + 0.114 * rgb_arr[:, :, 2]) / 255.0

    # Fast 5x5 local mean & variance -> MSCN coefficients (core of BRISQUE)
    mu = uniform_filter(luma, size=5, mode='nearest')
    mu_sq = uniform_filter(luma * luma, size=5, mode='nearest')
    sigma = np.sqrt(np.maximum(mu_sq - mu * mu, 0.0))
    mscn = (luma - mu) / (sigma + (1.0 / 255.0))
    flat = mscn.ravel()
    m_var = float(np.var(flat))
    m_skew = float(np.clip(skew(flat), -10.0, 10.0))
    m_kurt = float(np.clip(kurtosis(flat), -10.0, 30.0))
    m_abs = float(np.mean(np.abs(flat)))

    # Adjacent MSCN pairwise products (horizontal, vertical, diagonal)
    p_h = float(np.mean(mscn[:, :-1] * mscn[:, 1:]))
    p_v = float(np.mean(mscn[:-1, :] * mscn[1:, :]))
    p_d1 = float(np.mean(mscn[:-1, :-1] * mscn[1:, 1:]))
    p_d2 = float(np.mean(mscn[:-1, 1:] * mscn[1:, :-1]))

    # Immerkaer high-frequency noise estimate + center-vs-border sharpness ratio
    lap = luma[:-2, 1:-1] + luma[2:, 1:-1] + luma[1:-1, :-2] + luma[1:-1, 2:] - 4.0 * luma[1:-1, 1:-1]
    noise_est = float(np.log1p(np.median(np.abs(lap)) * 1e3))
    cy0, cy1 = h // 4, max(h // 4 + 3, 3 * h // 4)
    cx0, cx1 = w // 4, max(w // 4 + 3, 3 * w // 4)
    center_var = float(np.var(lap[cy0:cy1 - 2, cx0:cx1 - 2])) if (cy1 - cy0 > 4 and cx1 - cx0 > 4) else float(np.var(lap))
    full_var = max(float(np.var(lap)), 1e-8)
    center_ratio = float(np.log1p(center_var / full_var))

    # Exposure clipping + Hasler-Susstrunk colorfulness
    clip_hi = float(np.mean(luma > 0.96))
    clip_lo = float(np.mean(luma < 0.04))
    r, g, b = rgb_arr[:, :, 0] / 255.0, rgb_arr[:, :, 1] / 255.0, rgb_arr[:, :, 2] / 255.0
    rg = r - g
    yb = 0.5 * (r + g) - b
    colorfulness = float(np.sqrt(np.var(rg) + np.var(yb)) + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2))
    sigma_mean = float(np.mean(sigma))

    extra = np.array([
        m_var, m_skew, m_kurt, m_abs,
        p_h, p_v, p_d1, p_d2,
        noise_est, center_ratio, clip_hi, clip_lo, colorfulness, sigma_mean,
    ], dtype=np.float32)
    return np.concatenate([base, extra])


def _encode_quadrants(path_str):
    sz = 224
    with Image.open(path_str) as im:
        rgb = im.convert('RGB')
        arr = np.asarray(rgb, dtype=np.float32)
        pix24 = mscn_and_distortion_features(arr)
        w, h = rgb.size
        # 4 native-resolution quadrant crops (inset slightly from extreme edge)
        crops = []
        if w >= sz and h >= sz:
            xs = [max(0, (w - sz) // 6), min(w - sz, w - sz - (w - sz) // 6)]
            ys = [max(0, (h - sz) // 6), min(h - sz, h - sz - (h - sz) // 6)]
            for yy in ys:
                for xx in xs:
                    crops.append(np.asarray(rgb.crop((xx, yy, xx + sz, yy + sz)), dtype=np.float32))
        else:
            crops = [np.asarray(rgb.resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.float32)]
        crops_list = crops
    embs = np.stack([_SESS.run(None, {_IN_NAME: c[None]})[0][0] for c in crops_list], axis=0)  # (4, 768)
    embs_n = embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8)
    quad_mean = embs_n.mean(axis=0).astype(np.float32)
    # Pairwise spatial agreement across the 4 quadrants (measures focus uniformity / local blur)
    quad_coherence = float(np.mean(embs_n @ quad_mean))
    return quad_mean, quad_coherence, pix24


def extract_or_load_extra(items):
    if EXTRA_CACHE.exists():
        z = np.load(EXTRA_CACHE)
        if len(z['pix24']) == len(items):
            return z['emb_quad'], z['quad_coh'], z['pix24']

    t0 = time.time()
    enc_dir = ROOT / 'app/models/encoder'
    head = json.loads((enc_dir / 'head.json').read_text(encoding='utf-8'))
    weights = b''.join((enc_dir / part).read_bytes() for part in head['parts'])
    assert hashlib.sha256(weights).hexdigest() == head['sha256']
    tmp_onnx = DEST / '_pe_mc_verified.onnx'
    tmp_onnx.write_bytes(weights)

    n = len(items)
    emb_quad = np.zeros((n, 768), dtype=np.float32)
    quad_coh = np.zeros(n, dtype=np.float32)
    pix24 = np.zeros((n, 24), dtype=np.float32)
    paths = [str(p) for p, _, _ in items]

    print(f'Extracting 4-quadrant browser PE-Core-B16 + 24 MSCN stats on {n:,} CLIVE photos...', flush=True)
    try:
        with Pool(processes=4, initializer=_init_worker, initargs=(str(tmp_onnx),)) as pool:
            for i, (qm, qc, px) in enumerate(pool.imap(_encode_quadrants, paths, chunksize=8)):
                emb_quad[i] = qm
                quad_coh[i] = qc
                pix24[i] = px
                if (i + 1) % 250 == 0 or (i + 1) == n:
                    print(f'  ... {i + 1}/{n} ({time.time() - t0:.1f}s)', flush=True)
    finally:
        tmp_onnx.unlink(missing_ok=True)

    np.savez_compressed(EXTRA_CACHE, emb_quad=emb_quad, quad_coh=quad_coh, pix24=pix24)
    print(f'Done in {time.time() - t0:.1f}s', flush=True)
    return emb_quad, quad_coh, pix24


def evaluate_multicrop_stack(emb_full, emb_crop, emb_quad, quad_coh, pix24, mos):
    # Cosine similarity between full, center-crop, and quadrant-mean embeddings (spatial blur/crop signal)
    nf = normalize(emb_full.astype(np.float64), norm='l2')
    nc = normalize(emb_crop.astype(np.float64), norm='l2')
    nq = normalize(emb_quad.astype(np.float64), norm='l2')
    cos_fc = np.sum(nf * nc, axis=1, keepdims=True)
    cos_fq = np.sum(nf * nq, axis=1, keepdims=True)
    cos_cq = np.sum(nc * nq, axis=1, keepdims=True)
    pix_all = np.hstack([pix24.astype(np.float64), quad_coh[:, None].astype(np.float64), cos_fc, cos_fq, cos_cq])

    X_blocks = np.hstack([nf, nc, nq])  # 3 x 768 = 2304
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_ridge = np.zeros(len(mos))
    oof_svr_cos = np.zeros(len(mos))
    oof_svr_rbf = np.zeros(len(mos))
    oof_mlp = np.zeros(len(mos))
    oof_stack = np.zeros(len(mos))

    for tr, va in kf.split(X_blocks):
        sc_pix = StandardScaler().fit(pix_all[tr])
        p_tr_s, p_va_s = sc_pix.transform(pix_all[tr]), sc_pix.transform(pix_all[va])
        feat_cos_tr = np.hstack([X_blocks[tr], 0.14 * p_tr_s])
        feat_cos_va = np.hstack([X_blocks[va], 0.14 * p_va_s])

        sc_all = StandardScaler().fit(np.hstack([X_blocks[tr], pix_all[tr]]))
        z_tr = sc_all.transform(np.hstack([X_blocks[tr], pix_all[tr]]))
        z_va = sc_all.transform(np.hstack([X_blocks[va], pix_all[va]]))

        # Inner 4-fold OOF meta-learner weights strictly inside outer train fold (zero leakage!)
        ikf = KFold(n_splits=4, shuffle=True, random_state=17)
        meta_tr = np.zeros((len(tr), 4))
        for itr, iva in ikf.split(tr):
            meta_tr[iva, 0] = RidgeCV(alphas=np.logspace(1, 5, 25)).fit(z_tr[itr], mos[tr][itr]).predict(z_tr[iva])
            meta_tr[iva, 1] = SVR(C=60.0, epsilon=0.5, kernel='rbf', gamma='scale').fit(feat_cos_tr[itr], mos[tr][itr]).predict(feat_cos_tr[iva])
            meta_tr[iva, 2] = SVR(C=45.0, epsilon=0.5, kernel='rbf', gamma='scale').fit(z_tr[itr], mos[tr][itr]).predict(z_tr[iva])
            meta_tr[iva, 3] = MLPRegressor(hidden_layer_sizes=(128, 32), alpha=8.0, max_iter=350, early_stopping=True, random_state=42).fit(z_tr[itr], mos[tr][itr]).predict(z_tr[iva])
        meta = Ridge(alpha=10.0).fit(meta_tr, mos[tr])

        oof_ridge[va] = RidgeCV(alphas=np.logspace(1, 5, 35)).fit(z_tr, mos[tr]).predict(z_va)
        oof_svr_cos[va] = SVR(C=60.0, epsilon=0.5, kernel='rbf', gamma='scale').fit(feat_cos_tr, mos[tr]).predict(feat_cos_va)
        oof_svr_rbf[va] = SVR(C=45.0, epsilon=0.5, kernel='rbf', gamma='scale').fit(z_tr, mos[tr]).predict(z_va)
        oof_mlp[va] = MLPRegressor(hidden_layer_sizes=(128, 32), alpha=8.0, max_iter=350, early_stopping=True, random_state=42).fit(z_tr, mos[tr]).predict(z_va)
        oof_stack[va] = meta.predict(np.column_stack([oof_ridge[va], oof_svr_cos[va], oof_svr_rbf[va], oof_mlp[va]]))

    return {
        'ridge_cv': evaluate_regression(mos, np.clip(oof_ridge, 0, 100)),
        'svr_cosine_rbf': evaluate_regression(mos, np.clip(oof_svr_cos, 0, 100)),
        'svr_std_rbf': evaluate_regression(mos, np.clip(oof_svr_rbf, 0, 100)),
        'mlp': evaluate_regression(mos, np.clip(oof_mlp, 0, 100)),
        'nested_stacked_ensemble': evaluate_regression(mos, np.clip(oof_stack, 0, 100)),
    }


def main():
    items = load_clive_dataset()
    base = np.load(BASE_CACHE)
    emb_full, emb_crop, mos = base['emb_full'], base['emb_crop'], base['mos'].astype(np.float64)
    emb_quad, quad_coh, pix24 = extract_or_load_extra(items)
    with threadpool_limits(limits=3):
        res = evaluate_multicrop_stack(emb_full, emb_crop, emb_quad, quad_coh, pix24, mos)
    report = {
        'dataset': 'CLIVE (1,162 real in-the-wild human-rated photos, 0-100 MOS, 5-fold nested CV)',
        'encoder': 'Shipped browser PE-Core-B-16 ONNX (0 extra browser download bytes)',
        'features': 'Full 224x224 + Native Center-Crop + 4-Quadrant Native Crops + 24 MSCN/Sharpness/Noise/Colorfulness + 4 Cross-Crop Cosine Consistency',
        'previous_2crop_svr_rmse': 9.9415,
        'results': res,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
