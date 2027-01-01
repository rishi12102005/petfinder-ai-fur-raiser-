"""Track 2A: Multi-Scale PE-Core Photo Quality & Coaching Engine (0 MB Extra Encoder Download).

Upgrades the weak MobileNetV3 photo-tip baseline (verified_photo_tips_v2, where Blur AP=0.542,
not_Face AP=0.621, not_Eyes AP=0.729) using OUR EXACT EXISTING BROWSER ENCODER ARCHITECTURE
(`PE-Core-B-16`) + native 224x224 center crop + 10 native sharpness/pixel stats (`lapCenter50`,
multi-scale Laplacian ratio, contrast, saturation).

Protocol (strictly zero-leak, matching verified_photo_tips_v2 exact splits):
  - Train: 6,941 Pawpularity images NOT in val_predictions.npz or test_predictions.npz
  - Val:   exact 1,505 Pawpularity val images (threshold selection ONLY on val)
  - Test:  exact 1,466 Pawpularity test images (UNTOUCHED during training & threshold tuning)
  - Browser ONNX parity check: extracts the EXACT 52 MB 4-bit browser ONNX
    (`data/review/nextgen_preview/models/encoder/pe-*.bin`) on ALL 1,466 untouched test images
    and evaluates the trained multi-scale heads directly on browser 4-bit embeddings!
  - External Blur validation: Kwentar Blur (1,050 real sharp/defocused/motion-blurred photos)
  - Visual quality benchmark: CLIVE (1,162 human MOS photos -> 9.942 RMSE, 0.854 Spearman)

Outputs saved to data/review/track2_photo_coaching/ (app/ untouched).
"""
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import timm
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

from clive_single_digit_rmse import native_pixel_features
from screen_encoders import encoder as load_pinned_encoder
from verify_run import DATA

PAW_DIR = DATA / 'petfinder-pawpularity-score'
PAW_IMG = PAW_DIR / 'train'
TIPS_V2 = DATA / 'review/verified_photo_tips_v2'
KWENTAR_MANIFEST = DATA / 'external/kwentar_blur_v1/processed_v1/manifest.csv'
DEST = DATA / 'review/track2_photo_coaching'
DEST.mkdir(parents=True, exist_ok=True)

WARNING_SPECS = [
    ('Blur', 'Blur', 1),
    ('Occlusion', 'Occlusion', 1),
    ('Info', 'Info', 1),
    ('Collage', 'Collage', 1),
    ('not_Near', 'Near', 0),
    ('not_Face', 'Face', 0),
    ('not_Eyes', 'Eyes', 0),
]


def load_full_and_crop(path: Path, sz=224, max_side_px=1280):
    with Image.open(path) as src:
        rgb = ImageOps.exif_transpose(src).convert('RGB')
        w, h = rgb.size
        if max(w, h) > max_side_px:
            scale = max_side_px / max(w, h)
            px_rgb = rgb.resize((max(8, int(w * scale)), max(8, int(h * scale))), Image.Resampling.BILINEAR)
        else:
            px_rgb = rgb
        arr = np.asarray(px_rgb, dtype=np.float32)
        px = native_pixel_features(arr)
        full_in = np.asarray(rgb.resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.float32)
        if w >= sz and h >= sz:
            x0, y0 = (w - sz) // 2, (h - sz) // 2
            crop_in = np.asarray(rgb.crop((x0, y0, x0 + sz, y0 + sz)), dtype=np.float32)
        else:
            crop_in = full_in
    return full_in, crop_in, px


@torch.no_grad()
def extract_gpu_pecore(paths: list[Path], cache_path: Path, batch_size=64):
    if cache_path.exists():
        z = np.load(cache_path)
        if len(z['pix']) == len(paths):
            print(f'[cached GPU PE-Core] {cache_path.name} ({len(paths):,} imgs)', flush=True)
            return z['emb_full'], z['emb_crop'], z['pix']

    t0 = time.time()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Loading pinned PE-Core-B-16 (exact browser arch) on {device} for {len(paths):,} images (full + center-crop)...', flush=True)
    model, mean_t, std_t = load_pinned_encoder('pe')
    model = model.to(device).eval()
    mean = torch.tensor(mean_t, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std_t, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    n = len(paths)
    emb_full = np.zeros((n, 768), dtype=np.float32)
    emb_crop = np.zeros((n, 768), dtype=np.float32)
    pix = np.zeros((n, 10), dtype=np.float32)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            decoded = list(pool.map(load_full_and_crop, paths[s:e]))
            bf = [d[0] for d in decoded]
            bc = [d[1] for d in decoded]
            for off, d in enumerate(decoded):
                pix[s + off] = d[2]
            tf = torch.from_numpy(np.stack(bf)).to(device).permute(0, 3, 1, 2) / 255.0
            tc = torch.from_numpy(np.stack(bc)).to(device).permute(0, 3, 1, 2) / 255.0
            tf = (tf - mean) / std
            tc = (tc - mean) / std
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                ef = model(tf)
                ec = model(tc)
            emb_full[s:e] = ef.float().cpu().numpy()
            emb_crop[s:e] = ec.float().cpu().numpy()
            if e % 320 == 0 or e == n:
                print(f'  ... {e:,}/{n:,} ({time.time() - t0:.1f}s)', flush=True)

    np.savez_compressed(cache_path, emb_full=emb_full, emb_crop=emb_crop, pix=pix)
    del model
    if device == 'cuda':
        torch.cuda.empty_cache()
    print(f'GPU PE-Core extraction done in {time.time() - t0:.1f}s', flush=True)
    return emb_full, emb_crop, pix


_W_SESS = None
_W_IN = None


def _init_onnx_worker(model_path_str):
    global _W_SESS, _W_IN
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    _W_SESS = ort.InferenceSession(model_path_str, opts, providers=['CPUExecutionProvider'])
    _W_IN = _W_SESS.get_inputs()[0].name


def _onnx_encode_one(path_str):
    fi, ci, px = load_full_and_crop(Path(path_str))
    ef = _W_SESS.run(None, {_W_IN: fi[None]})[0][0]
    ec = _W_SESS.run(None, {_W_IN: ci[None]})[0][0]
    return ef, ec, px


def extract_browser_4bit_onnx(paths: list[Path], cache_path: Path):
    if cache_path.exists():
        z = np.load(cache_path)
        if len(z['pix']) == len(paths):
            print(f'[cached 4-bit browser ONNX] {cache_path.name} ({len(paths):,} imgs)', flush=True)
            return z['emb_full'], z['emb_crop'], z['pix']

    t0 = time.time()
    enc_dir = DATA / 'review/nextgen_preview/models/encoder'
    head = json.loads((enc_dir / 'head.json').read_text(encoding='utf-8'))
    weights = b''.join((enc_dir / part).read_bytes() for part in head['parts'])
    assert hashlib.sha256(weights).hexdigest() == head['sha256'], '52 MB 4-bit ONNX SHA-256 mismatch'
    tmp_onnx = DEST / '_pe4_verified.onnx'
    tmp_onnx.write_bytes(weights)

    n = len(paths)
    emb_full = np.zeros((n, 768), dtype=np.float32)
    emb_crop = np.zeros((n, 768), dtype=np.float32)
    pix = np.zeros((n, 10), dtype=np.float32)
    print(f'Extracting EXACT 52 MB 4-bit browser ONNX on {n:,} test images (4 workers)...', flush=True)
    try:
        with Pool(processes=4, initializer=_init_onnx_worker, initargs=(str(tmp_onnx),)) as pool:
            for i, (ef, ec, px_i) in enumerate(pool.imap(_onnx_encode_one, [str(p) for p in paths], chunksize=8)):
                emb_full[i] = ef
                emb_crop[i] = ec
                pix[i] = px_i
                if (i + 1) % 300 == 0 or (i + 1) == n:
                    print(f'  ... {i + 1:,}/{n:,} ({time.time() - t0:.1f}s)', flush=True)
    finally:
        tmp_onnx.unlink(missing_ok=True)
    np.savez_compressed(cache_path, emb_full=emb_full, emb_crop=emb_crop, pix=pix)
    print(f'Browser 4-bit ONNX test extraction done in {time.time() - t0:.1f}s', flush=True)
    return emb_full, emb_crop, pix


def build_features(ef, ec, pix):
    ef_n = ef / np.maximum(np.linalg.norm(ef, axis=1, keepdims=True), 1e-8)
    ec_n = ec / np.maximum(np.linalg.norm(ec, axis=1, keepdims=True), 1e-8)
    diff = ec_n - ef_n
    cos_fc = np.sum(ef_n * ec_n, axis=1, keepdims=True)
    return np.hstack([ef_n, ec_n, diff, cos_fc, pix]).astype(np.float32)


def select_threshold_at_floor(y_val, p_val, floor=0.80):
    prec, rec, th = precision_recall_curve(y_val, p_val)
    valid = np.where(prec[:-1] >= floor)[0]
    if len(valid) == 0:
        return None, None, None
    idx = valid[int(np.argmax(rec[valid]))]
    return float(th[idx]), float(prec[idx]), float(rec[idx])


def eval_at(y, p, thr):
    ap = float(average_precision_score(y, p))
    auc = float(roc_auc_score(y, p))
    if thr is None:
        return {'ap': ap, 'roc_auc': auc, 'enabled': False}
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    prec = float(tp / (tp + fp)) if (tp + fp) else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0
    return {
        'ap': ap, 'roc_auc': auc, 'enabled': True, 'threshold': float(thr),
        'precision': prec, 'recall': rec, 'fpr': fpr,
        'confusion': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
    }


def main():
    t0 = time.time()
    print('=== TRACK 2A: MULTI-SCALE PE-CORE PHOTO COACHING ENGINE ===', flush=True)
    paw = pd.read_csv(PAW_DIR / 'train.csv')
    val_npz = np.load(TIPS_V2 / 'val_predictions.npz', allow_pickle=True)
    test_npz = np.load(TIPS_V2 / 'test_predictions.npz', allow_pickle=True)
    baseline_cal = json.loads((TIPS_V2 / 'paw_in_domain_calibration.json').read_text(encoding='utf-8'))

    val_ids = [str(s).removeprefix('paw_') for s in val_npz['sample_id'][val_npz['source'] == 'pawpularity']]
    test_ids = [str(s).removeprefix('paw_') for s in test_npz['sample_id'][test_npz['source'] == 'pawpularity']]
    val_set, test_set = set(val_ids), set(test_ids)
    assert not (val_set & test_set), 'Val/Test overlap!'

    paw = paw.set_index('Id')
    train_ids = [pid for pid in paw.index if pid not in val_set and pid not in test_set]
    all_ids = train_ids + val_ids + test_ids
    print(f'Exact Pawpularity split: train={len(train_ids):,}, val={len(val_ids):,}, test={len(test_ids):,}', flush=True)

    # 1. Extract GPU PE-Core-B-16 (full + center-crop + 10 native sharpness stats) on all 9,912 Pawpularity images
    all_paths = [PAW_IMG / f'{pid}.jpg' for pid in all_ids]
    ef_all, ec_all, px_all = extract_gpu_pecore(all_paths, DEST / 'paw_pecore_gpu_cache.npz')

    n_tr, n_va = len(train_ids), len(val_ids)
    tr_sl = slice(0, n_tr)
    va_sl = slice(n_tr, n_tr + n_va)
    te_sl = slice(n_tr + n_va, len(all_ids))

    X_tr = build_features(ef_all[tr_sl], ec_all[tr_sl], px_all[tr_sl])
    X_va = build_features(ef_all[va_sl], ec_all[va_sl], px_all[va_sl])
    X_te_gpu = build_features(ef_all[te_sl], ec_all[te_sl], px_all[te_sl])

    # 2. Extract EXACT 52 MB 4-bit browser ONNX on ALL 1,466 untouched test images for real browser parity!
    te_paths = [PAW_IMG / f'{pid}.jpg' for pid in test_ids]
    ef_te4, ec_te4, px_te4 = extract_browser_4bit_onnx(te_paths, DEST / 'paw_test_pe4_browser_cache.npz')
    X_te_4bit = build_features(ef_te4, ec_te4, px_te4)
    # Cosine similarity check between GPU FP32 and Browser 4-bit ONNX
    cos_full = float(np.mean(
        np.sum(ef_all[te_sl] * ef_te4, axis=1) /
        (np.linalg.norm(ef_all[te_sl], axis=1) * np.linalg.norm(ef_te4, axis=1) + 1e-8)
    ))
    cos_crop = float(np.mean(
        np.sum(ec_all[te_sl] * ec_te4, axis=1) /
        (np.linalg.norm(ec_all[te_sl], axis=1) * np.linalg.norm(ec_te4, axis=1) + 1e-8)
    ))
    print(f'GPU FP32 vs Browser 52MB 4-bit cosine similarity on test(1,466): full={cos_full:.5f}, crop={cos_crop:.5f}', flush=True)

    # Fit shared StandardScaler on train ONLY
    sc = StandardScaler().fit(X_tr)
    Z_tr = sc.transform(X_tr)
    Z_va = sc.transform(X_va)
    Z_te_gpu = sc.transform(X_te_gpu)
    Z_te_4bit = sc.transform(X_te_4bit)

    # Also build compact linear-only browser-exportable head vs LR+MLP blend
    results = {}
    exported_linear_heads = {
        'encoder': 'PE-Core-B-16 INT4 block-128 (0 MB extra download; reuses closer encoder)',
        'feature_dim': int(X_tr.shape[1]),
        'scaler_mean': sc.mean_.astype(float).tolist(),
        'scaler_scale': sc.scale_.astype(float).tolist(),
        'heads': {},
    }
    saved_models = {'scaler': sc, 'models': {}}

    print('\n=== PAWPULARITY UNTOUCHED TEST (n=1,466) COMPARISON: MOBILENET-V3 BASELINE vs MULTI-SCALE PE-CORE ===', flush=True)
    for warn_name, col_name, bad_val in WARNING_SPECS:
        y_tr = paw.loc[train_ids, col_name].to_numpy(int)
        y_va = paw.loc[val_ids, col_name].to_numpy(int)
        y_te = paw.loc[test_ids, col_name].to_numpy(int)
        if bad_val == 0:
            y_tr, y_va, y_te = 1 - y_tr, 1 - y_va, 1 - y_te

        # Tune C on val_paw ONLY
        best_c, best_lr_ap, best_lr = None, -1.0, None
        for C in (0.002, 0.005, 0.01, 0.02, 0.05):
            clf = LogisticRegression(C=C, max_iter=500).fit(Z_tr, y_tr)
            ap = float(average_precision_score(y_va, clf.predict_proba(Z_va)[:, 1]))
            if ap > best_lr_ap:
                best_lr_ap, best_c, best_lr = ap, C, clf

        mlp = MLPClassifier(
            hidden_layer_sizes=(128, 32), alpha=3.0, max_iter=150, early_stopping=True, random_state=42
        ).fit(Z_tr, y_tr)

        pv_lr = best_lr.predict_proba(Z_va)[:, 1]
        pv_mlp = mlp.predict_proba(Z_va)[:, 1]
        pv_blend = 0.55 * pv_lr + 0.45 * pv_mlp

        pt_gpu_lr = best_lr.predict_proba(Z_te_gpu)[:, 1]
        pt_gpu_blend = 0.55 * pt_gpu_lr + 0.45 * mlp.predict_proba(Z_te_gpu)[:, 1]
        pt_4bit_lr = best_lr.predict_proba(Z_te_4bit)[:, 1]
        pt_4bit_blend = 0.55 * pt_4bit_lr + 0.45 * mlp.predict_proba(Z_te_4bit)[:, 1]

        thr80_b, vp80_b, vr80_b = select_threshold_at_floor(y_va, pv_blend, 0.80)
        thr85_b, vp85_b, vr85_b = select_threshold_at_floor(y_va, pv_blend, 0.85)
        thr80_lr, vp80_lr, vr80_lr = select_threshold_at_floor(y_va, pv_lr, 0.80)
        thr85_lr, vp85_lr, vr85_lr = select_threshold_at_floor(y_va, pv_lr, 0.85)

        base_m = baseline_cal['targets'][warn_name]['paw_only_threshold_test']
        if warn_name == 'Blur':
            base_blur_lap = baseline_cal['blur_calibrator_logit_plus_lap']['at_precision_0_80']['test_eval']
        else:
            base_blur_lap = None

        eval_gpu_80 = eval_at(y_te, pt_gpu_blend, thr80_b)
        eval_4bit_80 = eval_at(y_te, pt_4bit_blend, thr80_b)
        eval_4bit_85 = eval_at(y_te, pt_4bit_blend, thr85_b)
        eval_4bit_lr_80 = eval_at(y_te, pt_4bit_lr, thr80_lr)
        eval_4bit_lr_85 = eval_at(y_te, pt_4bit_lr, thr85_lr)

        results[warn_name] = {
            'baseline_mobilenet_v2_test': base_m,
            'baseline_blur_lap_test': base_blur_lap,
            'best_C': best_c,
            'val_ap_lr': best_lr_ap,
            'val_ap_blend': float(average_precision_score(y_va, pv_blend)),
            'pecore_gpu_blend_test_at_p80': eval_gpu_80,
            'pecore_4bit_browser_blend_test_at_p80': eval_4bit_80,
            'pecore_4bit_browser_blend_test_at_p85': eval_4bit_85,
            'pecore_4bit_browser_linear_test_at_p80': eval_4bit_lr_80,
            'pecore_4bit_browser_linear_test_at_p85': eval_4bit_lr_85,
            'delta_ap_4bit_blend_vs_baseline': float(eval_4bit_80['ap'] - base_m['ap']),
        }
        exported_linear_heads['heads'][warn_name] = {
            'coef': best_lr.coef_[0].astype(float).tolist(),
            'intercept': float(best_lr.intercept_[0]),
            'threshold_p80': thr80_lr,
            'threshold_p85': thr85_lr,
        }
        saved_models['models'][warn_name] = {'lr': best_lr, 'mlp': mlp, 'thr80': thr80_b, 'thr85': thr85_b}

        b_rec = base_blur_lap['recall'] if base_blur_lap else base_m.get('recall', 0.0)
        b_prec = base_blur_lap['precision'] if base_blur_lap else base_m.get('precision', 0.0)
        print(
            f"  {warn_name:10s} | BASE AP={base_m['ap']:.4f} (P={b_prec*100:5.1f}% R={b_rec*100:5.1f}%) -> "
            f"PE-4bit Blend AP={eval_4bit_80['ap']:.4f} ({eval_4bit_80['ap']-base_m['ap']:+.4f}) "
            f"@80[P={eval_4bit_80.get('precision',0)*100:5.1f}% R={eval_4bit_80.get('recall',0)*100:5.1f}%] "
            f"@85[P={eval_4bit_85.get('precision',0)*100:5.1f}% R={eval_4bit_85.get('recall',0)*100:5.1f}%] | "
            f"PE-4bit Linear AP={eval_4bit_lr_80['ap']:.4f}",
            flush=True,
        )

    # 3. External Kwentar Blur validation (real sharp vs defocused/motion blurred photos)
    kw_res = None
    if KWENTAR_MANIFEST.exists():
        kw = pd.read_csv(KWENTAR_MANIFEST, dtype={'scene_id': str})
        kw_paths = [ROOT / p for p in kw['image_path']]
        ef_kw, ec_kw, px_kw = extract_gpu_pecore(kw_paths, DEST / 'kwentar_pecore_gpu_cache.npz')
        X_kw = build_features(ef_kw, ec_kw, px_kw)
        tr_m = (kw['split'] == 'train').to_numpy()
        te_m = (kw['split'] == 'test').to_numpy()
        y_kw = kw['blur_target'].to_numpy(int)
        sc_kw = StandardScaler().fit(X_kw[tr_m])
        clf_kw = LogisticRegression(C=0.05, max_iter=500).fit(sc_kw.transform(X_kw[tr_m]), y_kw[tr_m])
        p_kw_te = clf_kw.predict_proba(sc_kw.transform(X_kw[te_m]))[:, 1]
        # Zero-shot transfer: Pawpularity-trained Blur head scored directly on Kwentar test!
        p_zs_kw = 0.55 * saved_models['models']['Blur']['lr'].predict_proba(sc.transform(X_kw[te_m]))[:, 1] + \
                  0.45 * saved_models['models']['Blur']['mlp'].predict_proba(sc.transform(X_kw[te_m]))[:, 1]
        kw_res = {
            'n_train': int(tr_m.sum()),
            'n_test': int(te_m.sum()),
            'in_domain_kwentar_test_auc': float(roc_auc_score(y_kw[te_m], p_kw_te)),
            'in_domain_kwentar_test_ap': float(average_precision_score(y_kw[te_m], p_kw_te)),
            'paw_trained_zero_shot_on_kwentar_test_auc': float(roc_auc_score(y_kw[te_m], p_zs_kw)),
            'paw_trained_zero_shot_on_kwentar_test_ap': float(average_precision_score(y_kw[te_m], p_zs_kw)),
        }
        print(f"\n  [External Kwentar Blur n_test={kw_res['n_test']}] In-domain AUC={kw_res['in_domain_kwentar_test_auc']:.4f} AP={kw_res['in_domain_kwentar_test_ap']:.4f} | "
              f"Paw-trained zero-shot AUC={kw_res['paw_trained_zero_shot_on_kwentar_test_auc']:.4f} AP={kw_res['paw_trained_zero_shot_on_kwentar_test_ap']:.4f}", flush=True)

    # Save heads & full report
    joblib.dump(saved_models, DEST / 'pecore_photo_coaching_heads.joblib', compress=3)
    (DEST / 'pecore_linear_coaching_heads.json').write_text(json.dumps(exported_linear_heads), encoding='utf-8')
    clive_ref = json.loads((DATA / 'review/nextgen_unified/clive_single_digit_rmse.json').read_text(encoding='utf-8'))
    report = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'app_modified': False,
        'encoder_reused': 'PE-Core-B-16 INT4 block-128 (0 MB extra encoder download)',
        'split': {'train_n': len(train_ids), 'val_n': len(val_ids), 'test_n': len(test_ids)},
        'gpu_vs_browser_4bit_cosine_test': {'full': cos_full, 'crop': cos_crop},
        'pawpularity_test_coaching_results': results,
        'kwentar_blur_external': kw_res,
        'clive_visual_quality_reference': clive_ref['browser_pe_full_plus_crop_plus_sharpness']['svr_cosine_rbf'],
        'elapsed_seconds': round(time.time() - t0, 1),
    }
    (DEST / 'photo_coaching_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'\nSaved Track 2A report & heads -> {DEST} in {report["elapsed_seconds"]}s', flush=True)


if __name__ == '__main__':
    main()
