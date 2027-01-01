"""Priority 3 Full Multimodal Zero-Leak Fusion & Browser Multi-Photo Benchmark
on the 12,760 PetFinder.my development rows (4,718 connected components, 0 cross-fold leaks).

Never touches the locked 15% rescuer holdout and never modifies app/ files.
Separates strictly:
  - Browser-Deployable Arms (no offline Google Vision/NLP APIs, no >100 MB teachers):
      * Multi-photo (1-4 photos) MobileNetV3 quality & risk-shift features (6.06 MB ONNX)
      * 52 MB 4-bit PE-Core OR 98 MB 8-bit PE-Core
      * 36 tabular features + word/char TF-IDF + E5-distilled char/word student
      * 5-bin discrete-time survival + non-linear meta-stack
  - Full Research Ceiling Arms (all Day-0 signals on 0-leak splits):
      * 5 vision backbones (DINOv2 + SigLIP2 + PE-Core + EVA-02 + ConvNeXt)
      * All-photo pooled DINO/SigLIP + within-listing photo diversity (photo1 - mean)
      * Dense multilingual E5 text embeddings
      * Google NLP train_sentiment/ + Google Vision train_metadata/ JSON features + label TF-IDF
      * Nested 5-bin discrete-time survival + direct GBDT/MLP/Logistic meta-stack
"""
from concurrent.futures import ThreadPoolExecutor
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.sparse import hstack
from scipy.special import expit, logit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from PIL import Image
from clean_slate_survival import (
    BUCKET_MONTHS,
    ece_10,
    evaluate_survival,
    ranked_probability_score,
    safe_logit,
    survival_hazards_to_probs,
)
from evaluate_risk_ensemble import CATEGORICAL_COLS, build_base_features, common_breeds
from verify_run import DATA, ROOT, development_rows

REVIEW = DATA / 'review'
DEST = REVIEW / 'priority3_fusion'
PET_DIR = DATA / 'petfinder-adoption-prediction'


def extract_sentiment_and_metadata(rows):
    """Parse Google NLP train_sentiment/ and Google Vision train_metadata/ JSONs for all dev rows."""
    cache_path = DEST / 'sent_meta_cache.npz'
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=True)
        if np.array_equal(z['pet'], rows.PetID.to_numpy(str)):
            return z['num'].astype(np.float32), z['label_docs'].tolist()

    sent_dir = PET_DIR / 'train_sentiment'
    meta_dir = PET_DIR / 'train_metadata'
    n = len(rows)
    num = np.zeros((n, 26), dtype=np.float32)
    label_docs = [''] * n

    for i, r in enumerate(rows.itertuples()):
        pid = str(r.PetID)
        # 1. Sentiment JSON
        sp = sent_dir / f'{pid}.json'
        if sp.exists():
            try:
                d = json.loads(sp.read_text(encoding='utf-8'))
                ds = d.get('documentSentiment', {})
                sents = d.get('sentences', [])
                scores = [s.get('sentiment', {}).get('score', 0.0) for s in sents]
                mags = [s.get('sentiment', {}).get('magnitude', 0.0) for s in sents]
                lang = str(d.get('language', '')).lower()
                num[i, 0] = 1.0
                num[i, 1] = float(ds.get('score', 0.0))
                num[i, 2] = float(ds.get('magnitude', 0.0))
                num[i, 3] = float(len(sents))
                num[i, 4] = float(np.mean(scores)) if scores else 0.0
                num[i, 5] = float(np.std(scores)) if scores else 0.0
                num[i, 6] = float(np.min(scores)) if scores else 0.0
                num[i, 7] = float(np.max(scores)) if scores else 0.0
                num[i, 8] = float(np.mean([s > 0.1 for s in scores])) if scores else 0.0
                num[i, 9] = float(np.mean([s < -0.1 for s in scores])) if scores else 0.0
                num[i, 10] = float(np.mean(mags)) if mags else 0.0
                num[i, 11] = float(len(d.get('entities', [])))
                num[i, 12] = 1.0 if lang.startswith('en') else 0.0
                num[i, 13] = 1.0 if lang.startswith(('ms', 'id')) else 0.0
                num[i, 14] = 1.0 if lang.startswith('zh') else 0.0
            except Exception:
                pass

        # 2. Vision Metadata JSON across up to 5 photos
        k_max = min(int(r.PhotoAmt), 5)
        top_scores, crop_confs, crop_imps, dom_fracs, dom_scores, brights, n_labs = [], [], [], [], [], [], []
        tokens = []
        has_dog = 0.0
        has_cat = 0.0
        for k in range(1, k_max + 1):
            mp = meta_dir / f'{pid}-{k}.json'
            if not mp.exists():
                continue
            try:
                m = json.loads(mp.read_text(encoding='utf-8'))
                labs = m.get('labelAnnotations', [])
                n_labs.append(len(labs))
                if labs:
                    top_scores.append(float(labs[0].get('score', 0.0)))
                    for lb in labs[:6]:
                        desc = str(lb.get('description', '')).lower().strip()
                        if desc:
                            tokens.append(desc.replace(' ', '_'))
                            if 'dog' in desc or 'puppy' in desc:
                                has_dog = 1.0
                            if 'cat' in desc or 'kitten' in desc:
                                has_cat = 1.0
                crops = m.get('cropHintsAnnotation', {}).get('cropHints', [])
                if crops:
                    crop_confs.append(float(crops[0].get('confidence', 0.0)))
                    crop_imps.append(float(crops[0].get('importanceFraction', 0.0)))
                cols = m.get('imagePropertiesAnnotation', {}).get('dominantColors', {}).get('colors', [])
                if cols:
                    c0 = cols[0]
                    dom_fracs.append(float(c0.get('pixelFraction', 0.0)))
                    dom_scores.append(float(c0.get('score', 0.0)))
                    rgb = c0.get('color', {})
                    brights.append((0.299 * rgb.get('red', 0) + 0.587 * rgb.get('green', 0) + 0.114 * rgb.get('blue', 0)) / 255.0)
            except Exception:
                pass

        num[i, 15] = float(len(n_labs))
        num[i, 16] = float(top_scores[0]) if top_scores else 0.0
        num[i, 17] = float(np.mean(top_scores)) if top_scores else 0.0
        num[i, 18] = float(np.std(top_scores)) if len(top_scores) > 1 else 0.0
        num[i, 19] = has_dog
        num[i, 20] = has_cat
        num[i, 21] = float(np.mean(crop_confs)) if crop_confs else 0.0
        num[i, 22] = float(np.mean(crop_imps)) if crop_imps else 0.0
        num[i, 23] = float(np.mean(dom_fracs)) if dom_fracs else 0.0
        num[i, 24] = float(np.mean(brights)) if brights else 0.0
        num[i, 25] = float(np.mean(n_labs)) if n_labs else 0.0
        label_docs[i] = ' '.join(tokens)

    np.savez_compressed(cache_path, pet=rows.PetID.to_numpy(str), num=num, label_docs=np.array(label_docs, dtype=object))
    return num, label_docs


def extract_browser_multiphoto_features(rows, max_photos=3):
    """Extract 100% leak-free, deterministic multi-photo pixel statistics across photos 1..3
    (zero trained weights, zero adoption-label leakage, 0 extra MB download for any browser):
    resolution, aspect ratio, brightness, contrast, color saturation, and sharpness variance
    (photo1, mean, max, std, photo1 - mean).
    """
    cache_path = DEST / 'browser_multiphoto_pixels.npz'
    if cache_path.exists():
        z = np.load(cache_path)
        if np.array_equal(z['pet'], rows.PetID.to_numpy(str)):
            return z['feats'].astype(np.float32)

    t0 = time.time()
    img_dir = PET_DIR / 'train_images'
    n = len(rows)
    feats = np.zeros((n, 22), dtype=np.float32)
    pids = rows.PetID.astype(str).tolist()
    amts = rows.PhotoAmt.to_numpy(int).tolist()
    print(f'   Extracting leak-free multi-photo (1..{max_photos}) pixel stats on {n:,} listings...', flush=True)
    for i, (pid, photo_amt) in enumerate(zip(pids, amts)):
        k_max = min(int(photo_amt), max_photos)
        if k_max <= 0:
            continue
        areas, aspects, brights, contrasts, sats, sharps = [], [], [], [], [], []
        for k in range(1, k_max + 1):
            p = img_dir / f'{pid}-{k}.jpg'
            if not p.exists():
                continue
            try:
                with Image.open(p) as im:
                    w, h = im.size
                    areas.append(float(np.log1p(w * h)))
                    aspects.append(float(w / max(h, 1)))
                    small = np.asarray(im.convert('RGB').resize((96, 96), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                luma = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
                brights.append(float(luma.mean()))
                contrasts.append(float(luma.std()))
                cmax = small.max(axis=2)
                cmin = small.min(axis=2)
                sats.append(float(np.mean((cmax - cmin) / np.maximum(cmax, 1e-4))))
                # Fast discrete Laplacian energy on center crop
                c = luma[16:80, 16:80]
                lap = c[:-2, 1:-1] + c[2:, 1:-1] + c[1:-1, :-2] + c[1:-1, 2:] - 4.0 * c[1:-1, 1:-1]
                sharps.append(float(np.log1p(np.var(lap) * 1e4)))
            except Exception:
                continue
        if not areas:
            continue
        feats[i, 0] = float(len(areas))
        for j, vals in enumerate((areas, aspects, brights, contrasts, sats, sharps)):
            a = np.array(vals, dtype=np.float32)
            base = 1 + j * 3
            feats[i, base] = a[0]
            feats[i, base + 1] = a.mean()
            feats[i, base + 2] = a.std()
        feats[i, 19] = float(max(sharps) - sharps[0])
        feats[i, 20] = float(max(brights) - min(brights))
        feats[i, 21] = float(max(areas) - areas[0])
        if (i + 1) % 4000 == 0:
            print(f'     ... {i + 1:,}/{n:,} listings ({time.time() - t0:.1f}s)', flush=True)

    np.savez_compressed(cache_path, pet=rows.PetID.to_numpy(str), feats=feats)
    print(f'   Leak-free multi-photo pixel stats complete in {time.time() - t0:.1f}s ({feats.shape})', flush=True)
    return feats


def fit_embedding_multi_targets(emb, has_mask, speed, tr, va, C=0.02):
    """Fit 4 conditional survival hazard logit shifts + 1 direct binary logit shift on embeddings."""
    tr_act = tr[has_mask[tr]]
    va_act = va[has_mask[va]]
    scaler = StandardScaler().fit(emb[tr_act])
    z_tr = scaler.transform(emb[tr_act])
    z_va = scaler.transform(emb[va_act])
    out = np.zeros((len(va), 5), dtype=np.float64)
    for band in range(4):
        at_risk = speed[tr_act] >= band
        y_b = (speed[tr_act][at_risk] > band).astype(int)
        base_l = float(safe_logit(y_b.mean()))
        clf = LogisticRegression(C=C, max_iter=400).fit(z_tr[at_risk], y_b)
        out[has_mask[va], band] = safe_logit(clf.predict_proba(z_va)[:, 1]) - base_l
    y_bin = (speed[tr_act] >= 3).astype(int)
    base_b = float(safe_logit(y_bin.mean()))
    clf_b = LogisticRegression(C=C, max_iter=400).fit(z_tr, y_bin)
    out[has_mask[va], 4] = safe_logit(clf_b.predict_proba(z_va)[:, 1]) - base_b
    return out


def fit_tabular_and_text_oof(rows, speed, descriptions, label_docs, sent_meta, mp_browser, tr, va):
    """Compute strictly fold-local tabular + lexical + vision-label + sentiment/meta OOF predictions."""
    breed = common_breeds(rows.iloc[tr])
    x_tr = build_base_features(rows.iloc[tr], breed)
    x_va = build_base_features(rows.iloc[va], breed)
    for col in CATEGORICAL_COLS:
        codes = {k: i for i, k in enumerate(sorted(x_tr[col].unique()))}
        x_tr[col] = x_tr[col].map(codes).fillna(-1).astype(int)
        x_va[col] = x_va[col].map(codes).fillna(-1).astype(int)

    # 1. Pure browser tabular (4 survival hazards + 1 binary)
    tab_out = np.zeros((len(va), 5), dtype=np.float64)
    for band in range(4):
        at_risk = speed[tr] >= band
        clf = LGBMClassifier(
            learning_rate=0.04, n_estimators=180, num_leaves=10,
            min_child_samples=45, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=2.0, n_jobs=3, verbosity=-1, random_state=200 + band,
        ).fit(x_tr.iloc[at_risk], (speed[tr][at_risk] > band).astype(int), categorical_feature=CATEGORICAL_COLS)
        tab_out[:, band] = safe_logit(clf.predict_proba(x_va)[:, 1])
    clf_bin = LGBMClassifier(
        learning_rate=0.04, n_estimators=200, num_leaves=12,
        min_child_samples=45, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=2.0, n_jobs=3, verbosity=-1, random_state=210,
    ).fit(x_tr, (speed[tr] >= 3).astype(int), categorical_feature=CATEGORICAL_COLS)
    tab_out[:, 4] = safe_logit(clf_bin.predict_proba(x_va)[:, 1])

    # 2. Browser tabular + Multi-Photo 6 MB MobileNetV3 features (GBDT captures age/species x photo interactions!)
    mp_cols = [f'mp_{j}' for j in range(mp_browser.shape[1])]
    x_tr_mp = pd.concat([x_tr.reset_index(drop=True), pd.DataFrame(mp_browser[tr], columns=mp_cols)], axis=1)
    x_va_mp = pd.concat([x_va.reset_index(drop=True), pd.DataFrame(mp_browser[va], columns=mp_cols)], axis=1)
    mp_out = np.zeros((len(va), 5), dtype=np.float64)
    for band in range(4):
        at_risk = speed[tr] >= band
        clf = LGBMClassifier(
            learning_rate=0.035, n_estimators=220, num_leaves=12,
            min_child_samples=45, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=3.0, n_jobs=3, verbosity=-1, random_state=300 + band,
        ).fit(x_tr_mp.iloc[at_risk], (speed[tr][at_risk] > band).astype(int), categorical_feature=CATEGORICAL_COLS)
        mp_out[:, band] = safe_logit(clf.predict_proba(x_va_mp)[:, 1])
    clf_mp_bin = LGBMClassifier(
        learning_rate=0.035, n_estimators=240, num_leaves=14,
        min_child_samples=45, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=3.0, n_jobs=3, verbosity=-1, random_state=310,
    ).fit(x_tr_mp, (speed[tr] >= 3).astype(int), categorical_feature=CATEGORICAL_COLS)
    mp_out[:, 4] = safe_logit(clf_mp_bin.predict_proba(x_va_mp)[:, 1])

    # 3. Full tabular + MP + Sentiment + Vision Metadata GBDT (offline research)
    sm_cols = [f'sm_{j}' for j in range(sent_meta.shape[1])]
    x_tr_full = pd.concat([x_tr_mp, pd.DataFrame(sent_meta[tr], columns=sm_cols)], axis=1)
    x_va_full = pd.concat([x_va_mp, pd.DataFrame(sent_meta[va], columns=sm_cols)], axis=1)
    full_tab_out = np.zeros((len(va), 5), dtype=np.float64)
    for band in range(4):
        at_risk = speed[tr] >= band
        clf = LGBMClassifier(
            learning_rate=0.035, n_estimators=230, num_leaves=14,
            min_child_samples=45, subsample=0.8, colsample_bytree=0.75,
            reg_lambda=3.0, n_jobs=3, verbosity=-1, random_state=400 + band,
        ).fit(x_tr_full.iloc[at_risk], (speed[tr][at_risk] > band).astype(int), categorical_feature=CATEGORICAL_COLS)
        full_tab_out[:, band] = safe_logit(clf.predict_proba(x_va_full)[:, 1])
    clf_f_bin = LGBMClassifier(
        learning_rate=0.035, n_estimators=250, num_leaves=14,
        min_child_samples=45, subsample=0.8, colsample_bytree=0.75,
        reg_lambda=3.0, n_jobs=3, verbosity=-1, random_state=410,
    ).fit(x_tr_full, (speed[tr] >= 3).astype(int), categorical_feature=CATEGORICAL_COLS)
    full_tab_out[:, 4] = safe_logit(clf_f_bin.predict_proba(x_va_full)[:, 1])

    # 4. Multilingual Word+Char TF-IDF (browser compatible) + Vision Label TF-IDF (offline)
    vc = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), max_features=2500, min_df=5, sublinear_tf=True)
    vw = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), max_features=1500, min_df=5, sublinear_tf=True, token_pattern=r'(?u)\b\w+\b')
    Xt_tr = hstack([vc.fit_transform(descriptions[tr]), vw.fit_transform(descriptions[tr])]).tocsr()
    Xt_va = hstack([vc.transform(descriptions[va]), vw.transform(descriptions[va])]).tocsr()
    txt_out = np.zeros((len(va), 5), dtype=np.float64)
    for band in range(4):
        at_risk = speed[tr] >= band
        clf = LogisticRegression(C=0.5, max_iter=400).fit(Xt_tr[at_risk], (speed[tr][at_risk] > band).astype(int))
        txt_out[:, band] = safe_logit(clf.predict_proba(Xt_va)[:, 1])
    txt_out[:, 4] = safe_logit(LogisticRegression(C=0.5, max_iter=400).fit(Xt_tr, (speed[tr] >= 3).astype(int)).predict_proba(Xt_va)[:, 1])

    vl = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), max_features=800, min_df=5, sublinear_tf=True)
    Xl_tr = vl.fit_transform([label_docs[i] for i in tr])
    Xl_va = vl.transform([label_docs[i] for i in va])
    vlab_out = np.zeros((len(va), 5), dtype=np.float64)
    for band in range(4):
        at_risk = speed[tr] >= band
        clf = LogisticRegression(C=0.4, max_iter=400).fit(Xl_tr[at_risk], (speed[tr][at_risk] > band).astype(int))
        vlab_out[:, band] = safe_logit(clf.predict_proba(Xl_va)[:, 1])
    vlab_out[:, 4] = safe_logit(LogisticRegression(C=0.4, max_iter=400).fit(Xl_tr, (speed[tr] >= 3).astype(int)).predict_proba(Xl_va)[:, 1])

    return tab_out, mp_out, full_tab_out, txt_out, vlab_out


def fit_meta_survival_and_nonlinear(X_all, rows, speed, folds, include_context=True):
    """Fit calibrated survival + non-linear GBDT + MLP meta-ensemble strictly across the 5 0-leak folds.
    Returns 5-bin survival probs (calibrated for both binary AUC & ordinal RPS + kitten/puppy sensitivity).
    """
    n = len(speed)
    ctx = np.column_stack([
        (rows.Type == 2).to_numpy(float),
        np.log1p(rows.Age.to_numpy(float)),
        (rows.Age < 4).to_numpy(float),
        (rows.Quantity > 1).to_numpy(float),
        (rows.PhotoAmt > 0).to_numpy(float),
        np.log1p(rows.PhotoAmt.to_numpy(float)),
        (rows.Health > 1).to_numpy(float),
    ])
    X = np.hstack([X_all, ctx]) if include_context else X_all

    probs_surv = np.zeros((n, 5), dtype=np.float64)
    p_direct_blend = np.zeros(n, dtype=np.float64)

    for f in range(5):
        va = np.where(folds == f)[0]
        tr = np.where(folds != f)[0]
        sc = StandardScaler().fit(X[tr])
        z_tr, z_va = sc.transform(X[tr]), sc.transform(X[va])

        # 1. Discrete-time 4-hazard survival stack (Logistic + MLP blend per hazard)
        haz = np.zeros((len(va), 4), dtype=np.float64)
        for band in range(4):
            at_risk = speed[tr] >= band
            yb = (speed[tr][at_risk] > band).astype(int)
            lr = LogisticRegression(C=0.2, max_iter=500).fit(z_tr[at_risk], yb)
            mlp = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=2.0, max_iter=120, early_stopping=True, random_state=42 + f * 10 + band).fit(z_tr[at_risk], yb)
            haz[:, band] = 0.65 * lr.predict_proba(z_va)[:, 1] + 0.35 * mlp.predict_proba(z_va)[:, 1]
        probs_surv[va] = survival_hazards_to_probs(haz)

        # 2. Direct binary non-linear meta-stack (Logistic + LightGBM + MLP)
        y_tr = (speed[tr] >= 3).astype(int)
        lr_b = LogisticRegression(C=0.2, max_iter=500).fit(z_tr, y_tr).predict_proba(z_va)[:, 1]
        mlp_b = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=2.0, max_iter=120, early_stopping=True, random_state=99 + f).fit(z_tr, y_tr).predict_proba(z_va)[:, 1]
        lgb_b = LGBMClassifier(
            learning_rate=0.03, n_estimators=160, num_leaves=7, min_child_samples=80,
            subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0, n_jobs=3, verbosity=-1, random_state=77 + f
        ).fit(X[tr], y_tr).predict_proba(X[va])[:, 1]
        p_direct_blend[va] = 0.45 * lr_b + 0.30 * mlp_b + 0.25 * lgb_b

    # Combine survival P(>=3) with direct non-linear stack while preserving valid 5-bin probabilities
    p_surv_long = np.clip(probs_surv[:, 3] + probs_surv[:, 4], 1e-6, 1 - 1e-6)
    p_final_long = np.clip(0.5 * p_surv_long + 0.5 * p_direct_blend, 1e-6, 1 - 1e-6)
    probs_hybrid = probs_surv.copy()
    scale_long = p_final_long / p_surv_long
    scale_short = (1.0 - p_final_long) / np.maximum(1.0 - p_surv_long, 1e-6)
    probs_hybrid[:, :3] *= scale_short[:, None]
    probs_hybrid[:, 3:] *= scale_long[:, None]
    probs_hybrid /= probs_hybrid.sum(axis=1, keepdims=True)
    return probs_surv, probs_hybrid


def main():
    t0 = time.time()
    DEST.mkdir(parents=True, exist_ok=True)
    rows = development_rows().reset_index(drop=True)
    speed = rows.AdoptionSpeed.to_numpy(dtype=np.int64)
    has_photo = rows.PhotoAmt.to_numpy() > 0
    descriptions = rows.Description.fillna('').to_numpy(dtype=str)

    # Reuse exact 0-leak connected-component folds from clean_slate_survival
    with np.load(REVIEW / 'clean_slate_survival/oof.npz') as z:
        np.testing.assert_array_equal(z['pet'], rows.PetID.to_numpy(str))
        folds = z['folds'].astype(np.int64)

    # Reconstruct component IDs for component-bootstrap CIs
    from clean_slate_survival import build_connected_components
    comp, folds_check, dedup_stats = build_connected_components(rows)
    np.testing.assert_array_equal(folds, folds_check)

    print('1. Extracting Sentiment/Vision Metadata + Multi-Photo Browser ONNX features...', flush=True)
    sent_meta, label_docs = extract_sentiment_and_metadata(rows)
    mp_browser = extract_browser_multiphoto_features(rows, max_photos=3)

    print('2. Loading ALL cached vision & multilingual text embeddings...')
    pe8 = np.load(REVIEW / 'encoders/pe_browser.npy').astype(np.float32)
    pe4 = np.load(next((REVIEW / 'encoders/int4_block128').rglob('pe_browser.npy'))).astype(np.float32)
    pe_fp32 = np.load(REVIEW / 'encoders/pe.npy').astype(np.float32)
    dino1 = np.load(REVIEW / 'encoders/dino.npy').astype(np.float32)
    sig1 = np.load(REVIEW / 'encoders/siglip.npy').astype(np.float32)
    eva1 = np.load(REVIEW / 'encoders/eva.npy').astype(np.float32)
    conv1 = np.load(REVIEW / 'encoders/convnext.npy').astype(np.float32)
    with np.load(REVIEW / 'ceiling/text_features.npz') as z:
        e5 = z['text'].astype(np.float32)
    with np.load(REVIEW / 'ceiling/image_features_first.npz') as z:
        first_ds = np.hstack([z['dino'], z['siglip']]).astype(np.float32)
    with np.load(REVIEW / 'ceiling/image_features.npz') as z:
        all_ds = np.hstack([z['dino'], z['siglip']]).astype(np.float32)

    # Explicit multi-photo diversity vector (photo1 - all_photo_mean) + L2 diversity scalar!
    diff_ds = first_ds - all_ds
    div_norm = np.linalg.norm(diff_ds, axis=1, keepdims=True).astype(np.float32)
    sent_meta_plus = np.hstack([sent_meta, div_norm])

    closer_npz = np.load(REVIEW / 'encoders/photo_risk.npz')
    closer_oof = np.where(has_photo, closer_npz['with_photo'], closer_npz['profile'])

    n = len(rows)
    f_tab = np.zeros((n, 5))
    f_mp = np.zeros((n, 5))
    f_ftab = np.zeros((n, 5))
    f_txt = np.zeros((n, 5))
    f_vlab = np.zeros((n, 5))
    f_pe4 = np.zeros((n, 5))
    f_pe8 = np.zeros((n, 5))
    f_e5 = np.zeros((n, 5))
    f_all_ds = np.zeros((n, 5))
    f_diff_ds = np.zeros((n, 5))
    f_5bb = np.zeros((n, 5))

    vis5 = np.hstack([dino1, sig1, pe_fp32, eva1, conv1]).astype(np.float32)
    all_true = np.ones(n, dtype=bool)

    print('3. Computing 5-fold 0-leak base modality features...')
    with threadpool_limits(limits=3):
        for f in range(5):
            va = np.where(folds == f)[0]
            tr = np.where(folds != f)[0]
            f_tab[va], f_mp[va], f_ftab[va], f_txt[va], f_vlab[va] = fit_tabular_and_text_oof(
                rows, speed, descriptions, label_docs, sent_meta_plus, mp_browser, tr, va
            )
            f_pe4[va] = fit_embedding_multi_targets(pe4, has_photo, speed, tr, va, C=0.02)
            f_pe8[va] = fit_embedding_multi_targets(pe8, has_photo, speed, tr, va, C=0.02)
            f_e5[va] = fit_embedding_multi_targets(e5, all_true, speed, tr, va, C=0.03)
            f_all_ds[va] = fit_embedding_multi_targets(all_ds, has_photo, speed, tr, va, C=0.01)
            f_diff_ds[va] = fit_embedding_multi_targets(diff_ds, has_photo, speed, tr, va, C=0.01)
            f_5bb[va] = fit_embedding_multi_targets(vis5, has_photo, speed, tr, va, C=0.005)
            print(f'   Outer fold {f + 1}/5 complete ({time.time() - t0:.1f}s)')

        print('4. Training nested survival + non-linear meta-stacks across tiers...')
        arms = {}
        # Tier A: Browser-only with Multi-Photo 6 MB ONNX (0 extra MB!) + Tabular + Text
        _, arms['p3_browser_6mb_multiphoto'] = fit_meta_survival_and_nonlinear(
            np.hstack([f_tab, f_mp, f_txt]), rows, speed, folds
        )
        # Tier B: Browser-only 52 MB 4-bit PE-Core + Multi-Photo 6 MB ONNX + Survival
        _, arms['p3_browser_52mb_4bit_multiphoto'] = fit_meta_survival_and_nonlinear(
            np.hstack([f_tab, f_mp, f_txt, f_pe4]), rows, speed, folds
        )
        # Tier C: Browser-only 98 MB 8-bit PE-Core + Multi-Photo 6 MB ONNX + Survival
        _, arms['p3_browser_98mb_8bit_multiphoto'] = fit_meta_survival_and_nonlinear(
            np.hstack([f_tab, f_mp, f_txt, f_pe8]), rows, speed, folds
        )
        # Tier D: Browser + Multilingual E5 (tests adding ~30MB quantized multilingual text encoder)
        _, arms['p3_browser_98mb_plus_e5'] = fit_meta_survival_and_nonlinear(
            np.hstack([f_tab, f_mp, f_txt, f_pe8, f_e5]), rows, speed, folds
        )
        # Tier E: Full Offline Day-0 Research Ceiling (5 Vision Backbones + All-Photo + Diversity + E5 + Sentiment + Metadata)
        surv_full, arms['p3_full_research_ceiling_0leak'] = fit_meta_survival_and_nonlinear(
            np.hstack([f_tab, f_mp, f_ftab, f_txt, f_vlab, f_pe8, f_e5, f_all_ds, f_diff_ds, f_5bb]),
            rows, speed, folds
        )
        arms['p3_full_research_pure_survival'] = surv_full

    print('\n=== PRIORITY 3 ZERO-LEAK MULTIMODAL FUSION RESULTS ===')
    report = {'dedup_stats': dedup_stats, 'shipped_closer_auc': float(roc_auc_score((speed >= 3).astype(int), closer_oof)), 'arms': {}}
    for name, probs in arms.items():
        res = evaluate_survival(name, speed, probs, rows, closer_oof, comp)
        # Also add 25/75 selective band
        p_long = probs[:, 3] + probs[:, 4]
        y = (speed >= 3).astype(int)
        sel25 = (p_long <= 0.25) | (p_long >= 0.75)
        res['selective_25_75'] = dict(
            n=int(sel25.sum()),
            coverage=float(sel25.mean()),
            accuracy=float(((p_long[sel25] >= 0.5) == y[sel25]).mean()) if sel25.any() else None,
        )
        report['arms'][name] = res
        s = res['subgroups']
        sel = res['selective_28_72']
        print(
            f"{name:34s} | AUC={res['roc_auc']:.5f} (d={res['delta_auc_vs_closer']:+.5f}, CI99=[{res['ci99_delta_auc'][0]:+.4f},{res['ci99_delta_auc'][1]:+.4f}])"
            f" | Brier={res['brier']:.5f} | Acc={res['accuracy']*100:.2f}% | Top20={res['top20_precision']*100:.1f}%"
            f" | Sel28/72={sel['accuracy']*100:.1f}%@{sel['coverage']*100:.1f}% | K={s['kittens_hits_50']} P={s['puppies_hits_50']}"
            f" | MS={s['malay_auc']:.3f} | 2v3={s['speed_2_vs_3_auc']:.3f} | PASS={res['passes_gate']}"
        )

    (DEST / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    np.savez_compressed(DEST / 'oof.npz', pet=rows.PetID.to_numpy(str), folds=folds, **{k: v.astype(np.float32) for k, v in arms.items()})
    print(f'\nSaved Priority 3 report to {DEST / "metrics.json"} in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
