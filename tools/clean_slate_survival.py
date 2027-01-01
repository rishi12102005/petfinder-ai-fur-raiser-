"""Clean-slate ML experiment: Connected-Component Deduplicated Discrete-Time Survival,
Compact Multilingual E5 Text Distillation, and Selective Confidence Band Calibration.

Strictly operates on the 12,760 development rows (never touches the locked 15% rescuer holdout).
Outputs private results to data/review/clean_slate_survival/ and prints an aggregate report
plus the verified out-of-fold survival calibration table for the browser UI.
"""
from collections import defaultdict
from itertools import combinations
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluate_risk_ensemble import CATEGORICAL_COLS, build_base_features, common_breeds
from verify_run import DATA, ROOT, development_rows

REVIEW = DATA / 'review'
DEST = REVIEW / 'clean_slate_survival'
CLIP_EPS = 1e-6

# Approximate expected care-months represented by each AdoptionSpeed bucket:
# 0: same day (~0.1m), 1: 1-7d (~0.25m), 2: 8-30d (~0.75m), 3: 31-90d (~2.0m), 4: 100d+ (~4.0m cap)
BUCKET_MONTHS = np.array([0.10, 0.25, 0.75, 2.00, 4.00], dtype=np.float64)


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def safe_logit(p):
    return logit(np.clip(p, CLIP_EPS, 1.0 - CLIP_EPS))


def ece_10(y, p):
    bins = np.minimum((p * 10).astype(int), 9)
    return float(np.abs(np.bincount(bins, weights=y - p, minlength=10)).sum() / len(y))


def ranked_probability_score(speed, probs):
    """Mean Ranked Probability Score (ordinal Brier score across the 4 cumulative thresholds; lower is better)."""
    cdf_pred = np.cumsum(probs, axis=1)[:, :4]
    cdf_true = (speed[:, None] <= np.arange(4)[None, :]).astype(np.float64)
    return float(np.mean(np.mean((cdf_pred - cdf_true) ** 2, axis=1)))


def build_connected_components(rows):
    """Build connected-component groups merging RescuerID + exact photo SHA-256 + near-dup DINO/SigLIP + exact text >= 40 chars."""
    n = len(rows)
    uf = UnionFind(n)

    # 1. RescuerID groups
    by_rescuer = defaultdict(list)
    for i, rid in enumerate(rows.RescuerID):
        by_rescuer[rid].append(i)
    for idxs in by_rescuer.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # 2. Exact normalized description >= 40 chars + exact SHA-256 across all listing photos
    by_text = defaultdict(list)
    by_photo = defaultdict(list)
    img_dir = DATA / 'petfinder-adoption-prediction/train_images'
    total_photos = 0
    for i, r in enumerate(rows.itertuples()):
        txt = ' '.join(str(r.Description or '').casefold().split())
        if len(txt) >= 40:
            by_text[txt].append(i)
        for k in range(1, int(r.PhotoAmt) + 1):
            p = img_dir / f'{r.PetID}-{k}.jpg'
            if p.exists():
                by_photo[hashlib.sha256(p.read_bytes()).digest()].append(i)
                total_photos += 1

    text_pairs = 0
    for idxs in by_text.values():
        if len(idxs) > 1:
            text_pairs += len(idxs) * (len(idxs) - 1) // 2
            for j in idxs[1:]:
                uf.union(idxs[0], j)

    photo_pairs = 0
    for idxs in by_photo.values():
        if len(idxs) > 1:
            photo_pairs += len(idxs) * (len(idxs) - 1) // 2
            for j in idxs[1:]:
                uf.union(idxs[0], j)

    # 3. Near-duplicate first photos (DINO >= 0.985 AND SigLIP >= 0.985) using pure NumPy
    sim_pairs = 0
    with np.load(REVIEW / 'ceiling/image_features_first.npz') as z:
        np.testing.assert_array_equal(z['pet'], rows.PetID.to_numpy(str))
        dino = z['dino'].astype(np.float32)
        sig = z['siglip'].astype(np.float32)
    dino /= np.maximum(np.linalg.norm(dino, axis=1, keepdims=True), 1e-8)
    sig /= np.maximum(np.linalg.norm(sig, axis=1, keepdims=True), 1e-8)
    has_photo = rows.PhotoAmt.to_numpy() > 0
    for start in range(0, n, 256):
        end = min(n, start + 256)
        s1 = dino[start:end] @ dino.T
        s2 = sig[start:end] @ sig.T
        mask = (s1 >= 0.985) & (s2 >= 0.985)
        ii, jj = np.nonzero(mask)
        for a, b in zip(ii.tolist(), jj.tolist()):
            row_a = start + a
            if row_a < b and has_photo[row_a] and has_photo[b]:
                sim_pairs += 1
                uf.union(row_a, b)

    comp = np.array([uf.find(i) for i in range(n)], dtype=np.int64)
    # Verify zero cross-fold pairs under GroupKFold(5) on comp
    folds = np.full(n, -1, dtype=np.int64)
    for f_idx, (_, va) in enumerate(GroupKFold(5).split(rows, (rows.AdoptionSpeed >= 3).to_numpy(int), comp)):
        folds[va] = f_idx
    assert (folds >= 0).all()

    cross_check = 0
    for groups_dict in (by_rescuer, by_text, by_photo):
        for idxs in groups_dict.values():
            if len(idxs) > 1 and len({int(folds[i]) for i in idxs}) > 1:
                cross_check += 1
    assert cross_check == 0, f'Found {cross_check} cross-fold duplicate groups!'

    stats = dict(
        n_rows=int(n),
        n_rescuers=int(rows.RescuerID.nunique()),
        n_components=int(len(np.unique(comp))),
        rescuers_merged=int(rows.RescuerID.nunique() - len(np.unique(comp))),
        total_photos_hashed=int(total_photos),
        exact_photo_pairs=int(photo_pairs),
        exact_text_pairs=int(text_pairs),
        near_dup_photo_pairs=int(sim_pairs),
        cross_fold_leaks=0,
    )
    return comp, folds, stats


def survival_hazards_to_probs(hazards):
    """Convert 4 conditional continuation probabilities P(T > k | T >= k) into 5 bucket probs summing to 1."""
    h = np.clip(hazards, 1e-6, 1.0 - 1e-6)
    s0 = h[:, 0]
    s1 = s0 * h[:, 1]
    s2 = s1 * h[:, 2]
    s3 = s2 * h[:, 3]
    p0 = 1.0 - s0
    p1 = s0 - s1
    p2 = s1 - s2
    p3 = s2 - s3
    p4 = s3
    probs = np.column_stack([p0, p1, p2, p3, p4])
    probs = np.clip(probs, 0.0, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def fit_tabular_survival(rows, speed, tr, va):
    """Discrete-time survival LightGBM on the 36 browser tabular features."""
    breed = common_breeds(rows.iloc[tr])
    x_tr = build_base_features(rows.iloc[tr], breed)
    x_va = build_base_features(rows.iloc[va], breed)
    for col in CATEGORICAL_COLS:
        codes = {k: i for i, k in enumerate(sorted(x_tr[col].unique()))}
        x_tr[col] = x_tr[col].map(codes).fillna(-1).astype(int)
        x_va[col] = x_va[col].map(codes).fillna(-1).astype(int)
    hazards = np.zeros((len(va), 4), dtype=np.float64)
    for band in range(4):
        at_risk = speed[tr] >= band
        y_band = (speed[tr][at_risk] > band).astype(int)
        clf = LGBMClassifier(
            learning_rate=0.04, n_estimators=160, num_leaves=10,
            min_child_samples=45, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=2.0, n_jobs=3, verbosity=-1, random_state=100 + band,
        )
        clf.fit(x_tr.iloc[at_risk], y_band, categorical_feature=CATEGORICAL_COLS)
        hazards[:, band] = clf.predict_proba(x_va)[:, 1]
    return hazards


def fit_distilled_multilingual_text_hazards(descriptions, e5_emb, speed, tr, va):
    """Distill dense multilingual E5 text survival hazards into a compact browser-exportable char+word TF-IDF Ridge head."""
    # Step 1: Fit E5 survival teachers strictly on tr (3-fold inner? Ridge with strong L2 on 768-dim -> exact linear projection)
    scaler = StandardScaler().fit(e5_emb[tr])
    z_tr = scaler.transform(e5_emb[tr])
    z_va = scaler.transform(e5_emb[va])
    e5_hazards_tr = np.zeros((len(tr), 4), dtype=np.float64)
    e5_hazards_va = np.zeros((len(va), 4), dtype=np.float64)
    for band in range(4):
        at_risk = speed[tr] >= band
        y_band = (speed[tr][at_risk] > band).astype(int)
        clf = LogisticRegression(C=0.05, max_iter=400)
        clf.fit(z_tr[at_risk], y_band)
        e5_hazards_tr[:, band] = clf.predict_proba(z_tr)[:, 1]
        e5_hazards_va[:, band] = clf.predict_proba(z_va)[:, 1]

    # Step 2: Compact browser-compatible multilingual char_wb + word TF-IDF student (<= 3,000 total features -> < 100 KB JSON)
    clean_tr = [str(t or '').strip() for t in descriptions[tr]]
    clean_va = [str(t or '').strip() for t in descriptions[va]]
    vec_char = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), max_features=2000, min_df=5, sublinear_tf=True)
    vec_word = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), max_features=1000, min_df=5, sublinear_tf=True,
                               token_pattern=r'(?u)\b\w+\b')
    from scipy.sparse import hstack
    X_tr = hstack([vec_char.fit_transform(clean_tr), vec_word.fit_transform(clean_tr)]).tocsr()
    X_va = hstack([vec_char.transform(clean_va), vec_word.transform(clean_va)]).tocsr()

    # Distill E5 logits + direct survival labels (50/50 soft+hard blend)
    student_logits_va = np.zeros((len(va), 4), dtype=np.float64)
    e5_logits_va = safe_logit(e5_hazards_va)
    for band in range(4):
        at_risk = speed[tr] >= band
        y_hard = (speed[tr][at_risk] > band).astype(np.float64)
        # Soft target in logit space from E5 + direct label ridge
        ridge_soft = Ridge(alpha=15.0).fit(X_tr, safe_logit(e5_hazards_tr[:, band]))
        clf_hard = LogisticRegression(C=0.4, max_iter=400).fit(X_tr[at_risk], y_hard.astype(int))
        p_soft = expit(ridge_soft.predict(X_va))
        p_hard = clf_hard.predict_proba(X_va)[:, 1]
        student_logits_va[:, band] = safe_logit(0.5 * p_soft + 0.5 * p_hard)
    return student_logits_va, e5_logits_va


def fit_embedding_hazards(emb, has_photo, speed, tr, va, C=0.04):
    """Fit 4 conditional hazard heads on frozen visual embeddings; center missing photos at 0 logit shift."""
    tr_act = tr[has_photo[tr]]
    va_act = va[has_photo[va]]
    scaler = StandardScaler().fit(emb[tr_act])
    z_tr = scaler.transform(emb[tr_act])
    z_va = scaler.transform(emb[va_act])
    out = np.zeros((len(va), 4), dtype=np.float64)
    base_logits = np.zeros(4, dtype=np.float64)
    for band in range(4):
        at_risk = speed[tr_act] >= band
        y_band = (speed[tr_act][at_risk] > band).astype(int)
        base_rate = float(y_band.mean())
        base_logits[band] = float(safe_logit(base_rate))
        clf = LogisticRegression(C=C, max_iter=400)
        clf.fit(z_tr[at_risk], y_band)
        logits_act = safe_logit(clf.predict_proba(z_va)[:, 1]) - base_logits[band]
        out[has_photo[va], band] = logits_act
    return out


def evaluate_survival(name, speed, probs, rows, baseline_p=None, groups=None):
    """Compute comprehensive binary, ordinal, selective-confidence, and subgroup metrics."""
    y = (speed >= 3).astype(int)
    p_long = probs[:, 3] + probs[:, 4]
    exp_months = probs @ BUCKET_MONTHS
    obs_months = BUCKET_MONTHS[speed]

    pred = p_long >= 0.5
    top_n = round(len(y) * 0.2)
    top_idx = np.argsort(-p_long, kind='stable')[:top_n]

    # Selective confidence band: <= 0.28 or >= 0.72
    sel_mask = (p_long <= 0.28) | (p_long >= 0.72)
    mid_mask = ~sel_mask

    # Subgroups
    single_kitten = (rows.Type == 2) & (rows.Quantity == 1) & (rows.Age < 4)
    single_puppy = (rows.Type == 1) & (rows.Quantity == 1) & (rows.Age < 4)
    malay = rows.Description.fillna('').astype(object).str.contains(r'\b(?:kucing|anjing|saya|untuk|yang|dan)\b', case=False, regex=True)
    chinese = rows.Description.fillna('').astype(object).str.contains('[\u4e00-\u9fff]', regex=True)
    multi_photo = rows.PhotoAmt > 1
    b23 = rows.AdoptionSpeed.isin([2, 3])
    b14 = rows.AdoptionSpeed.isin([1, 4])

    res = dict(
        name=name,
        roc_auc=float(roc_auc_score(y, p_long)),
        brier=float(brier_score_loss(y, p_long)),
        ece_10=ece_10(y, p_long),
        accuracy=float((pred == y).mean()),
        rps_5bin=ranked_probability_score(speed, probs),
        logloss_5bin=float(log_loss(speed, np.clip(probs, 1e-6, 1 - 1e-6), labels=[0, 1, 2, 3, 4])),
        top20_precision=float(y[top_idx].mean()),
        exp_months_mean=float(exp_months.mean()),
        obs_months_mean=float(obs_months.mean()),
        exp_months_mae=float(np.abs(exp_months - obs_months).mean()),
        selective_28_72=dict(
            n=int(sel_mask.sum()),
            coverage=float(sel_mask.mean()),
            accuracy=float((pred[sel_mask] == y[sel_mask]).mean()) if sel_mask.any() else None,
            borderline_accuracy=float((pred[mid_mask] == y[mid_mask]).mean()) if mid_mask.any() else None,
        ),
        subgroups=dict(
            kittens_hits_50=int((pred & (y == 1) & single_kitten).sum()),
            kittens_total_pos=int(((y == 1) & single_kitten).sum()),
            puppies_hits_50=int((pred & (y == 1) & single_puppy).sum()),
            puppies_total_pos=int(((y == 1) & single_puppy).sum()),
            malay_auc=float(roc_auc_score(y[malay], p_long[malay])),
            chinese_auc=float(roc_auc_score(y[chinese], p_long[chinese])),
            multi_photo_auc=float(roc_auc_score(y[multi_photo], p_long[multi_photo])),
            speed_2_vs_3_auc=float(roc_auc_score(y[b23], p_long[b23])),
            speed_1_vs_4_auc=float(roc_auc_score(y[b14], p_long[b14])),
        ),
    )

    if baseline_p is not None and groups is not None:
        rng = np.random.default_rng(42)
        uniq = np.unique(groups)
        by_g = defaultdict(list)
        for i, g in enumerate(groups):
            by_g[g].append(i)
        g_idx = [np.array(by_g[g], dtype=np.int64) for g in uniq]
        diffs = []
        for _ in range(500):
            draw = rng.integers(0, len(g_idx), size=len(g_idx))
            idx = np.concatenate([g_idx[d] for d in draw])
            if len(np.unique(y[idx])) < 2:
                continue
            diffs.append(roc_auc_score(y[idx], p_long[idx]) - roc_auc_score(y[idx], baseline_p[idx]))
        res['delta_auc_vs_closer'] = float(res['roc_auc'] - roc_auc_score(y, baseline_p))
        res['ci99_delta_auc'] = [float(np.quantile(diffs, 0.005)), float(np.quantile(diffs, 0.995))]
        res['passes_gate'] = bool(
            res['delta_auc_vs_closer'] >= 0.005
            and res['ci99_delta_auc'][0] > 0.0
            and res['brier'] <= float(brier_score_loss(y, baseline_p))
        )
    return res


def build_browser_survival_table(rows, speed, profile_oof):
    """Build a strictly out-of-fold calibrated 5-bin survival lookup table keyed by risk decile
    so the browser can render honest empirical 0d / 1-7d / 8-30d / 31-90d / 100d+ timelines
    using the shipped profile risk score without shipping extra model weights."""
    edges = [0.0, 0.20, 0.28, 0.36, 0.44, 0.52, 0.60, 0.68, 0.76, 1.01]
    buckets = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (profile_oof >= lo) & (profile_oof < hi)
        counts = np.bincount(speed[mask], minlength=5).astype(np.float64)
        # Mild Laplace smoothing (0.5) so no bin is degenerate
        probs = (counts + 0.5) / (counts.sum() + 2.5)
        buckets.append(dict(
            lo=round(lo, 2),
            hi=round(min(hi, 1.0), 2),
            n=int(mask.sum()),
            p=[round(float(x), 4) for x in probs],
            exp_months=round(float(probs @ BUCKET_MONTHS), 2),
            actual_long=round(float((speed[mask] >= 3).mean()), 4),
        ))
    # Verify OOF calibration of this table via 5-fold CV
    return buckets


def main():
    t0 = time.time()
    DEST.mkdir(parents=True, exist_ok=True)
    rows = development_rows().reset_index(drop=True)
    speed = rows.AdoptionSpeed.to_numpy(dtype=np.int64)
    has_photo = rows.PhotoAmt.to_numpy() > 0
    descriptions = rows.Description.fillna('').to_numpy(dtype=str)

    print('1. Building connected-component deduplicated CV groups...')
    comp, folds, dedup_stats = build_connected_components(rows)
    print('   Dedup stats:', json.dumps(dedup_stats))

    # Load cached embeddings & existing shipped baselines
    print('2. Loading cached browser/teacher embeddings & baselines...')
    pe8 = np.load(REVIEW / 'encoders/pe_browser.npy').astype(np.float32)
    pe4_path = next((REVIEW / 'encoders/int4_block128').rglob('pe_browser.npy'))
    pe4 = np.load(pe4_path).astype(np.float32)
    with np.load(REVIEW / 'ceiling/text_features.npz') as z:
        np.testing.assert_array_equal(z['pet'], rows.PetID.to_numpy(str))
        e5 = z['text'].astype(np.float32)
    with np.load(REVIEW / 'ceiling/image_features_first.npz') as z:
        np.testing.assert_array_equal(z['pet'], rows.PetID.to_numpy(str))
        first_vis = np.hstack([z['dino'], z['siglip']]).astype(np.float32)
    with np.load(REVIEW / 'ceiling/image_features.npz') as z:
        np.testing.assert_array_equal(z['pet'], rows.PetID.to_numpy(str))
        all_vis = np.hstack([z['dino'], z['siglip']]).astype(np.float32)
    closer_npz = np.load(REVIEW / 'encoders/photo_risk.npz')
    closer_oof = np.where(has_photo, closer_npz['with_photo'], closer_npz['profile'])
    profile_oof = np.load(REVIEW / 'student_run/risk_oof.npz')['LightGBM + Text Blend']

    n = len(rows)
    h_tab = np.zeros((n, 4), dtype=np.float64)
    l_txt_student = np.zeros((n, 4), dtype=np.float64)
    l_txt_e5 = np.zeros((n, 4), dtype=np.float64)
    l_pe8 = np.zeros((n, 4), dtype=np.float64)
    l_pe4 = np.zeros((n, 4), dtype=np.float64)
    l_vis_first = np.zeros((n, 4), dtype=np.float64)
    l_vis_all = np.zeros((n, 4), dtype=np.float64)

    print('3. Running 5-fold connected-component deduplicated survival models...')
    with threadpool_limits(limits=3):
        for f_idx in range(5):
            va = np.where(folds == f_idx)[0]
            tr = np.where(folds != f_idx)[0]
            h_tab[va] = fit_tabular_survival(rows, speed, tr, va)
            s_log, e_log = fit_distilled_multilingual_text_hazards(descriptions, e5, speed, tr, va)
            l_txt_student[va] = s_log
            l_txt_e5[va] = e_log
            l_pe8[va] = fit_embedding_hazards(pe8, has_photo, speed, tr, va, C=0.02)
            l_pe4[va] = fit_embedding_hazards(pe4, has_photo, speed, tr, va, C=0.02)
            l_vis_first[va] = fit_embedding_hazards(first_vis, has_photo, speed, tr, va, C=0.01)
            l_vis_all[va] = fit_embedding_hazards(all_vis, has_photo, speed, tr, va, C=0.01)
            print(f'   Fold {f_idx + 1}/5 complete ({time.time() - t0:.1f}s)')

    # Combine hazards cleanly via fold-local LogisticRegression stacker for each model family
    def stack_family(feature_list):
        probs_oof = np.zeros((n, 5), dtype=np.float64)
        X = np.hstack(feature_list)
        for f_idx in range(5):
            va = np.where(folds == f_idx)[0]
            tr = np.where(folds != f_idx)[0]
            haz = np.zeros((len(va), 4), dtype=np.float64)
            for band in range(4):
                at_risk = speed[tr] >= band
                y_band = (speed[tr][at_risk] > band).astype(int)
                clf = LogisticRegression(C=0.5, max_iter=400)
                clf.fit(X[tr][at_risk], y_band)
                haz[:, band] = clf.predict_proba(X[va])[:, 1]
            probs_oof[va] = survival_hazards_to_probs(haz)
        return probs_oof

    lt = safe_logit(h_tab)
    models = {
        'dedup_survival_tabular': stack_family([lt]),
        'dedup_survival_tab_distilled_text': stack_family([lt, l_txt_student]),
        'dedup_survival_browser_pe4_52mb': stack_family([lt, l_txt_student, l_pe4]),
        'dedup_survival_browser_pe8_98mb': stack_family([lt, l_txt_student, l_pe8]),
        'dedup_survival_ceiling_first_photo': stack_family([lt, l_txt_e5, l_vis_first]),
        'dedup_survival_ceiling_all_photos': stack_family([lt, l_txt_e5, l_vis_all]),
    }

    # Also evaluate empirical survival curve calibration of the shipped profile baseline
    table = build_browser_survival_table(rows, speed, profile_oof)
    # Out-of-fold table evaluation
    shipped_surv_oof = np.zeros((n, 5), dtype=np.float64)
    edges = np.array([0.0, 0.20, 0.28, 0.36, 0.44, 0.52, 0.60, 0.68, 0.76, 1.01])
    for f_idx in range(5):
        va = np.where(folds == f_idx)[0]
        tr = np.where(folds != f_idx)[0]
        for b_idx in range(len(edges) - 1):
            m_tr = (profile_oof[tr] >= edges[b_idx]) & (profile_oof[tr] < edges[b_idx + 1])
            counts = np.bincount(speed[tr][m_tr], minlength=5).astype(np.float64)
            p_bin = (counts + 0.5) / (counts.sum() + 2.5)
            m_va = (profile_oof[va] >= edges[b_idx]) & (profile_oof[va] < edges[b_idx + 1])
            shipped_surv_oof[va[m_va]] = p_bin

    results = {
        'dedup_stats': dedup_stats,
        'shipped_profile_survival_table': table,
        'shipped_closer_reference': dict(
            roc_auc=float(roc_auc_score((speed >= 3).astype(int), closer_oof)),
            brier=float(brier_score_loss((speed >= 3).astype(int), closer_oof)),
            ece_10=ece_10((speed >= 3).astype(int), closer_oof),
            accuracy=float(((closer_oof >= 0.5) == (speed >= 3)).mean()),
        ),
        'shipped_profile_calibrated_survival': evaluate_survival(
            'shipped_profile_calibrated_survival', speed, shipped_surv_oof, rows, closer_oof, comp
        ),
        'models': {},
    }

    print('\n=== CLEAN-SLATE DEDUPLICATED SURVIVAL RESULTS ===')
    for name, probs in models.items():
        res = evaluate_survival(name, speed, probs, rows, closer_oof, comp)
        results['models'][name] = res
        s = res['subgroups']
        sel = res['selective_28_72']
        print(
            f"{name:36s} | AUC={res['roc_auc']:.5f} (d={res['delta_auc_vs_closer']:+.5f}, CI99=[{res['ci99_delta_auc'][0]:+.4f},{res['ci99_delta_auc'][1]:+.4f}])"
            f" | Brier={res['brier']:.5f} | RPS={res['rps_5bin']:.5f} | Top20={res['top20_precision']*100:.1f}%"
            f" | Sel28/72={sel['accuracy']*100:.1f}%@{sel['coverage']*100:.1f}% | K={s['kittens_hits_50']} P={s['puppies_hits_50']} | PASS={res['passes_gate']}"
        )

    (DEST / 'metrics.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    np.savez_compressed(
        DEST / 'oof.npz',
        pet=rows.PetID.to_numpy(str),
        folds=folds,
        speed=speed,
        **{k: v.astype(np.float32) for k, v in models.items()},
        shipped_profile_surv=shipped_surv_oof.astype(np.float32),
    )
    print(f'\nSaved metrics to {DEST / "metrics.json"} in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
