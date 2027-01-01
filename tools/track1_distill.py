"""Track 1: Leak-free inner-fold V4 distillation into browser-deployable student heads.

Protocol and gates are fixed in docs/TRACK1_DISTILL.md before running.
Outputs are written privately to data/review/track1_distill/.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluate_risk_ensemble import CATEGORICAL_COLS, build_base_features, common_breeds
from v3_time import load
from v4_screen import features as v4_features
from v4_screen import stack as v4_stack
from verify_run import DATA, development_rows

ROOT = DATA / 'review'
DEST = ROOT / 'track1_distill'
CLIP_EPS = 1e-6


def safe_logit(p):
    return logit(np.clip(p, CLIP_EPS, 1.0 - CLIP_EPS))


def ece_10(y, p):
    bins = np.minimum((p * 10).astype(int), 9)
    return float(np.abs(np.bincount(bins, weights=y - p, minlength=10)).sum() / len(y))


def subgroup_metrics(y, p, cut=0.5):
    pred = p >= cut
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    tn = int((~pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    top_n = round(len(y) * 0.2)
    top_idx = np.argsort(-p, kind='stable')[:top_n]
    return dict(
        n=int(len(y)),
        positives=int(y.sum()),
        auc=float(roc_auc_score(y, p)),
        ap=float(average_precision_score(y, p)),
        brier=float(brier_score_loss(y, p)),
        ece=ece_10(y, p),
        accuracy=float((tp + tn) / len(y)),
        precision=float(tp / max(tp + fp, 1)),
        recall=float(tp / max(tp + fn, 1)),
        tp=tp,
        fp=fp,
        top20_precision=float(y[top_idx].mean()),
        top20_hits=int(y[top_idx].sum()),
    )


def fit_timing_probs(rows, speed, tr, va):
    """Fold-local conditional survival probabilities P(wait > band) using the 36 browser tabular features."""
    breed = common_breeds(rows.iloc[tr])
    x_tr = build_base_features(rows.iloc[tr], breed)
    x_va = build_base_features(rows.iloc[va], breed)
    for col in CATEGORICAL_COLS:
        codes = {k: i for i, k in enumerate(sorted(x_tr[col].unique()))}
        x_tr[col] = x_tr[col].map(codes).fillna(-1).astype(int)
        x_va[col] = x_va[col].map(codes).fillna(-1).astype(int)
    surv = np.ones(len(va), dtype=np.float64)
    out = []
    for band in range(4):
        at_risk = speed[tr] >= band
        clf = LGBMClassifier(
            learning_rate=0.045, n_estimators=140, num_leaves=8,
            min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
            n_jobs=3, verbosity=-1, random_state=42 + band,
        )
        clf.fit(x_tr.iloc[at_risk], (speed[tr][at_risk] > band).astype(int), categorical_feature=CATEGORICAL_COLS)
        surv = surv * clf.predict_proba(x_va)[:, 1]
        out.append(surv.copy())
    return np.column_stack(out)


def inner_v4_teacher(rows, speed, groups, blocks, tr):
    """Compute 100% leak-free V4 teacher logits strictly inside outer training fold `tr`."""
    n = len(tr)
    # Build level-1 OOF features inside tr using GroupKFold(3)
    inner_splits = list(GroupKFold(3).split(tr, groups=groups[tr]))
    lvl1 = None
    for a, b in inner_splits:
        f = v4_features(rows, speed, groups, blocks, tr[a], tr[b])
        if lvl1 is None:
            lvl1 = np.full((n, f.shape[1]), np.nan, dtype=np.float64)
        lvl1[b] = f
    assert np.isfinite(lvl1).all()
    # Now produce out-of-fold V4 stack probabilities on tr via inner GroupKFold(3)
    # so the student never fits to in-sample stack predictions!
    teacher_p = np.full(n, np.nan, dtype=np.float64)
    for a, b in inner_splits:
        direct, mix = v4_stack(lvl1[a], lvl1[b], speed[tr[a]])
        teacher_p[b] = 0.5 * (direct + mix)
    assert np.isfinite(teacher_p).all()
    return safe_logit(teacher_p)


def build_student_features(rows, speed, has, profile_logit, std_shift, pe_emb, tr, va):
    """Build strictly fold-local browser-available student design matrix on `va` fitted on `tr`."""
    # 1. Multi-speed 4-target Ridge visual projections on PE-Core embeddings (trained on active tr photos only)
    tr_act = tr[has[tr]]
    va_act = va[has[va]]
    scaler = StandardScaler().fit(pe_emb[tr_act])
    y_tr = (speed[tr_act] >= 3).astype(np.float32)
    targets = np.column_stack([
        y_tr,
        (speed[tr_act] == 2).astype(np.float32),
        (speed[tr_act] == 3).astype(np.float32),
        (speed[tr_act] == 4).astype(np.float32),
    ])
    reg = Ridge(alpha=15 * pe_emb.shape[1], solver='cholesky').fit(scaler.transform(pe_emb[tr_act]), targets)
    pe_proj = np.zeros((len(va), 4), dtype=np.float64)
    if len(va_act):
        pe_proj[has[va]] = reg.predict(scaler.transform(pe_emb[va_act])) - targets.mean(0)

    # 2. Compact timing survival probabilities from browser tabular features
    t_probs = fit_timing_probs(rows, speed, tr, va)
    t_logits = safe_logit(t_probs)

    # 3. Clean scalar browser profile context + bilinear visual x subgroup interactions
    sub = rows.iloc[va]
    age_log = np.log1p(np.clip(sub.Age.to_numpy(float), 0, 360))
    is_cat = (sub.Type.to_numpy(int) == 2).astype(np.float64)
    qty = sub.Quantity.to_numpy(int)
    is_litter = (qty > 1).astype(np.float64)
    is_young = ((sub.Age.to_numpy(float) < 4) & (qty == 1)).astype(np.float64)
    is_kitten = is_young * is_cat
    is_puppy = is_young * (1.0 - is_cat)
    has_injury = (sub.Health.to_numpy(int) > 1).astype(np.float64)
    photo_log = np.log1p(sub.PhotoAmt.to_numpy(float))
    p_log = profile_logit[va]
    s_shift = np.where(has[va], std_shift[va], 0.0)
    pe_main = pe_proj[:, 0]
    pe_boundary = pe_proj[:, 2] - pe_proj[:, 1]  # speed 3 vs speed 2 visual contrast

    return np.column_stack([
        p_log,
        s_shift,
        pe_proj,                # 4 cols: [long, s2, s3, s4]
        pe_boundary,            # 1 col: boundary contrast
        t_logits,               # 4 cols: P(>0d, >7d, >30d, >90d)
        age_log,
        is_cat,
        is_kitten,
        is_puppy,
        is_litter,
        has_injury,
        photo_log,
        # Bilinear cross-modal interactions (photo x profile)
        pe_main * is_cat,
        pe_main * age_log,
        pe_main * is_kitten,
        pe_main * is_puppy,
        pe_main * p_log,
        s_shift * pe_main,
        s_shift * is_cat,
    ])


def main():
    warnings.filterwarnings('ignore')
    DEST.mkdir(parents=True, exist_ok=True)
    rows = development_rows()
    ids = rows.PetID.to_numpy(str)
    speed = rows.AdoptionSpeed.to_numpy(int)
    y = (speed >= 3).astype(int)
    has = rows.PhotoAmt.to_numpy(int) > 0
    owners, groups = np.unique(rows.RescuerID.to_numpy(str), return_inverse=True)

    # Load verified baselines
    with np.load(ROOT / 'student_run/photo_risk.npz') as z:
        profile = z['profile'].astype(np.float64)
        std_shift = z['shift'].astype(np.float64)
        standard = z['with_photo'].astype(np.float64)
    with np.load(ROOT / 'encoders/photo_risk.npz') as z:
        np.testing.assert_allclose(z['profile'], profile, atol=1e-6)
        closer = np.where(has, z['with_photo'].astype(np.float64), profile)
    with np.load(ROOT / 'v4_control/oof.npz') as z:
        np.testing.assert_array_equal(z['pet'], ids)
        v4_ref = z['v4'].astype(np.float64)

    profile_logit = safe_logit(profile)

    # Load teacher embedding blocks (same exact blocks as v4_screen.py)
    blocks = {k: load(rows, f'v4_control/{k}.npz', ['x'])[0] for k in ('vision224', 'language256')}
    blocks['dino'], blocks['siglip'] = load(rows, 'ceiling/image_features.npz', ['dino', 'siglip'])
    blocks['e5'], = load(rows, 'ceiling/text_features.npz', ['text'])
    pe8 = np.load(ROOT / 'encoders/pe_browser.npy', mmap_mode='r')
    pe4_path, = (ROOT / 'encoders/int4_block128').rglob('pe_browser.npy')
    pe4 = np.load(pe4_path, mmap_mode='r')
    blocks['pe'] = pe8
    np.testing.assert_array_equal(np.any(pe8 != 0, axis=1), has)
    np.testing.assert_array_equal(np.any(pe4 != 0, axis=1), has)

    outer_splits = list(GroupKFold(5).split(rows, y, groups))

    # Candidate prediction arrays (missing-photo listings always keep exact profile probability)
    preds = {
        'profile': profile.copy(),
        'standard': standard.copy(),
        'closer': closer.copy(),
        'v4_teacher_ref': v4_ref.copy(),
    }
    for tag in ('student8', 'student4'):
        for head in ('linear_plus', 'gbdt', 'mlp', 'blend', 'blend3'):
            preds[f'{tag}_{head}'] = profile.copy()

    for fold, (tr, va) in enumerate(outer_splits):
        assert not np.intersect1d(groups[tr], groups[va]).size
        print(f'[Fold {fold + 1}/5] Computing strictly inner-fold V4 teacher on {len(tr)} train rows...', flush=True)
        teacher_tr_logit = inner_v4_teacher(rows, speed, groups, blocks, tr)
        teacher_tr_prob = expit(teacher_tr_logit)
        print(f'  inner V4 teacher train OOF AUC: {roc_auc_score(y[tr], teacher_tr_prob):.5f}', flush=True)

        # Blend soft teacher logit (75%) with mild binary hard-label anchor (25%) for sharper calibration
        inner_splits = list(GroupKFold(3).split(tr, groups=groups[tr]))
        tr_has = has[tr]
        va_has = has[va]

        for tag, pe_emb in (('student8', pe8), ('student4', pe4)):
            # Build strictly inner-OOF student features on tr (so linear_plus/gbdt/mlp train on OOF projections!)
            x_tr = None
            for a, b in inner_splits:
                fb = build_student_features(rows, speed, has, profile_logit, std_shift, pe_emb, tr[a], tr[b])
                if x_tr is None:
                    x_tr = np.full((len(tr), fb.shape[1]), np.nan, dtype=np.float64)
                x_tr[b] = fb
            assert np.isfinite(x_tr).all()
            x_va = build_student_features(rows, speed, has, profile_logit, std_shift, pe_emb, tr, va)
            assert np.isfinite(x_va).all()

            # Fit only on photo-present listings inside tr
            xa, ya, ta = x_tr[tr_has], y[tr][tr_has], teacher_tr_logit[tr_has]
            xv = x_va[va_has]
            va_idx = va[va_has]

            sc = StandardScaler().fit(xa)
            xa_s, xv_s = sc.transform(xa), sc.transform(xv)

            # 1. linear_plus: Ridge distilling V4 teacher logits + fold-local Platt/logistic calibration
            # Fit inner OOF ridge logits to calibrate scale cleanly without overfitting
            ridge_oof = np.empty(len(xa))
            for a, b in GroupKFold(3).split(xa_s, groups=groups[tr][tr_has]):
                r_in = Ridge(alpha=400.0).fit(xa_s[a], ta[a])
                ridge_oof[b] = r_in.predict(xa_s[b])
            cal_lin = LogisticRegression(C=10.0).fit(ridge_oof[:, None], ya)
            r_full = Ridge(alpha=400.0).fit(xa_s, ta)
            p_lin = cal_lin.predict_proba(r_full.predict(xv_s)[:, None])[:, 1]
            preds[f'{tag}_linear_plus'][va_idx] = p_lin

            # 2. gbdt: Shallow LGBMRegressor distilling inner V4 teacher logits + inner calibration
            gbdt_params = dict(
                learning_rate=0.04, n_estimators=120, num_leaves=8,
                min_child_samples=60, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_lambda=10.0, n_jobs=3, verbosity=-1, random_state=42,
            )
            gbdt_oof = np.empty(len(xa))
            for a, b in GroupKFold(3).split(xa, groups=groups[tr][tr_has]):
                g_in = LGBMRegressor(**gbdt_params).fit(xa[a], ta[a])
                gbdt_oof[b] = g_in.predict(xa[b])
            cal_gbdt = LogisticRegression(C=10.0).fit(gbdt_oof[:, None], ya)
            g_full = LGBMRegressor(**gbdt_params).fit(xa, ta)
            p_gbdt = cal_gbdt.predict_proba(g_full.predict(xv)[:, None])[:, 1]
            preds[f'{tag}_gbdt'][va_idx] = p_gbdt

            # 3. mlp: 3-seed averaged tiny Cross-Modal MLP distilling inner V4 teacher logits
            mlp_oof = np.zeros(len(xa))
            mlp_va = np.zeros(len(xv))
            for seed in (0, 1, 2):
                oof_s = np.empty(len(xa))
                for a, b in GroupKFold(3).split(xa_s, groups=groups[tr][tr_has]):
                    m_in = MLPRegressor(
                        hidden_layer_sizes=(48, 24), alpha=1.5, learning_rate_init=1e-3,
                        max_iter=120, early_stopping=True, validation_fraction=0.15,
                        n_iter_no_change=10, random_state=100 + seed,
                    ).fit(xa_s[a], ta[a])
                    oof_s[b] = m_in.predict(xa_s[b])
                mlp_oof += oof_s / 3.0
                m_full = MLPRegressor(
                    hidden_layer_sizes=(48, 24), alpha=1.5, learning_rate_init=1e-3,
                    max_iter=120, early_stopping=True, validation_fraction=0.15,
                    n_iter_no_change=10, random_state=100 + seed,
                ).fit(xa_s, ta)
                mlp_va += m_full.predict(xv_s) / 3.0
            cal_mlp = LogisticRegression(C=10.0).fit(mlp_oof[:, None], ya)
            p_mlp = cal_mlp.predict_proba(mlp_va[:, None])[:, 1]
            preds[f'{tag}_mlp'][va_idx] = p_mlp

            # Pre-registered primary blend (0.5 linear_plus + 0.5 gbdt) & 3-way blend
            preds[f'{tag}_blend'][va_idx] = 0.5 * p_lin + 0.5 * p_gbdt
            preds[f'{tag}_blend3'][va_idx] = (p_lin + p_gbdt + p_mlp) / 3.0

        print(f'  Fold {fold + 1} done | student8_blend AUC={roc_auc_score(y[va], preds["student8_blend"][va]):.5f} vs closer={roc_auc_score(y[va], closer[va]):.5f}', flush=True)

    # Full evaluation across overall + key subgroups
    young = (rows.Age.to_numpy(float) < 4) & (rows.Quantity.to_numpy(int) == 1)
    masks = dict(
        all=np.ones(len(y), bool),
        kittens=young & (rows.Type.to_numpy(int) == 2),
        puppies=young & (rows.Type.to_numpy(int) == 1),
        boundary=np.isin(speed, [2, 3]),
        far=~np.isin(speed, [2, 3]),
    )

    report = {'subgroups': {}}
    for mname, mask in masks.items():
        report['subgroups'][mname] = {k: subgroup_metrics(y[mask], p[mask]) for k, p in preds.items()}

    # Paired 2,000-draw rescuer bootstrap vs shipped closer
    rng = np.random.default_rng(20261228)
    cands = [k for k in preds if k.startswith('student')]
    draws = {k: [] for k in cands}
    for _ in range(2000):
        w = np.bincount(rng.integers(len(owners), size=len(owners)), minlength=len(owners))[groups]
        ref_auc = roc_auc_score(y, closer, sample_weight=w)
        for k in cands:
            draws[k].append(roc_auc_score(y, preds[k], sample_weight=w) - ref_auc)

    closer_all = report['subgroups']['all']['closer']
    closer_k = report['subgroups']['kittens']['closer']
    closer_p = report['subgroups']['puppies']['closer']

    report['gate'] = {}
    for k in cands:
        st = report['subgroups']['all'][k]
        sk = report['subgroups']['kittens'][k]
        sp = report['subgroups']['puppies'][k]
        ci99 = np.quantile(draws[k], [0.005, 0.995]).tolist()
        gain = st['auc'] - closer_all['auc']
        rules = dict(
            auc_gain_ge_005=bool(gain >= 0.005),
            ci99_above_zero=bool(ci99[0] > 0.0),
            brier_ok=bool(st['brier'] <= closer_all['brier']),
            ece_ok=bool(st['ece'] <= 0.015),
            kittens_ok=bool(sk['tp'] >= closer_k['tp']),
            puppies_ok=bool(sp['tp'] >= closer_p['tp']),
        )
        report['gate'][k] = dict(
            auc=st['auc'],
            gain_vs_closer=gain,
            ci99=ci99,
            brier=st['brier'],
            ece=st['ece'],
            kitten_tp=sk['tp'],
            closer_kitten_tp=closer_k['tp'],
            puppy_tp=sp['tp'],
            closer_puppy_tp=closer_p['tp'],
            rules=rules,
            passes=all(rules.values()),
        )

    (DEST / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    np.savez_compressed(DEST / 'oof.npz', pet=ids, **preds)

    print('\n=== TRACK 1 SUMMARY (vs Shipped Closer AUC {:.5f}, Brier {:.5f}) ==='.format(closer_all['auc'], closer_all['brier']))
    for k in cands:
        g = report['gate'][k]
        print(f"{k:22s} | AUC={g['auc']:.5f} ({g['gain_vs_closer']:+.5f}, 99%CI [{g['ci99'][0]:+.5f}, {g['ci99'][1]:+.5f}]) | "
              f"Brier={g['brier']:.5f} | ECE={g['ece']:.4f} | K={g['kitten_tp']}/{g['closer_kitten_tp']} P={g['puppy_tp']}/{g['closer_puppy_tp']} | PASS={g['passes']}")


if __name__ == '__main__':
    with threadpool_limits(limits=3):
        main()
