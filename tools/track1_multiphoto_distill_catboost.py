"""Track 1: Multi-Photo PE-Core (Photos 1-3, 0 MB Extra Browser Download) + CatBoost/XGBoost
Tabular & Native Text Diversity + Strictly Nested Inner-Fold Teacher Distillation.

100% competition-rule compliant:
  - Uses ONLY PetFinder.my development rows (n=12,760, 4,718 connected components).
  - ZERO external shelter data mixed; locked 15% rescuer holdout untouched.
  - ZERO outer-fold leakage: every level-1 learner and every distillation teacher is fitted
    STRICTLY inside each outer training split via 4 inner folds before scoring outer val fold f.
  - app/ and dist-submission/ are NEVER modified.

Outputs: data/review/track1_multiphoto_distill/{metrics.json, oof.npz}
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import priority3_fusion as p3
from clean_slate_survival import (
    build_connected_components,
    evaluate_survival,
    safe_logit,
    survival_hazards_to_probs,
)
from evaluate_risk_ensemble import CATEGORICAL_COLS, build_base_features, common_breeds
from verify_run import DATA, development_rows

REVIEW = DATA / 'review'
DEST = REVIEW / 'track1_multiphoto_distill'
DEST.mkdir(parents=True, exist_ok=True)


def build_rich_tabular_df(rows: pd.DataFrame, tr_idx, extra_num: np.ndarray, extra_prefix: str):
    """Build fold-safe tabular + interaction categoricals + raw text columns for CatBoost/XGB/LGB."""
    breed = common_breeds(rows.iloc[tr_idx])
    base = build_base_features(rows, breed).reset_index(drop=True)

    age = rows.Age.to_numpy(float)
    age_bin = np.where(age <= 2, '0_2m', np.where(age <= 4, '3_4m', np.where(age <= 12, '5_12m', np.where(age <= 36, '1_3y', '3y+'))))
    qty_bin = np.where(rows.Quantity.to_numpy() == 1, 'single', np.where(rows.Quantity.to_numpy() <= 3, 'small_litter', 'big_litter'))
    fee = rows.Fee.to_numpy(float)
    fee_bin = np.where(fee == 0, 'free', np.where(fee <= 50, 'low', np.where(fee <= 150, 'mid', 'high')))

    inter = pd.DataFrame({
        'breed_pair': rows.Breed1.astype(str).to_numpy() + '_' + rows.Breed2.astype(str).to_numpy(),
        'state_type': rows.State.astype(str).to_numpy() + '_' + rows.Type.astype(str).to_numpy(),
        'age_type_qty': pd.Series(age_bin) + '_' + rows.Type.astype(str).reset_index(drop=True) + '_' + pd.Series(qty_bin),
        'breed_color': rows.Breed1.astype(str).to_numpy() + '_' + rows.Color1.astype(str).to_numpy(),
        'med_profile': (
            rows.Vaccinated.astype(str).to_numpy() + '_' + rows.Dewormed.astype(str).to_numpy() + '_'
            + rows.Sterilized.astype(str).to_numpy() + '_' + rows.Health.astype(str).to_numpy()
        ),
        'fee_type': pd.Series(fee_bin) + '_' + rows.Type.astype(str).reset_index(drop=True),
    })
    ex_cols = [f'{extra_prefix}_{j}' for j in range(extra_num.shape[1])]
    ex_df = pd.DataFrame(extra_num, columns=ex_cols)

    df = pd.concat([base, inter, ex_df], axis=1)
    cat_cols = list(CATEGORICAL_COLS) + list(inter.columns)
    for c in cat_cols:
        df[c] = df[c].astype(str)
    df['cb_desc'] = rows.Description.fillna('').astype(str).to_numpy()
    df['cb_name'] = rows.Name.fillna('').astype(str).to_numpy()
    return df, cat_cols, ['cb_desc', 'cb_name']


def fit_catboost_multi_targets(df_cb, cat_cols, text_cols, speed, tr, va, seed=42):
    """CatBoost ordered boosting with native high-cardinality categorical interactions (CPU-fast)."""
    feat_cols = [c for c in df_cb.columns if c not in ('cb_desc', 'cb_name')]
    X = df_cb[feat_cols]
    out = np.zeros((len(va), 5), dtype=np.float64)
    va_pool = Pool(X.iloc[va], cat_features=cat_cols)
    for band in range(4):
        at_risk = speed[tr] >= band
        yb = (speed[tr][at_risk] > band).astype(int)
        tr_pool = Pool(X.iloc[tr[at_risk]], yb, cat_features=cat_cols)
        cb = CatBoostClassifier(
            iterations=220, learning_rate=0.055, depth=6, l2_leaf_reg=6.0, one_hot_max_size=12,
            eval_metric='Logloss', random_seed=seed + band, thread_count=8, verbose=0,
        )
        cb.fit(tr_pool)
        out[:, band] = safe_logit(cb.predict_proba(va_pool)[:, 1])

    y_bin = (speed[tr] >= 3).astype(int)
    tr_pool = Pool(X.iloc[tr], y_bin, cat_features=cat_cols)
    cb_b = CatBoostClassifier(
        iterations=280, learning_rate=0.05, depth=6, l2_leaf_reg=6.0, one_hot_max_size=12,
        eval_metric='Logloss', random_seed=seed + 10, thread_count=8, verbose=0,
    )
    cb_b.fit(tr_pool)
    out[:, 4] = safe_logit(cb_b.predict_proba(va_pool)[:, 1])
    return out


def fit_xgb_multi_targets(df_cb, cat_cols, speed, tr, va, seed=42):
    """Depth-wise regularized XGBoost with native categorical splits on tabular + multi-photo scalars."""
    feat_cols = [c for c in df_cb.columns if c not in ('cb_desc', 'cb_name')]
    X = df_cb[feat_cols].copy()
    for c in cat_cols:
        codes = {k: i for i, k in enumerate(sorted(X.iloc[tr][c].unique()))}
        X[c] = pd.Categorical(X[c].map(codes).fillna(-1).astype(int))
    Xtr, Xva = X.iloc[tr], X.iloc[va]
    out = np.zeros((len(va), 5), dtype=np.float64)
    for band in range(4):
        at_risk = speed[tr] >= band
        yb = (speed[tr][at_risk] > band).astype(int)
        clf = XGBClassifier(
            n_estimators=200, learning_rate=0.04, max_depth=4, min_child_weight=25,
            subsample=0.8, colsample_bytree=0.75, reg_lambda=5.0, reg_alpha=1.0,
            enable_categorical=True, tree_method='hist', n_jobs=8, random_state=seed + band, verbosity=0,
        ).fit(Xtr.iloc[at_risk], yb)
        out[:, band] = safe_logit(clf.predict_proba(Xva)[:, 1])
    y_bin = (speed[tr] >= 3).astype(int)
    clf_b = XGBClassifier(
        n_estimators=220, learning_rate=0.04, max_depth=4, min_child_weight=25,
        subsample=0.8, colsample_bytree=0.75, reg_lambda=5.0, reg_alpha=1.0,
        enable_categorical=True, tree_method='hist', n_jobs=8, random_state=seed + 10, verbosity=0,
    ).fit(Xtr, y_bin)
    out[:, 4] = safe_logit(clf_b.predict_proba(Xva)[:, 1])
    return out


def meta_predict(Xtr, Xva, speed_tr, seed, teacher_tr_logits=None, distill_w=0.0):
    """Calibrated 4-hazard survival + non-linear meta-stack (optionally distilled from STRICTLY inner-fold teacher)."""
    sc = StandardScaler().fit(Xtr)
    z_tr, z_va = sc.transform(Xtr), sc.transform(Xva)

    haz = np.zeros((len(Xva), 4), dtype=np.float64)
    for band in range(4):
        ar = speed_tr >= band
        yb = (speed_tr[ar] > band).astype(int)
        lr = LogisticRegression(C=0.2, max_iter=500).fit(z_tr[ar], yb)
        mlp = MLPClassifier(
            hidden_layer_sizes=(32, 16), alpha=2.5, max_iter=120, early_stopping=True,
            random_state=42 + seed * 10 + band,
        ).fit(z_tr[ar], yb)
        haz[:, band] = 0.65 * lr.predict_proba(z_va)[:, 1] + 0.35 * mlp.predict_proba(z_va)[:, 1]
    surv = survival_hazards_to_probs(haz)

    y = (speed_tr >= 3).astype(int)
    lr_b = LogisticRegression(C=0.2, max_iter=500).fit(z_tr, y).predict_proba(z_va)[:, 1]
    mlp_b = MLPClassifier(
        hidden_layer_sizes=(32, 16), alpha=2.5, max_iter=120, early_stopping=True, random_state=99 + seed,
    ).fit(z_tr, y).predict_proba(z_va)[:, 1]
    lgb_b = LGBMClassifier(
        learning_rate=0.03, n_estimators=160, num_leaves=7, min_child_samples=80,
        subsample=0.8, colsample_bytree=0.7, reg_lambda=6.0, n_jobs=4, verbosity=-1, random_state=77 + seed,
    ).fit(Xtr, y).predict_proba(Xva)[:, 1]
    direct = 0.45 * lr_b + 0.30 * mlp_b + 0.25 * lgb_b

    if teacher_tr_logits is not None and distill_w > 0.0:
        # Soft-target Ridge + MLP regression onto STRICTLY inner-fold teacher logit (zero outer-fold leakage!)
        r_dist = Ridge(alpha=150.0).fit(z_tr, teacher_tr_logits).predict(z_va)
        p_dist = expit(np.clip(r_dist, -6.0, 6.0))
        direct = (1.0 - distill_w) * direct + distill_w * p_dist

    p_s = np.clip(surv[:, 3] + surv[:, 4], 1e-6, 1 - 1e-6)
    p_f = np.clip(0.5 * p_s + 0.5 * direct, 1e-6, 1 - 1e-6)
    out = surv.copy()
    out[:, :3] *= ((1.0 - p_f) / np.maximum(1.0 - p_s, 1e-6))[:, None]
    out[:, 3:] *= (p_f / p_s)[:, None]
    return out / out.sum(axis=1, keepdims=True)


def fit_distilled_student_embeddings(emb_tr, emb_va, prof_logit_tr, prof_logit_va, teacher_tr_logits, has_tr, has_va):
    """Strictly inner-fold soft-target distillation directly onto multi-photo PE-Core embeddings."""
    out = prof_logit_va.copy()
    sc = StandardScaler().fit(emb_tr[has_tr])
    Xtr = np.column_stack([25.0 * prof_logit_tr[has_tr], sc.transform(emb_tr[has_tr])])
    Xva = np.column_stack([25.0 * prof_logit_va[has_va], sc.transform(emb_va[has_va])])
    reg = Ridge(alpha=1800.0).fit(Xtr, teacher_tr_logits[has_tr])
    out[has_va] = reg.predict(Xva)
    return expit(np.clip(out, -6.0, 6.0))


def main():
    t0 = time.time()
    print('=== TRACK 1: MULTI-PHOTO PE-CORE + CATBOOST/XGB + STRICT NESTED DISTILLATION ===', flush=True)
    rows = development_rows().reset_index(drop=True)
    speed = rows.AdoptionSpeed.to_numpy(dtype=np.int64)
    y = (speed >= 3).astype(int)
    has_photo = rows.PhotoAmt.to_numpy() > 0
    descriptions = rows.Description.fillna('').to_numpy(dtype=str)
    n = len(rows)

    with np.load(REVIEW / 'priority3_nested/oof.npz') as z:
        np.testing.assert_array_equal(z['pet'], rows.PetID.to_numpy(str))
        folds = z['folds'].astype(np.int64)
        ref_nested_52 = z['nested_browser_52mb_4bit'][:, 3] + z['nested_browser_52mb_4bit'][:, 4]
        ref_nested_98 = z['nested_browser_98mb_8bit'][:, 3] + z['nested_browser_98mb_8bit'][:, 4]
        ref_nested_5bb = z['nested_full_research_ceiling'][:, 3] + z['nested_full_research_ceiling'][:, 4]
    comp, folds_chk, dedup_stats = build_connected_components(rows)
    np.testing.assert_array_equal(folds, folds_chk)

    # Load all cached features + newly extracted Multi-Photo PE-Core (photos 1-3)
    sent_meta, label_docs = p3.extract_sentiment_and_metadata(rows)
    mp_browser = p3.extract_browser_multiphoto_features(rows, max_photos=3)
    with np.load(DEST / 'pe_multiphoto_123.npz', allow_pickle=True) as mp_pe:
        np.testing.assert_array_equal(mp_pe['pet'], rows.PetID.to_numpy(str))
        pe_mean123 = mp_pe['e_mean'].astype(np.float32)
        pe_max123 = mp_pe['e_max'].astype(np.float32)
        pe_diff123 = mp_pe['e_diff'].astype(np.float32)
        pe_scalars = mp_pe['scalars'].astype(np.float32)

    pe4 = np.load(next((REVIEW / 'encoders/int4_block128').rglob('pe_browser.npy'))).astype(np.float32)
    pe8 = np.load(REVIEW / 'encoders/pe_browser.npy').astype(np.float32)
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

    diff_ds = first_ds - all_ds
    div_norm = np.linalg.norm(diff_ds, axis=1, keepdims=True).astype(np.float32)
    sent_meta_plus = np.hstack([sent_meta, div_norm])
    vis5 = np.hstack([dino1, sig1, pe_fp32, eva1, conv1]).astype(np.float32)
    # Multi-photo PE-Core combined representation (available in browser with 0 MB extra download!)
    pe_multi_4 = np.hstack([pe4, pe_mean123, pe_diff123]).astype(np.float32)
    pe_multi_8 = np.hstack([pe8, pe_mean123, pe_diff123]).astype(np.float32)
    browser_extra_num = np.hstack([mp_browser, pe_scalars]).astype(np.float32)

    closer_npz = np.load(REVIEW / 'encoders/photo_risk.npz')
    closer_oof = np.where(has_photo, closer_npz['with_photo'], closer_npz['profile'])
    all_true = np.ones(n, dtype=bool)

    ctx = np.column_stack([
        (rows.Type == 2).to_numpy(float),
        np.log1p(rows.Age.to_numpy(float)),
        (rows.Age < 4).to_numpy(float),
        (rows.Quantity > 1).to_numpy(float),
        (rows.PhotoAmt > 0).to_numpy(float),
        np.log1p(rows.PhotoAmt.to_numpy(float)),
        (rows.Health > 1).to_numpy(float),
        pe_scalars[:, 3],   # visual diversity L2
        pe_scalars[:, 8],   # mean pairwise cosine across photos 1..3
        pe_scalars[:, 9],   # photo-1 sharpness
        pe_scalars[:, 10],  # best sharpness across photos 1..3
    ])

    BLOCKS = [
        'tab', 'mp', 'ftab', 'txt', 'vlab', 'cb', 'xgb',
        'pe4', 'pe8', 'pe_m123', 'pe_max123', 'pe_d123',
        'e5', 'all_ds', 'diff_ds', '5bb',
    ]

    def level1(tr, va, seed_base):
        b = {}
        b['tab'], b['mp'], b['ftab'], b['txt'], b['vlab'] = p3.fit_tabular_and_text_oof(
            rows, speed, descriptions, label_docs, sent_meta_plus, mp_browser, tr, va
        )
        df_cb, cat_cols, text_cols = build_rich_tabular_df(rows, tr, browser_extra_num, 'bmp')
        b['cb'] = fit_catboost_multi_targets(df_cb, cat_cols, text_cols, speed, tr, va, seed=seed_base)
        b['xgb'] = fit_xgb_multi_targets(df_cb, cat_cols, speed, tr, va, seed=seed_base + 50)
        b['pe4'] = p3.fit_embedding_multi_targets(pe4, has_photo, speed, tr, va, C=0.02)
        b['pe8'] = p3.fit_embedding_multi_targets(pe8, has_photo, speed, tr, va, C=0.02)
        b['pe_m123'] = p3.fit_embedding_multi_targets(pe_mean123, has_photo, speed, tr, va, C=0.02)
        b['pe_max123'] = p3.fit_embedding_multi_targets(pe_max123, has_photo, speed, tr, va, C=0.015)
        b['pe_d123'] = p3.fit_embedding_multi_targets(pe_diff123, has_photo, speed, tr, va, C=0.01)
        b['e5'] = p3.fit_embedding_multi_targets(e5, all_true, speed, tr, va, C=0.03)
        b['all_ds'] = p3.fit_embedding_multi_targets(all_ds, has_photo, speed, tr, va, C=0.01)
        b['diff_ds'] = p3.fit_embedding_multi_targets(diff_ds, has_photo, speed, tr, va, C=0.01)
        b['5bb'] = p3.fit_embedding_multi_targets(vis5, has_photo, speed, tr, va, C=0.005)
        return b

    ARM_BLOCKS = {
        't1_browser_52mb_photo1_plus_cb_xgb': ['tab', 'mp', 'txt', 'cb', 'xgb', 'pe4'],
        't1_browser_52mb_multiphoto_pe': ['tab', 'mp', 'txt', 'cb', 'xgb', 'pe4', 'pe_m123', 'pe_max123', 'pe_d123'],
        't1_browser_98mb_multiphoto_pe': ['tab', 'mp', 'txt', 'cb', 'xgb', 'pe8', 'pe_m123', 'pe_max123', 'pe_d123'],
        't1_offline_5bb_cb_multiphoto_ceiling': [
            'tab', 'mp', 'ftab', 'txt', 'vlab', 'cb', 'xgb',
            'pe8', 'pe_m123', 'pe_max123', 'pe_d123', 'e5', 'all_ds', 'diff_ds', '5bb',
        ],
    }

    preds = {k: np.zeros((n, 5)) for k in ARM_BLOCKS}
    preds['t1_browser_52mb_multiphoto_distilled'] = np.zeros((n, 5))
    preds['t1_browser_98mb_multiphoto_distilled'] = np.zeros((n, 5))
    preds_distill_linear_52 = np.zeros(n)

    with threadpool_limits(limits=8):
        for f in range(5):
            tr = np.where(folds != f)[0]
            va = np.where(folds == f)[0]
            ckpt = DEST / f'fold_{f}.npz'
            if ckpt.exists():
                cz = np.load(ckpt)
                for k in preds:
                    preds[k][va] = cz[k]
                preds_distill_linear_52[va] = cz['compact_linear_distilled_52mb']
                print(f'=== Outer fold {f + 1}/5 loaded from checkpoint ({time.time() - t0:.0f}s) ===', flush=True)
                continue
            inner = {k: np.zeros((n, 5)) for k in BLOCKS}
            for g in sorted(set(folds[tr])):
                itr = np.where((folds != f) & (folds != g))[0]
                iva = np.where(folds == g)[0]
                bg = level1(itr, iva, seed_base=100 * f + 20 * g)
                for k in BLOCKS:
                    inner[k][iva] = bg[k]
                print(f'  outer {f} inner {g} complete ({time.time() - t0:.0f}s)', flush=True)

            outer = level1(tr, va, seed_base=100 * f + 90)

            # Build strictly inner-fold teacher soft targets on `tr` ONLY (ZERO outer-fold leakage!)
            # Using inner-CV across the 4 folds inside `tr` so teacher_tr_logits[i] never saw row i OR outer fold f!
            t_blocks = ARM_BLOCKS['t1_offline_5bb_cb_multiphoto_ceiling']
            X_teacher_tr_all = np.hstack([inner[k][tr] for k in t_blocks] + [ctx[tr]])
            teacher_tr_probs = np.zeros(len(tr), dtype=np.float64)
            tr_folds = folds[tr]
            for g in sorted(set(tr_folds)):
                sub_tr = tr_folds != g
                sub_va = tr_folds == g
                pr_g = meta_predict(X_teacher_tr_all[sub_tr], X_teacher_tr_all[sub_va], speed[tr][sub_tr], seed=f * 10 + g)
                teacher_tr_probs[sub_va] = pr_g[:, 3] + pr_g[:, 4]
            teacher_tr_logits = safe_logit(teacher_tr_probs)

            # Standard non-distilled arms
            for arm, blocks in ARM_BLOCKS.items():
                Xtr = np.hstack([inner[k][tr] for k in blocks] + [ctx[tr]])
                Xva = np.hstack([outer[k] for k in blocks] + [ctx[va]])
                preds[arm][va] = meta_predict(Xtr, Xva, speed[tr], seed=f)

            # Strictly nested distilled browser arms (52 MB and 98 MB)
            for dist_name, base_arm in [
                ('t1_browser_52mb_multiphoto_distilled', 't1_browser_52mb_multiphoto_pe'),
                ('t1_browser_98mb_multiphoto_distilled', 't1_browser_98mb_multiphoto_pe'),
            ]:
                blocks = ARM_BLOCKS[base_arm]
                Xtr = np.hstack([inner[k][tr] for k in blocks] + [ctx[tr]])
                Xva = np.hstack([outer[k] for k in blocks] + [ctx[va]])
                preds[dist_name][va] = meta_predict(
                    Xtr, Xva, speed[tr], seed=f + 20, teacher_tr_logits=teacher_tr_logits, distill_w=0.45
                )

            # Also test compact single-step linear distilled head on (CatBoost+LGB profile + multi-photo PE-Core)
            prof_tr_l = 0.5 * inner['cb'][tr, 4] + 0.5 * inner['tab'][tr, 4]
            prof_va_l = 0.5 * outer['cb'][:, 4] + 0.5 * outer['tab'][:, 4]
            preds_distill_linear_52[va] = fit_distilled_student_embeddings(
                pe_multi_4[tr], pe_multi_4[va], prof_tr_l, prof_va_l, teacher_tr_logits, has_photo[tr], has_photo[va]
            )
            np.savez_compressed(
                ckpt,
                compact_linear_distilled_52mb=preds_distill_linear_52[va].astype(np.float32),
                **{k: preds[k][va].astype(np.float32) for k in preds},
            )
            print(f'=== Outer fold {f + 1}/5 complete & checkpointed ({time.time() - t0:.0f}s) ===', flush=True)

    # Save OOF arrays immediately BEFORE evaluation so no computation can ever be lost
    np.savez_compressed(
        DEST / 'oof.npz',
        pet=rows.PetID.to_numpy(str),
        folds=folds,
        compact_linear_distilled_52mb=preds_distill_linear_52.astype(np.float32),
        **{k: v.astype(np.float32) for k, v in preds.items()},
    )

    # Evaluate every arm cleanly
    print('\n=== TRACK 1 STRICTLY NESTED 0-LEAK RESULTS (n=12,760, 4,718 components) ===', flush=True)
    report = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'app_modified': False,
        'holdout_touched': False,
        'external_data_mixed': False,
        'dedup_stats': dedup_stats,
        'references': {
            'shipped_closer_98mb_auc': float(roc_auc_score(y, closer_oof)),
            'prev_nested_52mb_auc': float(roc_auc_score(y, ref_nested_52)),
            'prev_nested_98mb_auc': float(roc_auc_score(y, ref_nested_98)),
            'prev_nested_5bb_ceiling_auc': float(roc_auc_score(y, ref_nested_5bb)),
        },
        'arms': {},
    }

    for name, probs in preds.items():
        res = evaluate_survival(name, speed, probs, rows, closer_oof, comp)
        p_long = probs[:, 3] + probs[:, 4]
        hi = (p_long <= 0.25) | (p_long >= 0.75)
        res['pr_auc'] = float(average_precision_score(y, p_long))
        res['f1'] = float(f1_score(y, p_long >= 0.5))
        res['recall'] = float(recall_score(y, p_long >= 0.5))
        res['precision'] = float(precision_score(y, p_long >= 0.5))
        res['delta_vs_prev_nested_52mb'] = float(res['roc_auc'] - report['references']['prev_nested_52mb_auc'])
        res['delta_vs_prev_nested_5bb'] = float(res['roc_auc'] - report['references']['prev_nested_5bb_ceiling_auc'])
        res['sel_25_75'] = {
            'coverage': float(hi.mean()),
            'auc': float(roc_auc_score(y[hi], p_long[hi])),
            'accuracy': float(accuracy_score(y[hi], p_long[hi] >= 0.5)),
            'f1': float(f1_score(y[hi], p_long[hi] >= 0.5)),
        }
        report['arms'][name] = res
        s = res['subgroups']
        print(
            f"  {name:38s} | AUC={res['roc_auc']:.5f} (vs98={res['delta_auc_vs_closer']:+.5f}, "
            f"CI99=[{res['ci99_delta_auc'][0]:+.4f},{res['ci99_delta_auc'][1]:+.4f}]) | "
            f"Brier={res['brier']:.5f} | Acc={res['accuracy']*100:.2f}% | F1={res['f1']:.4f} | "
            f"K50={s['kittens_hits_50']} P50={s['puppies_hits_50']} | MS={s['malay_auc']:.3f} | PASS={res['passes_gate']}",
            flush=True,
        )

    # Also log compact linear distilled student
    a_lin = float(roc_auc_score(y, preds_distill_linear_52))
    report['compact_linear_distilled_52mb'] = {
        'roc_auc': a_lin,
        'delta_vs_shipped_98mb': float(a_lin - report['references']['shipped_closer_98mb_auc']),
        'brier': float(brier_score_loss(y, preds_distill_linear_52)),
        'accuracy': float(accuracy_score(y, preds_distill_linear_52 >= 0.5)),
        'f1': float(f1_score(y, preds_distill_linear_52 >= 0.5)),
    }
    print(f"  {'compact_linear_distilled_52mb':38s} | AUC={a_lin:.5f} (vs98={a_lin - report['references']['shipped_closer_98mb_auc']:+.5f}) | "
          f"Brier={report['compact_linear_distilled_52mb']['brier']:.5f}", flush=True)

    report['elapsed_seconds'] = round(time.time() - t0, 1)
    (DEST / 'metrics.json').write_text(json.dumps(report, indent=2, default=float), encoding='utf-8')
    np.savez_compressed(
        DEST / 'oof.npz',
        pet=rows.PetID.to_numpy(str),
        folds=folds,
        compact_linear_distilled_52mb=preds_distill_linear_52.astype(np.float32),
        **{k: v.astype(np.float32) for k, v in preds.items()},
    )
    print(f'\nSaved Track 1 results -> {DEST} in {report["elapsed_seconds"]}s', flush=True)


if __name__ == '__main__':
    main()
