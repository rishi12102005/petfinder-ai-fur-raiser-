"""Leak-free (properly nested) re-run of the Priority-3 fusion stack.

Problem fixed: in priority3_fusion.py the level-1 OOF features f_* are built once with the
outer folds, and the meta model for outer fold f is then trained on f_*[folds != f]. Those
training rows were predicted by level-1 models that were fitted on data INCLUDING fold f's
labels -> indirect label path into the held-out fold.

Here, for every outer fold f the level-1 features for the outer-training rows are rebuilt
with an inner loop over the remaining 4 folds (level-1 models never see fold f), while the
outer-validation features come from level-1 models fitted on all outer-training rows.
Folds are the same connected-component 0-leak folds.

Output: data/review/priority3_nested/{metrics.json,oof.npz}
"""
import json
import time

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import priority3_fusion as p3
from clean_slate_survival import build_connected_components, evaluate_survival, survival_hazards_to_probs
from verify_run import development_rows

REVIEW = p3.REVIEW
DEST = REVIEW / 'priority3_nested'
BLOCKS = ['tab', 'mp', 'ftab', 'txt', 'vlab', 'pe4', 'pe8', 'e5', 'all_ds', 'diff_ds', '5bb']
ARMS = {
    'nested_browser_6mb': ['tab', 'mp', 'txt'],
    'nested_browser_52mb_4bit': ['tab', 'mp', 'txt', 'pe4'],
    'nested_browser_98mb_8bit': ['tab', 'mp', 'txt', 'pe8'],
    'nested_full_research_ceiling': ['tab', 'mp', 'ftab', 'txt', 'vlab', 'pe8', 'e5', 'all_ds', 'diff_ds', '5bb'],
}


def meta_predict(Xtr, Xva, speed_tr, seed):
    sc = StandardScaler().fit(Xtr)
    z_tr, z_va = sc.transform(Xtr), sc.transform(Xva)
    haz = np.zeros((len(Xva), 4))
    for band in range(4):
        ar = speed_tr >= band
        yb = (speed_tr[ar] > band).astype(int)
        lr = LogisticRegression(C=0.2, max_iter=500).fit(z_tr[ar], yb)
        mlp = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=2.0, max_iter=120, early_stopping=True,
                            random_state=42 + seed * 10 + band).fit(z_tr[ar], yb)
        haz[:, band] = 0.65 * lr.predict_proba(z_va)[:, 1] + 0.35 * mlp.predict_proba(z_va)[:, 1]
    surv = survival_hazards_to_probs(haz)
    y = (speed_tr >= 3).astype(int)
    lr_b = LogisticRegression(C=0.2, max_iter=500).fit(z_tr, y).predict_proba(z_va)[:, 1]
    mlp_b = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=2.0, max_iter=120, early_stopping=True,
                          random_state=99 + seed).fit(z_tr, y).predict_proba(z_va)[:, 1]
    lgb_b = LGBMClassifier(learning_rate=0.03, n_estimators=160, num_leaves=7, min_child_samples=80,
                           subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0, n_jobs=3, verbosity=-1,
                           random_state=77 + seed).fit(Xtr, y).predict_proba(Xva)[:, 1]
    direct = 0.45 * lr_b + 0.30 * mlp_b + 0.25 * lgb_b
    p_s = np.clip(surv[:, 3] + surv[:, 4], 1e-6, 1 - 1e-6)
    p_f = np.clip(0.5 * p_s + 0.5 * direct, 1e-6, 1 - 1e-6)
    out = surv.copy()
    out[:, :3] *= ((1 - p_f) / np.maximum(1 - p_s, 1e-6))[:, None]
    out[:, 3:] *= (p_f / p_s)[:, None]
    return out / out.sum(axis=1, keepdims=True)


def main():
    t0 = time.time()
    DEST.mkdir(parents=True, exist_ok=True)
    rows = development_rows().reset_index(drop=True)
    speed = rows.AdoptionSpeed.to_numpy(dtype=np.int64)
    has_photo = rows.PhotoAmt.to_numpy() > 0
    descriptions = rows.Description.fillna('').to_numpy(dtype=str)
    with np.load(REVIEW / 'clean_slate_survival/oof.npz') as z:
        np.testing.assert_array_equal(z['pet'], rows.PetID.to_numpy(str))
        folds = z['folds'].astype(np.int64)
    comp, folds_check, dedup_stats = build_connected_components(rows)
    np.testing.assert_array_equal(folds, folds_check)

    sent_meta, label_docs = p3.extract_sentiment_and_metadata(rows)
    mp_browser = p3.extract_browser_multiphoto_features(rows, max_photos=3)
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
    diff_ds = first_ds - all_ds
    div_norm = np.linalg.norm(diff_ds, axis=1, keepdims=True).astype(np.float32)
    sent_meta_plus = np.hstack([sent_meta, div_norm])
    vis5 = np.hstack([dino1, sig1, pe_fp32, eva1, conv1]).astype(np.float32)
    closer_npz = np.load(REVIEW / 'encoders/photo_risk.npz')
    closer_oof = np.where(has_photo, closer_npz['with_photo'], closer_npz['profile'])
    all_true = np.ones(len(rows), dtype=bool)
    n = len(rows)

    def level1(tr, va):
        """All level-1 blocks for rows `va`, with level-1 models fitted on rows `tr` only."""
        b = {}
        b['tab'], b['mp'], b['ftab'], b['txt'], b['vlab'] = p3.fit_tabular_and_text_oof(
            rows, speed, descriptions, label_docs, sent_meta_plus, mp_browser, tr, va)
        b['pe4'] = p3.fit_embedding_multi_targets(pe4, has_photo, speed, tr, va, C=0.02)
        b['pe8'] = p3.fit_embedding_multi_targets(pe8, has_photo, speed, tr, va, C=0.02)
        b['e5'] = p3.fit_embedding_multi_targets(e5, all_true, speed, tr, va, C=0.03)
        b['all_ds'] = p3.fit_embedding_multi_targets(all_ds, has_photo, speed, tr, va, C=0.01)
        b['diff_ds'] = p3.fit_embedding_multi_targets(diff_ds, has_photo, speed, tr, va, C=0.01)
        b['5bb'] = p3.fit_embedding_multi_targets(vis5, has_photo, speed, tr, va, C=0.005)
        return b

    ctx = np.column_stack([
        (rows.Type == 2).to_numpy(float), np.log1p(rows.Age.to_numpy(float)), (rows.Age < 4).to_numpy(float),
        (rows.Quantity > 1).to_numpy(float), (rows.PhotoAmt > 0).to_numpy(float),
        np.log1p(rows.PhotoAmt.to_numpy(float)), (rows.Health > 1).to_numpy(float)])

    preds = {a: np.zeros((n, 5)) for a in ARMS}
    with threadpool_limits(limits=3):
        for f in range(5):
            tr = np.where(folds != f)[0]
            va = np.where(folds == f)[0]
            inner = {k: np.zeros((n, 5)) for k in BLOCKS}  # only rows of tr get filled
            for g in sorted(set(folds[tr])):
                itr = np.where((folds != f) & (folds != g))[0]
                iva = np.where(folds == g)[0]
                bg = level1(itr, iva)
                for k in BLOCKS:
                    inner[k][iva] = bg[k]
                print(f'outer {f} inner {g} done ({time.time() - t0:.0f}s)', flush=True)
            outer = level1(tr, va)  # level-1 fitted on the whole outer-train, scored on held-out fold
            for arm, blocks in ARMS.items():
                Xtr = np.hstack([inner[k][tr] for k in blocks] + [ctx[tr]])
                Xva = np.hstack([outer[k] for k in blocks] + [ctx[va]])
                preds[arm][va] = meta_predict(Xtr, Xva, speed[tr], f)
            print(f'=== outer fold {f} complete ({time.time() - t0:.0f}s)', flush=True)

    report = {'dedup_stats': dedup_stats, 'note': 'Properly nested stacking; level-1 never sees outer-val labels.',
              'arms': {}}
    y = (speed >= 3).astype(int)
    for arm, probs in preds.items():
        res = evaluate_survival(arm, speed, probs, rows, closer_oof, comp)
        report['arms'][arm] = res
        print(f"{arm:32s} AUC={res['roc_auc']:.5f} d_vs_closer={res['delta_auc_vs_closer']:+.5f} "
              f"CI99={res['ci99_delta_auc']} Brier={res['brier']:.5f} gate={res['passes_gate']}", flush=True)
    (DEST / 'metrics.json').write_text(json.dumps(report, indent=2, default=float), encoding='utf-8')
    np.savez_compressed(DEST / 'oof.npz', pet=rows.PetID.to_numpy(str), folds=folds,
                        **{k: v.astype(np.float32) for k, v in preds.items()})
    print(f'saved in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
