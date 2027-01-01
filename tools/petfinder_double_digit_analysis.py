"""Double-Digit Lever Analysis on Real Malaysian PetFinder.my Development Data (12,760 rows):
  - Lever 4: Two-Stage Operational Triage (Day-0 High-Confidence vs Day-7 Deferral, Fast-vs-Stuck, Top-K)
  - Lever 3: Structured Temperament / Behavioral / Medical Indicators extracted from descriptions
  - Lever 2A: Live Platform Returning-Rescuer Historical Velocity Simulation (strictly out-of-fold
              leave-other-listings-out within returning rescuers; explicitly contrasted against
              unseen-rescuer cold-start CV!)

Never touches the locked 15% rescuer holdout and never modifies app/ files.
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from clean_slate_survival import ece_10, safe_logit
from verify_run import DATA, development_rows

REVIEW = DATA / 'review'
DEST = REVIEW / 'double_digit_analysis'

TEMPERAMENT_PATTERNS = {
    'good_kids': r'\b(?:kid|kids|child|children|family|budak|kanak)\b',
    'good_pets': r'\b(?:other (?:dogs|cats|pets)|friendly with (?:dogs|cats)|gets along)\b',
    'manja_friendly': r'\b(?:manja|friendly|affectionate|sweet|gentle|cuddly|loving|playful|aktif|jinak|mesra)\b',
    'shy_fearful': r'\b(?:shy|timid|scared|fearful|nervous|trauma|abused|takut|pemalu)\b',
    'trained': r'\b(?:toilet|litter|potty|house)\s*[- ]?trained\b|\bpee\s*pad\b|\bleash\b',
    'urgent_emergency': r'\b(?:urgent|emergency|immediately|asap|segera|kecemasan|deadline|put to sleep|euthan)\b',
    'severe_medical': r'\b(?:blind|deaf|paralyz|amput|three[- ]leg|3[- ]leg|tumor|cancer|parvo|distemper|fip|fiv|felv|mange|kurap|patah)\b',
    'foster_boarding': r'\b(?:foster|boarding|shelter|pound|dbkl|mbpj|mpsj|clinic|vet)\b',
    'indoor_condition': r'\b(?:indoor only|indoors|strictly indoor|dalam rumah|spay agreement|adoption contract)\b',
    'breed_special': r'\b(?:purebred|pedigree|imported|persian|siamese|poodle|shih tzu|husky|golden retriever|beagle|ragdoll|british shorthair)\b',
}


def extract_temperament_features(rows):
    desc = rows.Description.fillna('').astype(str)
    cols = {}
    for k, pat in TEMPERAMENT_PATTERNS.items():
        cols[f'tmp_{k}'] = desc.str.contains(pat, case=False, regex=True).astype(np.float32).to_numpy()
    return pd.DataFrame(cols)


def eval_suite(name, y, speed, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    pred = (p >= 0.5).astype(int)
    b14 = np.isin(speed, [1, 4])
    b23 = np.isin(speed, [2, 3])
    res = dict(
        name=name,
        n=int(len(y)),
        roc_auc=float(roc_auc_score(y, p)),
        brier=float(brier_score_loss(y, p)),
        ece_10=ece_10(y, p),
        accuracy=float((pred == y).mean()),
        speed_1_vs_4_auc=float(roc_auc_score(y[b14], p[b14])),
        speed_2_vs_3_auc=float(roc_auc_score(y[b23], p[b23])),
        topk={},
        selective={},
    )
    order = np.argsort(-p, kind='stable')
    for pct in (10, 20, 30):
        k = round(len(y) * pct / 100)
        res['topk'][f'top_{pct}pct'] = dict(n=int(k), precision=float(y[order[:k]].mean()))
    for lo in (0.30, 0.28, 0.25, 0.20):
        hi = round(1.0 - lo, 2)
        m = (p <= lo) | (p >= hi)
        res['selective'][f'{int(lo*100)}_{int(hi*100)}'] = dict(
            n=int(m.sum()),
            coverage=float(m.mean()),
            accuracy=float((pred[m] == y[m]).mean()) if m.any() else None,
            deferred_accuracy=float((pred[~m] == y[~m]).mean()) if (~m).any() else None,
        )
    return res


def simulate_returning_rescuer_platform(rows, speed, base_p_browser, base_p_ceiling, tmp_df):
    """Simulate a LIVE platform (like PetFinder.my) where returning shelters/rescuers post
    new pets over time. Uses strictly out-of-fold 5-fold StratifiedKFold so a listing NEVER
    uses its own outcome in its rescuer's historical statistics!
    New/1-listing rescuers naturally fall back to the global prior (cold start).
    """
    y = (speed >= 3).astype(int)
    rids = rows.RescuerID.astype(str).to_numpy()
    counts_all = pd.Series(rids).value_counts()
    is_repeat_2 = np.array([counts_all[r] >= 2 for r in rids])
    is_repeat_5 = np.array([counts_all[r] >= 5 for r in rids])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_browser_ret = np.zeros(len(y), dtype=np.float64)
    p_ceiling_ret = np.zeros(len(y), dtype=np.float64)
    p_rescuer_only = np.zeros(len(y), dtype=np.float64)

    # Prior smoothing strengths
    prior_y = float(y.mean())
    prior_spd = float(speed.mean())

    def rescuer_feats(tr_idx, target_idx):
        tr_r = rids[tr_idx]
        tr_y = y[tr_idx]
        tr_s = speed[tr_idx]
        tr_is_cat = (rows.Type.to_numpy()[tr_idx] == 2)

        df_tr = pd.DataFrame({'r': tr_r, 'y': tr_y, 's': tr_s, 'cat': tr_is_cat})
        grp = df_tr.groupby('r').agg(cnt=('y', 'size'), y_sum=('y', 'sum'), s_sum=('s', 'sum'), cat_sum=('cat', 'sum'))
        # Multiple Bayesian smoothing strengths (m=2, m=5, m=15) + volume + species-specific velocity
        cnt = np.array([grp.at[r, 'cnt'] if r in grp.index else 0.0 for r in rids[target_idx]])
        ysum = np.array([grp.at[r, 'y_sum'] if r in grp.index else 0.0 for r in rids[target_idx]])
        ssum = np.array([grp.at[r, 's_sum'] if r in grp.index else 0.0 for r in rids[target_idx]])
        # Empirical Bayes shrunk rates
        rate_m2 = (ysum + 2.0 * prior_y) / (cnt + 2.0)
        rate_m6 = (ysum + 6.0 * prior_y) / (cnt + 6.0)
        rate_m15 = (ysum + 15.0 * prior_y) / (cnt + 15.0)
        spd_m4 = (ssum + 4.0 * prior_spd) / (cnt + 4.0)
        has_hist = (cnt > 0).astype(np.float64)
        return np.column_stack([
            safe_logit(rate_m2), safe_logit(rate_m6), safe_logit(rate_m15),
            spd_m4, np.log1p(cnt), has_hist,
            (cnt >= 5).astype(np.float64),
        ])

    for tr, va in skf.split(rows, y):
        # Compute strictly out-of-fold rescuer features INSIDE tr using inner 4-fold so meta-model never overfits!
        r_tr = np.zeros((len(tr), 7), dtype=np.float64)
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=101)
        for ia, ib in inner.split(tr, y[tr]):
            r_tr[ib] = rescuer_feats(tr[ia], tr[ib])
        r_va = rescuer_feats(tr, va)

        # 1. Rescuer historical velocity ALONE (no animal features!)
        clf_r = LGBMClassifier(
            learning_rate=0.04, n_estimators=120, num_leaves=7, min_child_samples=50,
            reg_lambda=5.0, n_jobs=3, verbosity=-1, random_state=42
        ).fit(r_tr, y[tr])
        p_rescuer_only[va] = clf_r.predict_proba(r_va)[:, 1]

        # 2. Shipped Browser Day-0 + Returning-Rescuer Velocity + Temperament tags
        Xb_tr = np.hstack([safe_logit(base_p_browser[tr])[:, None], r_tr, tmp_df.iloc[tr].to_numpy()])
        Xb_va = np.hstack([safe_logit(base_p_browser[va])[:, None], r_va, tmp_df.iloc[va].to_numpy()])
        clf_b = LGBMClassifier(
            learning_rate=0.035, n_estimators=180, num_leaves=10, min_child_samples=50,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=4.0, n_jobs=3, verbosity=-1, random_state=43
        ).fit(Xb_tr, y[tr])
        lr_b = LogisticRegression(C=0.5, max_iter=400).fit(Xb_tr, y[tr])
        p_browser_ret[va] = 0.6 * clf_b.predict_proba(Xb_va)[:, 1] + 0.4 * lr_b.predict_proba(Xb_va)[:, 1]

        # 3. 0-Leak Multimodal Ceiling + Returning-Rescuer Velocity + Temperament tags
        Xc_tr = np.hstack([safe_logit(base_p_ceiling[tr])[:, None], r_tr, tmp_df.iloc[tr].to_numpy()])
        Xc_va = np.hstack([safe_logit(base_p_ceiling[va])[:, None], r_va, tmp_df.iloc[va].to_numpy()])
        clf_c = LGBMClassifier(
            learning_rate=0.035, n_estimators=180, num_leaves=10, min_child_samples=50,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=4.0, n_jobs=3, verbosity=-1, random_state=44
        ).fit(Xc_tr, y[tr])
        lr_c = LogisticRegression(C=0.5, max_iter=400).fit(Xc_tr, y[tr])
        p_ceiling_ret[va] = 0.6 * clf_c.predict_proba(Xc_va)[:, 1] + 0.4 * lr_c.predict_proba(Xc_va)[:, 1]

    return {
        'repeat_rescuer_2plus_share': float(is_repeat_2.mean()),
        'repeat_rescuer_5plus_share': float(is_repeat_5.mean()),
        'rescuer_velocity_only_all': eval_suite('rescuer_velocity_only_all', y, speed, p_rescuer_only),
        'browser_plus_rescuer_velocity_all': eval_suite('browser_plus_rescuer_velocity_all', y, speed, p_browser_ret),
        'ceiling_plus_rescuer_velocity_all': eval_suite('ceiling_plus_rescuer_velocity_all', y, speed, p_ceiling_ret),
        'ceiling_plus_rescuer_velocity_repeat2plus': eval_suite(
            'ceiling_plus_rescuer_velocity_repeat2plus', y[is_repeat_2], speed[is_repeat_2], p_ceiling_ret[is_repeat_2]
        ),
        'ceiling_plus_rescuer_velocity_repeat5plus': eval_suite(
            'ceiling_plus_rescuer_velocity_repeat5plus', y[is_repeat_5], speed[is_repeat_5], p_ceiling_ret[is_repeat_5]
        ),
    }


def main():
    t0 = time.time()
    DEST.mkdir(parents=True, exist_ok=True)
    rows = development_rows().reset_index(drop=True)
    speed = rows.AdoptionSpeed.to_numpy(dtype=np.int64)
    y = (speed >= 3).astype(int)
    has_photo = rows.PhotoAmt.to_numpy() > 0

    closer_npz = np.load(REVIEW / 'encoders/photo_risk.npz')
    closer_oof = np.where(has_photo, closer_npz['with_photo'], closer_npz['profile'])

    with np.load(REVIEW / 'priority3_fusion/oof.npz') as z:
        np.testing.assert_array_equal(z['pet'], rows.PetID.to_numpy(str))
        p3_probs = z['p3_full_research_ceiling_0leak']
        p3_oof = p3_probs[:, 3] + p3_probs[:, 4]

    tmp_df = extract_temperament_features(rows)

    with threadpool_limits(limits=3):
        report = dict(
            lever4_unseen_rescuer_triage=dict(
                shipped_closer=eval_suite('shipped_closer_unseen_rescuer', y, speed, closer_oof),
                p3_ceiling_0leak=eval_suite('p3_ceiling_0leak_unseen_rescuer', y, speed, p3_oof),
            ),
            lever2a_returning_rescuer_platform=simulate_returning_rescuer_platform(
                rows, speed, closer_oof, p3_oof, tmp_df
            ),
            temperament_prevalence={c: round(float(tmp_df[c].mean()), 4) for c in tmp_df.columns},
            elapsed_seconds=round(time.time() - t0, 1),
        )

    (DEST / 'petfinder_levers.json').write_text(json.dumps(report, indent=2), encoding='utf-8')

    print('=== PETFINDER.MY DOUBLE-DIGIT LEVER ANALYSIS (12,760 DEV ROWS) ===')
    for k, m in report['lever4_unseen_rescuer_triage'].items():
        s25 = m['selective']['25_75']
        s20 = m['selective']['20_80']
        print(f"[Unseen Rescuer] {k:20s} | AUC={m['roc_auc']:.4f} | Acc={m['accuracy']*100:.1f}% | 1v4={m['speed_1_vs_4_auc']:.4f} | Top20={m['topk']['top_20pct']['precision']*100:.1f}% | Sel25/75={s25['accuracy']*100:.1f}%@{s25['coverage']*100:.1f}% | Sel20/80={s20['accuracy']*100:.1f}%@{s20['coverage']*100:.1f}%")

    ret = report['lever2a_returning_rescuer_platform']
    print(f"\nRepeat Rescuer Share on PetFinder.my: >=2 listings = {ret['repeat_rescuer_2plus_share']*100:.1f}% | >=5 listings = {ret['repeat_rescuer_5plus_share']*100:.1f}%")
    for k in ('rescuer_velocity_only_all', 'browser_plus_rescuer_velocity_all', 'ceiling_plus_rescuer_velocity_all', 'ceiling_plus_rescuer_velocity_repeat2plus', 'ceiling_plus_rescuer_velocity_repeat5plus'):
        m = ret[k]
        s25 = m['selective']['25_75']
        s20 = m['selective']['20_80']
        print(f"[Live Platform]  {k:41s} | AUC={m['roc_auc']:.4f} | Acc={m['accuracy']*100:.1f}% | 1v4={m['speed_1_vs_4_auc']:.4f} | 2v3={m['speed_2_vs_3_auc']:.4f} | Top20={m['topk']['top_20pct']['precision']*100:.1f}% | Sel25/75={s25['accuracy']*100:.1f}%@{s25['coverage']*100:.1f}% | Sel20/80={s20['accuracy']*100:.1f}%@{s20['coverage']*100:.1f}%")


if __name__ == '__main__':
    main()
