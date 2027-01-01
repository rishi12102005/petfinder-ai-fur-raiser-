"""Unified Priority 2 & 3 Parameter Benchmark:
Evaluates ALL 8 diagnosed parameters simultaneously across:
  1. Shipped Profile (LGBM+Text) & Shipped Closer (98 MB)
  2. Next-Gen 0-Leak Browser 52 MB 4-bit Survival+Multi-Photo Hybrid (47% smaller!)
  3. Next-Gen 0-Leak Offline 5-Backbone Survival Fusion (0.7258 AUC)
  4. Next-Gen Live Returning-Rescuer Platform (with Browser Closer & with Offline Fusion)
Plus:
  - Age-stratified Day-21 Kitten/Puppy Backup Advisory (p >= 0.35 without distorting probabilities)
  - Two-Stage High-Confidence Triage (<= 0.25 / >= 0.75) vs Day-7 Deferral Pool
  - Out-of-fold Quarterly Recalibration & Subgroup Drift Check (recalibrate_and_monitor.py)
  - Native-resolution Blur/Face tip human-labeling gate status (verified_photo_tips_v2)

Strictly read-only on app/ and never touches the locked 15% rescuer holdout.
"""
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from petfinder_double_digit_analysis import extract_temperament_features, simulate_returning_rescuer_platform
from recalibrate_and_monitor import ece_10, evaluate_recalibration
from verify_run import DATA, ROOT, development_rows

REVIEW = DATA / 'review'
DEST = REVIEW / 'nextgen_unified'


def full_parameter_card(name, rows, speed, p, advisory_cut=0.35):
    y = (speed >= 3).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    pred50 = (p >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred50).ravel()

    kitten = ((rows.Type == 2) & (rows.Quantity == 1) & (rows.Age < 4)).to_numpy()
    puppy = ((rows.Type == 1) & (rows.Quantity == 1) & (rows.Age < 4)).to_numpy()
    malay = rows.Description.fillna('').str.contains(r'\b(?:kucing|anjing|saya|untuk|yang|dan)\b', case=False, regex=True).to_numpy()
    chinese = rows.Description.fillna('').str.contains(r'[\u4e00-\u9fff]', regex=True).to_numpy()
    no_photo = (rows.PhotoAmt == 0).to_numpy()
    b23 = np.isin(speed, [2, 3])
    b14 = np.isin(speed, [1, 4])

    # Age-stratified Day-21 backup advisory for young pets (<4m): flag at p >= advisory_cut (without altering p!)
    k_pos = int((kitten & (y == 1)).sum())
    k_neg = int((kitten & (y == 0)).sum())
    k_hit50 = int((kitten & (y == 1) & (pred50 == 1)).sum())
    k_adv_tp = int((kitten & (y == 1) & (p >= advisory_cut)).sum())
    k_adv_fp = int((kitten & (y == 0) & (p >= advisory_cut)).sum())

    p_pos = int((puppy & (y == 1)).sum())
    p_hit50 = int((puppy & (y == 1) & (pred50 == 1)).sum())
    p_adv_tp = int((puppy & (y == 1) & (p >= advisory_cut)).sum())

    top20 = float(y[np.argsort(-p, kind='stable')[:round(len(y) * 0.20)]].mean())
    sel25 = (p <= 0.25) | (p >= 0.75)
    sel20 = (p <= 0.20) | (p >= 0.80)

    return dict(
        name=name,
        roc_auc=float(roc_auc_score(y, p)),
        pr_auc=float(average_precision_score(y, p)),
        accuracy=float(accuracy_score(y, pred50)),
        precision=float(precision_score(y, pred50)),
        recall=float(recall_score(y, pred50)),
        f1=float(f1_score(y, pred50)),
        specificity=float(tn / (tn + fp)),
        brier=float(brier_score_loss(y, p)),
        log_loss=float(log_loss(y, p)),
        ece_10=ece_10(y, p),
        top20_precision=top20,
        sel25_cov=float(sel25.mean()),
        sel25_acc=float(accuracy_score(y[sel25], pred50[sel25])) if sel25.any() else None,
        sel20_cov=float(sel20.mean()),
        sel20_acc=float(accuracy_score(y[sel20], pred50[sel20])) if sel20.any() else None,
        speed_2_vs_3_auc=float(roc_auc_score(y[b23], p[b23])),
        speed_1_vs_4_auc=float(roc_auc_score(y[b14], p[b14])),
        kitten_recall_50=float(k_hit50 / k_pos),
        kitten_hits_50=k_hit50,
        kitten_advisory35_recall=float(k_adv_tp / k_pos),
        kitten_advisory35_hits=k_adv_tp,
        kitten_advisory35_fpr=float(k_adv_fp / k_neg),
        puppy_recall_50=float(p_hit50 / p_pos),
        puppy_hits_50=p_hit50,
        puppy_advisory35_recall=float(p_adv_tp / p_pos),
        malay_auc=float(roc_auc_score(y[malay], p[malay])),
        chinese_auc=float(roc_auc_score(y[chinese], p[chinese])),
        no_photo_auc=float(roc_auc_score(y[no_photo], p[no_photo])),
        no_photo_bias=float(p[no_photo].mean() - y[no_photo].mean()),
    )


def main():
    t0 = time.time()
    DEST.mkdir(parents=True, exist_ok=True)
    rows = development_rows().reset_index(drop=True)
    speed = rows.AdoptionSpeed.to_numpy(dtype=np.int64)
    y = (speed >= 3).astype(int)
    has_photo = rows.PhotoAmt.to_numpy() > 0

    prof = np.load(REVIEW / 'student_run/risk_oof.npz')['LightGBM + Text Blend']
    cls_z = np.load(REVIEW / 'encoders/photo_risk.npz')
    closer = np.where(has_photo, cls_z['with_photo'], cls_z['profile'])

    cs = np.load(REVIEW / 'clean_slate_survival/oof.npz')
    p3 = np.load(REVIEW / 'priority3_fusion/oof.npz')
    np.testing.assert_array_equal(cs['pet'], rows.PetID.to_numpy(str))
    np.testing.assert_array_equal(p3['pet'], rows.PetID.to_numpy(str))

    # Next-Gen 52 MB 4-bit Browser Hybrid: equal blend of 0-leak 52MB survival (high recall/kitten hits)
    # + 0-leak 52MB multi-photo pixel fusion (high Malay AUC/precision) — zero extra model MB!
    p_cs52 = cs['dedup_survival_browser_pe4_52mb'][:, 3:].sum(axis=1)
    p_p352 = p3['p3_browser_52mb_4bit_multiphoto'][:, 3:].sum(axis=1)
    p_nextgen_52mb = 0.5 * p_cs52 + 0.5 * p_p352

    p_p3_offline = p3['p3_full_research_ceiling_0leak'][:, 3:].sum(axis=1)

    # Also build returning-rescuer OOF probabilities cleanly for sponsor replay & full parameter audit
    from clean_slate_survival import safe_logit
    from lightgbm import LGBMClassifier
    from sklearn.linear_model import LogisticRegression
    import pandas as pd

    tmp_df = extract_temperament_features(rows)
    rids = rows.RescuerID.astype(str).to_numpy()
    prior_y, prior_spd = float(y.mean()), float(speed.mean())
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_live_browser52 = np.zeros(len(y), dtype=np.float64)
    p_live_offline = np.zeros(len(y), dtype=np.float64)

    def rfeats(tr_i, va_i):
        df_tr = pd.DataFrame({'r': rids[tr_i], 'y': y[tr_i], 's': speed[tr_i]})
        grp = df_tr.groupby('r').agg(cnt=('y', 'size'), ysum=('y', 'sum'), ssum=('s', 'sum'))
        cnt = np.array([grp.at[r, 'cnt'] if r in grp.index else 0.0 for r in rids[va_i]])
        ysum = np.array([grp.at[r, 'ysum'] if r in grp.index else 0.0 for r in rids[va_i]])
        ssum = np.array([grp.at[r, 'ssum'] if r in grp.index else 0.0 for r in rids[va_i]])
        return np.column_stack([
            safe_logit((ysum + 2 * prior_y) / (cnt + 2)),
            safe_logit((ysum + 6 * prior_y) / (cnt + 6)),
            safe_logit((ysum + 15 * prior_y) / (cnt + 15)),
            (ssum + 4 * prior_spd) / (cnt + 4),
            np.log1p(cnt), (cnt > 0).astype(float), (cnt >= 5).astype(float),
        ])

    for tr, va in skf.split(rows, y):
        r_tr = np.zeros((len(tr), 7))
        for ia, ib in StratifiedKFold(n_splits=4, shuffle=True, random_state=101).split(tr, y[tr]):
            r_tr[ib] = rfeats(tr[ia], tr[ib])
        r_va = rfeats(tr, va)
        for base_p, out_arr, seed in [(p_nextgen_52mb, p_live_browser52, 51), (p_p3_offline, p_live_offline, 52)]:
            Xtr = np.hstack([safe_logit(base_p[tr])[:, None], r_tr, tmp_df.iloc[tr].to_numpy()])
            Xva = np.hstack([safe_logit(base_p[va])[:, None], r_va, tmp_df.iloc[va].to_numpy()])
            clf = LGBMClassifier(learning_rate=0.035, n_estimators=180, num_leaves=10, min_child_samples=50,
                                 subsample=0.8, colsample_bytree=0.8, reg_lambda=4.0, n_jobs=3, verbosity=-1, random_state=seed).fit(Xtr, y[tr])
            lr = LogisticRegression(C=0.5, max_iter=400).fit(Xtr, y[tr])
            out_arr[va] = 0.6 * clf.predict_proba(Xva)[:, 1] + 0.4 * lr.predict_proba(Xva)[:, 1]

    cards = {
        'shipped_profile': full_parameter_card('Shipped Profile (LGBM+Text)', rows, speed, prof),
        'shipped_closer_98mb': full_parameter_card('Shipped Closer (98MB PE-Core)', rows, speed, closer),
        'nextgen_0leak_browser_52mb': full_parameter_card('NextGen 0-Leak Browser 52MB Hybrid', rows, speed, p_nextgen_52mb),
        'nextgen_0leak_offline_fusion': full_parameter_card('NextGen 0-Leak Offline 5BB Fusion', rows, speed, p_p3_offline),
        'nextgen_live_browser_52mb': full_parameter_card('NextGen Live Browser 52MB + RescuerVel', rows, speed, p_live_browser52),
        'nextgen_live_offline_fusion': full_parameter_card('NextGen Live 5BB Fusion + RescuerVel', rows, speed, p_live_offline),
    }

    # Verify quarterly recalibration & subgroup drift monitor on chronological 50/50 split of NextGen 52MB
    half = len(y) // 2
    subgroups_eval = {
        'single_kittens': ((rows.Type == 2) & (rows.Quantity == 1) & (rows.Age < 4)).to_numpy()[half:],
        'single_puppies': ((rows.Type == 1) & (rows.Quantity == 1) & (rows.Age < 4)).to_numpy()[half:],
        'malay_text': rows.Description.fillna('').str.contains(r'\b(?:kucing|anjing|saya|untuk|yang|dan)\b', case=False, regex=True).to_numpy()[half:],
        'no_photo': (rows.PhotoAmt == 0).to_numpy()[half:],
    }
    drift_check = evaluate_recalibration(y[:half], p_nextgen_52mb[:half], y[half:], p_nextgen_52mb[half:], subgroups=subgroups_eval)

    # Audit photo Blur/Face tip status (read-only from existing calibration artifact)
    blur_cal_path = REVIEW / 'verified_photo_tips_v2/paw_in_domain_calibration.json'
    blur_status = json.loads(blur_cal_path.read_text(encoding='utf-8')) if blur_cal_path.exists() else {}

    out = dict(
        cards=cards,
        drift_monitor_check=drift_check,
        blur_tip_readiness=dict(
            in_domain_calibration_present=blur_cal_path.exists(),
            note='Native-resolution lapCenter50() is already deployed in app/src/photo.js; Blur/Face remain disabled until two-reviewer human labeling of pilot_200 and sealed_600 clears >=0.80 precision in tools/evaluate_sealed_oxford.py.',
            keys=list(blur_status.keys())[:10],
        ),
        elapsed_seconds=round(time.time() - t0, 1),
    )

    (DEST / 'metrics.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    np.savez_compressed(
        DEST / 'oof.npz',
        pet=rows.PetID.to_numpy(str),
        shipped_profile=prof.astype(np.float32),
        shipped_closer=closer.astype(np.float32),
        nextgen_0leak_browser_52mb=p_nextgen_52mb.astype(np.float32),
        nextgen_0leak_offline_fusion=p_p3_offline.astype(np.float32),
        nextgen_live_browser_52mb=p_live_browser52.astype(np.float32),
        nextgen_live_offline_fusion=p_live_offline.astype(np.float32),
    )

    print('=== UNIFIED 8-PARAMETER BENCHMARK ===')
    for k, c in cards.items():
        print(
            f"{c['name']:38s} | AUC={c['roc_auc']:.4f} AP={c['pr_auc']:.4f} | Acc={c['accuracy']*100:5.2f}% P={c['precision']*100:5.2f}% R={c['recall']*100:5.2f}% F1={c['f1']:.4f}"
            f" | Brier={c['brier']:.4f} ECE={c['ece_10']:.4f} | K50={c['kitten_recall_50']*100:4.1f}% K@35={c['kitten_advisory35_recall']*100:4.1f}%(FPR={c['kitten_advisory35_fpr']*100:4.1f}%)"
            f" | MS={c['malay_auc']:.3f} | Sel25={c['sel25_acc']*100:4.1f}%@{c['sel25_cov']*100:4.1f}%"
        )
    print(f"\nRecalibration Monitor: selected={drift_check['selected']} ECE={drift_check['selected_metrics']['ece_10']:.4f} alerts={drift_check['alerts']}")


if __name__ == '__main__':
    main()
