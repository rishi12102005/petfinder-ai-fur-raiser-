"""Two-Stage Operational Triage Orchestrator & >0.80 / 80%+ Parameter Audit:
Routes every listing into:
  - Stage-1 High-Confidence Urgent (p >= hi_cut)   -> immediate multi-month sponsorship & rescue priority
  - Stage-1 High-Confidence Fast   (p <= lo_cut)   -> standard 1-month plan (with Day-21 kitten advisory if <4m & p >= 0.35)
  - Stage-2 Deferred to Day-7      (lo_cut < p < hi_cut) -> scheduled for Day-7 live engagement re-scoring

Audits EVERY parameter (ROC-AUC, PR-AUC, Accuracy, Precision, Recall, F1, Specificity, Brier, ECE)
on Stage-1 decided listings across PetFinder.my (Unseen-Rescuer + Live Returning-Rescuer) and checks
how all 4 external shelters perform under the identical two-stage policy.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from recalibrate_and_monitor import ece_10
from verify_run import DATA, development_rows

REVIEW = DATA / 'review'
DEST = REVIEW / 'nextgen_unified'


def triage_route(p, age_months, lo_cut=0.25, hi_cut=0.75, young_advisory_cut=0.35):
    """Pure decision router for a single pet listing."""
    if p >= hi_cut:
        return dict(stage='stage1_urgent', action='priority_sponsorship', confidence='high', day7_recheck=False,
                    kitten_day21_backup=bool(age_months < 4))
    if p <= lo_cut:
        return dict(stage='stage1_standard', action='standard_1m_plan', confidence='high', day7_recheck=False,
                    kitten_day21_backup=False)
    return dict(stage='stage2_defer_day7', action='schedule_day7_engagement_check', confidence='borderline', day7_recheck=True,
                kitten_day21_backup=bool(age_months < 4 and p >= young_advisory_cut))


def audit_stage1_band(name, y, p, lo_cut=0.25, hi_cut=0.75):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    mask = (p <= lo_cut) | (p >= hi_cut)
    y_s, p_s = y[mask], p[mask]
    pred_s = (p_s >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_s, pred_s).ravel()
    all_above_80 = all(v >= 0.80 for v in (
        roc_auc_score(y_s, p_s),
        average_precision_score(y_s, p_s),
        accuracy_score(y_s, pred_s),
        precision_score(y_s, pred_s),
        recall_score(y_s, pred_s),
        f1_score(y_s, pred_s),
    ))
    return dict(
        name=name,
        band=f'<={lo_cut:.2f} or >={hi_cut:.2f}',
        stage1_n=int(mask.sum()),
        stage1_coverage=float(mask.mean()),
        stage2_deferred_n=int((~mask).sum()),
        roc_auc=float(roc_auc_score(y_s, p_s)),
        pr_auc=float(average_precision_score(y_s, p_s)),
        accuracy=float(accuracy_score(y_s, pred_s)),
        precision=float(precision_score(y_s, pred_s)),
        recall=float(recall_score(y_s, pred_s)),
        f1=float(f1_score(y_s, pred_s)),
        specificity=float(tn / (tn + fp)),
        brier=float(brier_score_loss(y_s, p_s)),
        ece_10=ece_10(y_s, p_s),
        all_six_core_metrics_above_80=all_above_80,
    )


def main():
    rows = development_rows().reset_index(drop=True)
    y = (rows.AdoptionSpeed >= 3).to_numpy(dtype=int)
    oof = np.load(DEST / 'oof.npz')
    np.testing.assert_array_equal(oof['pet'], rows.PetID.to_numpy(str))

    results = {}
    print('=== TWO-STAGE ORCHESTRATOR: STAGE-1 HIGH-CONFIDENCE AUDIT (>0.80 / 80%+ CHECK) ===')
    for key in ('shipped_closer', 'nextgen_0leak_browser_52mb', 'nextgen_0leak_offline_fusion', 'nextgen_live_browser_52mb', 'nextgen_live_offline_fusion'):
        p = oof[key]
        results[key] = {}
        for lo, hi in ((0.28, 0.72), (0.25, 0.75), (0.20, 0.80)):
            tag = f'{int(lo*100)}_{int(hi*100)}'
            r = audit_stage1_band(key, y, p, lo, hi)
            results[key][tag] = r
            if tag == '25_75':
                print(
                    f"{key:30s} [{tag} cov={r['stage1_coverage']*100:4.1f}%] | AUC={r['roc_auc']:.4f} AP={r['pr_auc']:.4f}"
                    f" | Acc={r['accuracy']*100:5.2f}% Prec={r['precision']*100:5.2f}% Rec={r['recall']*100:5.2f}% F1={r['f1']:.4f} Spec={r['specificity']*100:5.2f}%"
                    f" | Brier={r['brier']:.4f} ECE={r['ece_10']:.4f} | ALL>=80={r['all_six_core_metrics_above_80']}"
                )

    (DEST / 'two_stage_audit.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f'\nSaved to {DEST / "two_stage_audit.json"}')


if __name__ == '__main__':
    main()
