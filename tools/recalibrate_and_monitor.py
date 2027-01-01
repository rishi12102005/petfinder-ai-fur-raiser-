"""Quarterly Rolling Recalibration & Subgroup Drift Monitor for Track 2 Prospective Cohorts.

Fits strictly out-of-fold / held-out temperature scaling (logistic calibration in logit space)
and isotonic regression, checks global ECE (< 0.03 gate) and subgroup calibration drift
(kittens, puppies, Malay, Chinese, no-photo — bias < 3%), and emits a JSON health report.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

CLIP_EPS = 1e-6


def ece_10(y, p):
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), CLIP_EPS, 1.0 - CLIP_EPS)
    bins = np.minimum((p * 10).astype(int), 9)
    return float(np.abs(np.bincount(bins, weights=y - p, minlength=10)).sum() / len(y))


def fit_temperature_scaler(y_cal, p_cal):
    """Fit exact convex 2-parameter Platt/temperature scaling a * logit(p) + b."""
    z = logit(np.clip(np.asarray(p_cal, dtype=float), CLIP_EPS, 1.0 - CLIP_EPS))[:, None]
    y = np.asarray(y_cal, dtype=int)
    clf = LogisticRegression(C=100.0, solver='lbfgs', max_iter=500).fit(z, y)
    return {'scale': float(clf.coef_[0, 0]), 'bias': float(clf.intercept_[0])}


def apply_temperature_scaler(p, params):
    z = logit(np.clip(np.asarray(p, dtype=float), CLIP_EPS, 1.0 - CLIP_EPS))
    return expit(params['scale'] * z + params['bias'])


def evaluate_recalibration(y_cal, p_cal, y_eval, p_eval, subgroups=None, ece_limit=0.03, bias_limit=0.03):
    """Fit temperature & isotonic recalibrators strictly on (y_cal, p_cal), evaluate on held-out (y_eval, p_eval)."""
    y_eval = np.asarray(y_eval, dtype=int)
    p_eval = np.clip(np.asarray(p_eval, dtype=float), CLIP_EPS, 1.0 - CLIP_EPS)

    temp_params = fit_temperature_scaler(y_cal, p_cal)
    p_temp = apply_temperature_scaler(p_eval, temp_params)

    iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds='clip').fit(p_cal, y_cal)
    p_iso = np.clip(iso.predict(p_eval), CLIP_EPS, 1.0 - CLIP_EPS)

    def summarize(probs):
        return dict(
            roc_auc=float(roc_auc_score(y_eval, probs)) if len(np.unique(y_eval)) == 2 else None,
            brier=float(brier_score_loss(y_eval, probs)),
            log_loss=float(log_loss(y_eval, probs, labels=[0, 1])),
            ece_10=ece_10(y_eval, probs),
            mean_pred=float(np.mean(probs)),
            mean_obs=float(np.mean(y_eval)),
            bias=float(np.mean(probs) - np.mean(y_eval)),
        )

    raw_s = summarize(p_eval)
    temp_s = summarize(p_temp)
    iso_s = summarize(p_iso)

    # Preselect Platt scaling. The final period is used for reporting only.
    best_name, best_p, best_s = 'temperature', p_temp, temp_s

    subgroup_report = {}
    alerts = []
    if best_s['ece_10'] > ece_limit:
        alerts.append(f"Global ECE {best_s['ece_10']:.4f} exceeds {ece_limit:.2f} drift threshold.")
    if subgroups:
        for sg_name, mask in subgroups.items():
            m = np.asarray(mask, dtype=bool)
            if m.sum() < 20:
                continue
            sg_bias = float(best_p[m].mean() - y_eval[m].mean())
            sg_ece = ece_10(y_eval[m], best_p[m])
            subgroup_report[sg_name] = dict(
                n=int(m.sum()),
                obs_rate=float(y_eval[m].mean()),
                pred_rate=float(best_p[m].mean()),
                bias=sg_bias,
                ece_10=sg_ece,
                roc_auc=float(roc_auc_score(y_eval[m], best_p[m])) if len(np.unique(y_eval[m])) == 2 else None,
            )
            if abs(sg_bias) > bias_limit:
                alerts.append(f"Subgroup '{sg_name}' bias {sg_bias:+.3f} exceeds ±{bias_limit:.2f}.")

    return dict(
        n_cal=int(len(y_cal)),
        n_eval=int(len(y_eval)),
        temperature_params=temp_params,
        raw=raw_s,
        temperature=temp_s,
        isotonic=iso_s,
        selected=best_name,
        selected_metrics=best_s,
        subgroups=subgroup_report,
        alerts=alerts,
        healthy=len(alerts) == 0,
    )


def main():
    parser = argparse.ArgumentParser(description='Quarterly rolling recalibration & subgroup drift monitor.')
    parser.add_argument('features_jsonl', type=Path, help='Prospective evaluation features JSONL (from prospective.py evaluate)')
    parser.add_argument('--cal-frac', type=float, default=0.5, help='Chronological fraction used for fitting recalibrator')
    parser.add_argument('--out', type=Path, help='Optional path to write JSON report')
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.features_jsonl.read_text(encoding='utf-8').splitlines() if line.strip()]
    rows.sort(key=lambda r: r['published'])
    cut = max(10, int(len(rows) * args.cal_frac))
    cal_rows, eval_rows = rows[:cut], rows[cut:]
    report = evaluate_recalibration(
        [r['y'] for r in cal_rows], [r['score'] for r in cal_rows],
        [r['y'] for r in eval_rows], [r['score'] for r in eval_rows],
    )
    txt = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(txt, encoding='utf-8')
    print(txt)


if __name__ == '__main__':
    main()
