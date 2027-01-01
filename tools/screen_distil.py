"""Gate for the distilled photo student. Rules fixed before training; all must hold.

  1. Risk: the two-input head on the first photo, refitted across rescuer folds, is at least 0.005 ROC-AUC above
     the shipped predictions on all 12,760 development rows, with the 97.5% interval (1,000 rescuer bootstraps)
     above zero; expected calibration error (the notebook's own measure) is no more than 0.015.
  2. Popularity: out-of-fold RMSE on the 9,912 Pawpularity photos is at most 0.10 worse than the shipped run.
  3. Tips: a tip whose precision (cut-off chosen on other folds) falls below 0.80 is switched off, as in
     gate_photo_arm.py; at least 4 of the 5 tips shown today must stay on, and any lost tip is reported.
The tip calculation is first checked against the shipped run's saved precisions. Development rows have been
reused many times. The rescuer holdout is not read.

Usage: python tools/screen_distil.py   (after tools/distil_run.py)
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold

from gate_photo_arm import FLAGS, predictions
from verify_run import APP, DATA, development_rows

RUN = DATA / 'review/distil_run'
SHIPPED = DATA / 'review/student_run'


def tips(folder, paw, shown):
    """Nested precision of each shown tip, as the notebook picks cut-offs (best F0.5 on other photo groups)."""
    pred, groups = predictions(folder, len(paw))
    splits = []
    for i in range(5):
        held = np.load(folder / f'split_{i}.npz')['idx']
        splits += [(held[a], held[b]) for a, b in GroupKFold(5).split(held, groups=groups[held])]
    out = {}
    for tip in shown:
        k = tip['index'] - 1
        truth = paw[FLAGS[k]].to_numpy() == tip['bad']
        prob = pred[:, tip['index']] if tip['bad'] == 1 else 1 - pred[:, tip['index']]
        flagged = np.zeros(len(paw), bool)
        for calibrate, score in splits:
            precision, recall, cut = precision_recall_curve(truth[calibrate], prob[calibrate])
            f = 1.25 * precision[:-1] * recall[:-1] / np.maximum(0.25 * precision[:-1] + recall[:-1], 1e-9)
            flagged[score] = prob[score] >= cut[int(np.argmax(f))]
        out[tip['label']] = float(truth[flagged].mean())
    return out, pred


def expected_calibration_error(prob, truth):
    """Same as the notebook's."""
    k = np.minimum((prob * 10).astype(int), 9)
    return float(np.abs(np.bincount(k, weights=truth - prob)).sum() / len(truth))


def main():
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    paw = pd.read_csv(DATA / 'petfinder-pawpularity-score/train.csv')
    shown = json.loads((APP / 'models/photo_model.json').read_text(encoding='utf-8'))['tips']
    before, _ = tips(SHIPPED, paw, shown)
    for tip in shown:
        assert abs(before[tip['label']] - tip['precision']) < 0.005, (tip['label'], before[tip['label']], tip['precision'])
    after, pred = tips(RUN, paw, shown)
    error = lambda p: float(np.sqrt(np.mean((np.clip(p[:, 0] * 100, 1, 100) - paw.Pawpularity.to_numpy(float)) ** 2)))
    rmse, rmse_shipped = error(pred), error(predictions(SHIPPED, len(paw))[0])

    parts = [np.load(RUN / f'photos_{f}.npz') for f in range(5)]
    folds = [p['listing'] for p in parts]
    assert np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(y)))
    first = np.zeros(len(y))
    for p in parts:
        one = p['number'] == 1
        first[p['row'][one]] = p['shift'][one]
    with np.load(RUN / 'risk_oof.npz') as saved:
        profile = saved['LightGBM + Text Blend']
    with np.load(SHIPPED / 'photo_risk.npz') as saved:
        shipped = saved['with_photo']
        assert np.allclose(saved['profile'], profile, atol=1e-6)
    low, high = np.percentile(first[first != 0], [1, 99])
    x = np.column_stack([np.log(profile / (1 - profile)), np.clip(first, low, high)])
    joined = np.zeros(len(y))
    for va in folds:
        tr = np.setdiff1d(np.arange(len(y)), va)
        joined[va] = LogisticRegression(C=1e6).fit(x[tr], y[tr]).predict_proba(x[va])[:, 1]
    owners, groups = np.unique(rows.RescuerID, return_inverse=True)
    rng = np.random.default_rng(1224)
    draws = []
    for _ in range(1000):
        w = np.bincount(rng.integers(len(owners), size=len(owners)), minlength=len(owners))[groups]
        draws.append(roc_auc_score(y, joined, sample_weight=w) - roc_auc_score(y, shipped, sample_weight=w))

    result = dict(shipped_auc=roc_auc_score(y, shipped), auc=roc_auc_score(y, joined),
                  gain=roc_auc_score(y, joined) - roc_auc_score(y, shipped),
                  interval_975=np.quantile(draws, [0.0125, 0.9875]).tolist(), ece=expected_calibration_error(joined, y),
                  ece_shipped=expected_calibration_error(shipped, y), rmse=rmse, rmse_shipped=rmse_shipped, tips_shipped=before, tips=after,
                  tips_switched_off=[k for k, v in after.items() if v < 0.80])
    result['rules'] = dict(risk=bool(result['gain'] >= 0.005 and result['interval_975'][0] > 0),
                           calibration=bool(result['ece'] <= 0.015), rmse=rmse <= rmse_shipped + 0.10,
                           tips=len(after) - len(result['tips_switched_off']) >= 4)
    result['passes'] = all(result['rules'].values())
    (RUN / 'metrics.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
