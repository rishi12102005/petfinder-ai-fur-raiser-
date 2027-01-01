"""Do saved scores depend on listings or photos that the rescuer folds let cross? Re-score without them.

Usage: python tools/leak_sensitivity.py
Uses saved out-of-fold predictions; nothing is refitted.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_run import DATA, development_rows

REVIEW = DATA / 'review'


def main():
    rows = development_rows()
    clean = pd.read_csv(DATA / 'processed/clean_v2/adoption_train.csv').set_index('PetID').loc[rows.PetID]
    merged = clean.groupby('component').RescuerID.transform('nunique').to_numpy() > 1
    shared = clean.photo_in_pawpularity.to_numpy(bool)
    keep = ~(merged | shared)
    codes, _ = pd.factorize(rows.RescuerID)
    photo = rows.PhotoAmt.to_numpy() > 0
    report = dict(dropped=dict(merged_rescuers=int(merged.sum()), photo_in_pawpularity=int(shared.sum()), total=int((~keep).sum())))

    def interval(y, base, p, mask, draws=500):
        rng, out = np.random.default_rng(42), []
        for _ in range(draws):
            w = np.bincount(rng.integers(codes.max() + 1, size=codes.max() + 1), minlength=codes.max() + 1)[codes] * mask
            out.append(roc_auc_score(y, p, sample_weight=w) - roc_auc_score(y, base, sample_weight=w))
        return np.percentile(out, [2.5, 97.5]).round(4).tolist()

    slow = (rows.AdoptionSpeed == 4).to_numpy(int)
    wait = (rows.AdoptionSpeed >= 3).to_numpy(int)
    with np.load(REVIEW / 'slow_risk_run/slow_oof.npz') as z:
        hundred = {k: z[k] for k in ('profile', 'standard', 'closer')}
    month = {}
    for name, path in (('standard', REVIEW / 'student_run/photo_risk.npz'), ('closer', REVIEW / 'encoders/photo_risk.npz')):
        with np.load(path) as z:
            month['profile'] = z['profile']
            month[name] = np.where(photo, z['with_photo'], z['profile'])
    for title, y, scores in (('100 days', slow, hundred), ('30 days', wait, month)):
        for name, p in scores.items():
            entry = dict(all=roc_auc_score(y, p), without=roc_auc_score(y[keep], p[keep]))
            if name != 'profile':
                entry['gain_interval_without'] = interval(y, scores['profile'], p, keep)
            report[f'{title} | {name}'] = entry

    paw = pd.read_csv(DATA / 'processed/clean_v2/pawpularity_train.csv')
    idx, pred = [], []
    for i in range(5):
        with np.load(REVIEW / f'student_run/split_{i}.npz') as z:
            idx.append(z['idx'])
            pred.append(z['pred'][:, 0] * 100)
    idx, pred = np.concatenate(idx), np.concatenate(pred)
    error = paw.Pawpularity.to_numpy()[idx] - pred
    outside = ~paw.shared_with_adoption.to_numpy(bool)[idx]
    report['pawpularity rmse'] = dict(all=float(np.sqrt(np.mean(error ** 2))), without=float(np.sqrt(np.mean(error[outside] ** 2))),
                                      photos_dropped=int((~outside).sum()))
    print(json.dumps(report, indent=2))
    (REVIEW / 'leak_sensitivity.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
