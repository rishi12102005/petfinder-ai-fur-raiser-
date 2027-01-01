"""Historical row comparisons and a separate comparison with verified outer folds.

Usage: python tools/canonical_metrics.py
Reads saved out-of-fold predictions only. Writes data/review/canonical_metrics.json (aggregates only).
Target: AdoptionSpeed >= 3 (still waiting after 30 days). Cutoff 0.50.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_run import DATA, ROOT, development_rows

REVIEW = DATA / 'review'


def scores(y, p):
    flag = p >= 0.5
    k = np.minimum((p * 10).astype(int), 9)
    return dict(auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                accuracy=float((flag == y).mean()), precision=float(y[flag].mean()), recall=float(flag[y == 1].mean()),
                brier=brier_score_loss(y, p), calibration_error=float(np.abs(np.bincount(k, weights=y - p, minlength=10)).sum() / len(y)))


def aligned(rows):
    """Every model's out-of-fold probability in the order of `rows`; NaN where a model skipped a listing."""
    pets = rows.PetID.to_numpy(str)
    photo = rows.PhotoAmt.to_numpy() > 0
    out = {}
    with np.load(REVIEW / 'student_run/risk_oof.npz') as z:
        out['profile (shipped)'] = z['LightGBM + Text Blend']
    for name, path in (('standard photo (shipped)', REVIEW / 'student_run/photo_risk.npz'),
                       ('closer photo (shipped, optional)', REVIEW / 'encoders/photo_risk.npz')):
        with np.load(path) as z:
            np.testing.assert_allclose(z['profile'], out['profile (shipped)'], atol=1e-6)
            out[name] = np.where(photo, z['with_photo'], z['profile'])
    for name, path, ids, key in (('V9 gallery (local Python only)', REVIEW / 'v9/routes/oof.npz', 'pet', 'gallery_gallery'),
                                 ('V6 stack (offline)', ROOT / 'BEST_MODEL/research/adoption_v6_oof_predictions.npz', 'ids', 'p'),
                                 ('V7 stack (offline)', ROOT / 'BEST_MODEL/research/adoption_v7_oof_predictions.npz', 'ids', 'p')):
        if not path.exists():
            path = ROOT / 'BEST_MODEL' / path.name
        with np.load(path) as z:
            out[name] = pd.Series(z[key], index=z[ids].astype(str)).reindex(pets).to_numpy()
    return out


def main():
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    models = aligned(rows)
    shared = np.all([np.isfinite(p) for p in models.values()], axis=0)
    report = dict(target='AdoptionSpeed >= 3', cutoff=0.5,
                  historical_warning="Historical scores use different training folds. Use matched_outer_folds for model selection.")
    matched = REVIEW/'matched_gallery/oof.npz'
    if matched.exists():
        with np.load(matched) as z:
            ids, folds, gallery = z['ids'], z['folds'], z['p']
        subset = rows.set_index('PetID').loc[ids]
        if len(set(ids)) != len(ids) or subset.RescuerID.groupby(folds).nunique().sum() != subset.RescuerID.nunique():
            raise ValueError("Repeated IDs or overlapping rescuers")
        truth = (subset.AdoptionSpeed >= 3).to_numpy(int)
        matched_scores = {'V9 gallery':scores(truth,gallery)}
        for version, folder in [('V6','v6_sources'),('V7','v7')]:
            with np.load(REVIEW/folder/'nested_rank_fixed.npz') as z:
                np.testing.assert_array_equal(ids,z['ids'])
                np.testing.assert_array_equal(folds,z['folds'])
                matched_scores[version] = scores(truth,z['p'])
        report['matched_outer_folds'] = dict(n=len(ids),models=matched_scores)
        print("Matched outer folds",len(ids))
        print(pd.DataFrame(matched_scores).T.round(5).to_string())
    print(report['historical_warning'])
    for label, mask in (('all_development', np.ones(len(rows), bool)), ('rows_every_model_scored', shared),
                        ('rows_V6_V7_skipped', ~shared)):
        report[label] = dict(n=int(mask.sum()), positive_rate=float(y[mask].mean()), models={
            name: scores(y[mask], p[mask]) for name, p in models.items() if np.isfinite(p[mask]).all()})
    (REVIEW / 'canonical_metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for label in ('all_development', 'rows_every_model_scored', 'rows_V6_V7_skipped'):
        print(f"\n{label} (n={report[label]['n']})")
        print(pd.DataFrame(report[label]['models']).T.round(4).to_string())


if __name__ == '__main__':
    main()
