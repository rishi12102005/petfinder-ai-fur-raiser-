"""Does averaging the shipped network's photo-risk over several photos beat using the first one?

Fixed before the run:
  Each listing's photo term is the mean over its photos numbered 1 to 5, scored by the fold network that never
  saw the rescuer. The two-input head is refitted across the same rescuer folds, as the notebook does.
  Passes only if ROC-AUC is at least 0.005 above the shipped first-photo predictions on all 12,760 development
  rows, the 97.5% interval (1,000 rescuer bootstraps) is above zero, and the refitted head given only the first
  photo is no more than 0.001 below the shipped predictions (one upload must not get worse).
Longer-waiting listings may collect more photos, which could inflate the gain. Development rows have been
reused many times. The rescuer holdout is not read.

Usage: python tools/screen_multiphoto.py   (after tools/multiphoto_run.py)
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from verify_run import DATA, development_rows

RUN = DATA / 'review/multiphoto_run'
CAP = 5


def main():
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    folds = []
    total, count, first = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for f in range(5):
        with np.load(RUN / f'photos_{f}.npz') as saved:
            p = dict(saved)
        folds.append(p['listing'])
        assert np.isin(p['row'], p['listing']).all()
        assert (p['number'] >= 1).all()
        assert len(set(zip(p['row'], p['number']))) == len(p['row'])
        keep = p['number'] <= CAP
        np.add.at(total, p['row'][keep], p['shift'][keep])
        np.add.at(count, p['row'][keep], 1)
        one = p['number'] == 1
        first[p['row'][one]] = p['shift'][one]
    assert np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(y)))
    np.testing.assert_array_equal(count, np.minimum(rows.PhotoAmt, CAP))
    has = count > 0
    mean = total / np.maximum(count, 1)

    with np.load(RUN / 'risk_oof.npz') as saved:
        profile = saved['LightGBM + Text Blend']
    with np.load(DATA / 'review/student_run/photo_risk.npz') as saved:
        shipped = np.where(has, saved['with_photo'], saved['profile'])
        assert np.allclose(saved['profile'], profile, atol=1e-6)
    odds = np.log(profile / (1 - profile))

    def head(term, apply):
        out = profile.copy()
        for va in folds:
            tr = np.setdiff1d(np.arange(len(y)), va)
            assert set(rows.RescuerID.iloc[tr]).isdisjoint(rows.RescuerID.iloc[va])
            tr, va = tr[has[tr]], va[has[va]]
            low, high = np.percentile(term[tr], [1, 99])
            model = LogisticRegression(C=1e6).fit(np.column_stack([odds, np.clip(term, low, high)])[tr], y[tr])
            out[va] = model.predict_proba(np.column_stack([odds, np.clip(apply, low, high)])[va])[:, 1]
        return out

    several, one_only, rerun_first = head(mean, mean), head(mean, first), head(first, first)
    owners, groups = np.unique(rows.RescuerID, return_inverse=True)
    rng = np.random.default_rng(1224)
    draws = []
    for _ in range(1000):
        w = np.bincount(rng.integers(len(owners), size=len(owners)), minlength=len(owners))[groups]
        draws.append(roc_auc_score(y, several, sample_weight=w) - roc_auc_score(y, shipped, sample_weight=w))
    auc = lambda p, m=slice(None): roc_auc_score(y[m], p[m])
    result = dict(cap=CAP, shipped=auc(shipped), rerun_first_photo=auc(rerun_first), several_photos=auc(several),
                  one_photo_with_new_head=auc(one_only), gain=auc(several) - auc(shipped),
                  interval_975=np.quantile(draws, [0.0125, 0.9875]).tolist(),
                  brier={'shipped': brier_score_loss(y, shipped), 'several': brier_score_loss(y, several)},
                  by_photos={label: dict(n=int(m.sum()), shipped=auc(shipped, m), several=auc(several, m))
                             for label, m in (('1', count == 1), ('2', count == 2), ('3-4', (count >= 3) & (count <= 4)),
                                              ('5', count == 5))})
    result['passes'] = bool(result['gain'] >= 0.005 and result['interval_975'][0] > 0
                            and result['one_photo_with_new_head'] >= result['shipped'] - 0.001)
    young = rows.Age < 4
    result['subgroups'] = {}
    for name, mask in [('young', young), ('single_kittens', young & (rows.Type == 2) & (rows.Quantity == 1)),
                       ('single_puppies', young & (rows.Type == 1) & (rows.Quantity == 1))]:
        t = y[mask]
        stats = result['subgroups'][name] = {'n': len(t)}
        for label, scores in [('standard', shipped), ('refit_first', rerun_first), ('several', several)]:
            z = scores[mask]
            top = np.argsort(-z, kind='stable')[:(len(t)+4)//5]
            stats[label] = dict(auc=roc_auc_score(t,z), ap=average_precision_score(t,z),
                                brier=brier_score_loss(t,z), recall_half=float((z[t==1]>=.5).mean()),
                                recall_top_fifth=float(t[top].sum()/t.sum()))
    (RUN / 'route_metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
