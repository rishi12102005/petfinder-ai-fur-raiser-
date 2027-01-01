"""Nested grouped specialist screen. No browser or production writes."""
import json
from itertools import combinations
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.special import logit
from threadpoolctl import threadpool_limits
from tools import v9
from tools.synthetic_trial import metrics


def experts(x, s, tr, va):
    def tree(t, u, weight=None):
        model = v9.LGBMClassifier(n_estimators=110, num_leaves=8, learning_rate=.045,
                                  min_child_samples=35, reg_lambda=6, n_jobs=3,
                                  verbosity=-1, random_state=12)
        model.fit(x.iloc[t], s[t] >= 3, categorical_feature=v9.CATS, sample_weight=weight)
        return model.predict_proba(x.iloc[u])[:, 1]

    middle = np.isin(s[tr], [2, 3])
    cols = [tree(tr[middle], va), tree(tr, va, 1. + 2 * middle)]
    for group in (x.Type.to_numpy(), x.young.to_numpy()):
        p = np.full(len(va), np.nan)
        for value in np.unique(group[va]):
            take = group[va] == value
            p[take] = tree(tr[group[tr] == value], va[take])
        cols.append(p)
    return logit(np.clip(np.column_stack(cols), 1e-6, 1-1e-6))


def run():
    out = v9.DATA / 'review/v12_specialists'
    out.mkdir(exist_ok=True)
    d, emb = v9.data()
    x, text = v9.inputs(d, emb)
    a = np.load(v9.DATA / 'review/v9/routes/oof.npz')
    np.testing.assert_array_equal(d.PetID, a['pet'])
    folds = a['folds']
    assert d.assign(fold=folds).groupby('RescuerID').fold.nunique().max() == 1
    s = d.AdoptionSpeed.to_numpy()
    y = (s >= 3).astype(int)
    cache = {}
    for size in (2, 1):
        for held in combinations(np.unique(folds), size):
            mask = np.isin(folds, held)
            tr, va = np.flatnonzero(~mask), np.flatnonzero(mask)
            base = v9.train_base(x, text, emb, s, tr)
            z = v9.transform(base, x, text, emb, va)
            extra = experts(x, s, tr, va)
            features = np.column_stack([z, extra])
            assert np.isfinite(features).all()
            for fold in held:
                cache[held, fold] = features[folds[va] == fold]
            print('Excluded', held, flush=True)
    pred = dict(v9=a['gallery_gallery'])
    for f in np.unique(folds):
        others = [k for k in np.unique(folds) if k != f]
        train = np.vstack([cache[tuple(sorted((f, k))), k] for k in others])
        target = np.concatenate([y[folds == k] for k in others])
        test = cache[(f,), f]
        for name, selected in [('control', slice(None, -4)), ('boundary', slice(None, -2)),
                               ('specialists', slice(None))]:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=.025, max_iter=600))
            model.fit(train[:, selected], target)
            pred.setdefault(name, np.full(len(y), np.nan))[folds == f] = model.predict_proba(test[:, selected])[:, 1]
    pred['blend'] = .5 * (pred['specialists'] + pred['v9'])
    segments = dict(all=np.ones(len(y), bool), young=x.young.to_numpy(),
                    cat=d.Type.to_numpy() == 2, middle=np.isin(s, [2, 3]))
    result = {}
    for k, p in pred.items():
        r = {name: metrics(y[m], p[m]) for name, m in segments.items()}
        r['hits_at_6144'] = int(y[np.argsort(-p)[:6144]].sum())
        result[k] = r
        print(k, r['all'], r['hits_at_6144'])
    np.savez_compressed(out/'oof.npz', pet=a['pet'], folds=folds, y=y, **pred)
    (out/'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf8')


if __name__ == '__main__':
    with threadpool_limits(limits=3):
        run()
