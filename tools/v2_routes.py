"""Exploratory fixed blends on saved development scores, with no new training."""
import json
import numpy as np
from audit_routes import DATA, development_rows, routes, evaluate


def main():
    rows = development_rows()
    dest = DATA/'review/v2'
    with np.load(dest/'oof.npz') as saved:
        np.testing.assert_array_equal(saved['pet'], rows.PetID.to_numpy(str))
        scores = routes(rows)
        for name, p in scores.items():
            np.testing.assert_array_equal(p, saved[name])
        scores['joint'] = saved['joint']
    young = (rows.Age < 4).to_numpy()
    single = young & (rows.Quantity == 1).to_numpy()
    puppies = single & (rows.Type == 1).to_numpy()
    kittens = single & (rows.Type == 2).to_numpy()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    closer = scores['closer']
    scores['browser_mean'] = (scores['standard'] + closer)/2
    scores['mean'] = (scores['joint'] + closer)/2
    scores['puppy_fallback'] = np.where(puppies, closer, scores['joint'])
    scores['mean_fallback'] = np.where(puppies, closer, scores['mean'])
    masks = dict(all=np.ones(len(y),bool), young=young, puppies=puppies, kittens=kittens,
                 boundary=rows.AdoptionSpeed.isin([2,3]).to_numpy())
    report = {}
    for name, p in scores.items():
        missing = rows.PhotoAmt.to_numpy()==0
        np.testing.assert_allclose(p[missing],scores['profile'][missing],atol=1e-7)
        report[name] = {k:evaluate(y[m],p[m]) for k,m in masks.items()}
        print(name, *[round(report[name]['all'][k],5) for k in
              ('auc','accuracy','precision','recall','brier','ece')], *[
              report[name][k]['confusion'][-1] for k in ('puppies','kittens')])
    (dest/'routes.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
