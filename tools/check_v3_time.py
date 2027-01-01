import numpy as np
import json
from kernel_screen import ROOT,development_rows
from sklearn.metrics import roc_auc_score


def main():
    d = ROOT/'v3_time_text'
    rows = development_rows()
    y = (rows.AdoptionSpeed>=3).to_numpy(int)
    ids,groups = np.unique(rows.RescuerID,return_inverse=True)
    with np.load(d/'oof.npz') as f:
        np.testing.assert_array_equal(f['pet'],rows.PetID.to_numpy(str))
        mass = f['mass']
        assert mass.shape==(len(y),5) and np.all((mass>=0)&(mass<=1))
        np.testing.assert_allclose(mass.sum(1),1)
        np.testing.assert_allclose(mass[:,3:].sum(1),f['timing'])
        a,b = f['guarded'],f['combined']
    rng = np.random.default_rng(1224)
    deltas = []
    change = ((b>=.5)==y).astype(int)-((a>=.5)==y).astype(int)
    for _ in range(1000):
        w = np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids))[groups]
        deltas.append([np.average(change,weights=w),
                       roc_auc_score(y,b,sample_weight=w)-roc_auc_score(y,a,sample_weight=w),
                       np.average((b-y)**2-(a-y)**2,weights=w)])
    result = dict(gained=int((change>0).sum()),lost=int((change<0).sum()))
    for i,name in enumerate(['accuracy','auc','brier']):
        result[name] = np.quantile(deltas,[.005,.995],axis=0)[:,i].tolist()
    print(result)
    (d/'paired99.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
