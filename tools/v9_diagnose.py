"""Retrospective threshold bounds on saved V9 grouped development predictions."""
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from verify_run import development_rows


def diagnose():
    root = Path(__file__).resolve().parents[1]/'data/review'
    d = development_rows()
    def load(run, key):
        with np.load(root/run/'oof.npz') as z:
            np.testing.assert_array_equal(d.PetID.to_numpy(str), z['pet'])
            return z[key]
    p = load('v9','risk')
    speed = d.AdoptionSpeed.to_numpy()
    y = speed >= 3
    n = len(y)
    errors = (p >= .5) != y
    order = np.argsort(-p)
    ranks = np.arange(1,n+1)
    tp = y[order].cumsum()
    fp = ranks-tp
    fn = y.sum()-tp
    prec = tp/ranks
    rec = tp/y.sum()
    acc = 1-(fp+fn)/n
    f1 = 2*tp/(ranks+y.sum())
    ends = np.r_[np.diff(p[order])!=0,True]
    def best(target, mask=True):
        ok = ends & mask
        if not ok.any():
            return None
        i = np.argmax(np.where(ok,target,-1))
        return dict(cutoff=float(p[order[i]]), flagged=int(ranks[i]), true_positives=int(tp[i]),
                    accuracy=float(acc[i]), precision=float(prec[i]), recall=float(rec[i]), f1=float(f1[i]))
    def subset(m):
        return dict(n=len(y[m]), errors=int(errors[m].sum()), positives=int(y[m].sum()),
                    avg_score=float(p[m].mean()), auc=float(roc_auc_score(y[m],p[m])) if len(np.unique(y[m]))==2 else None)
    report = dict(n=n, errors=int(errors.sum()), target_max_errors=int(np.ceil(.10*n))-1,
                  best_accuracy=best(acc), best_f1=best(f1),
                  best_recall_above_90_precision=best(rec,prec>.90),
                  best_precision_above_90_recall=best(prec,rec>.90),
                  speed={str(i):subset(speed==i) for i in range(5)},
                  boundary=subset(np.isin(speed,[2,3])),
                  extremes=subset(np.isin(speed,[1,4])),
                  middle=subset((p>=.4)&(p<.6)),
                  tails=subset((p<=.1)|(p>=.9)),
                  top_decile=subset(order[:n//10]),
                  folds=[subset(i) for _,i in GroupKFold(5).split(d,groups=d.RescuerID)])
    others = [load('v4_control','v4'),load('track1_distill','closer'),load('v10','refit')]
    report['shared_errors'] = int(np.logical_and.reduce([errors]+[(a>=.5)!=y for a in others]).sum())
    report['equal_weight_auc'] = float(roc_auc_score(y,np.mean([p]+others,axis=0)))
    report['best_constant_accuracy'] = max(float(y.mean()),float(1-y.mean()))
    (root/'v9/diagnosis.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report))


if __name__ == '__main__':
    diagnose()
