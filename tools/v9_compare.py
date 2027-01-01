"""Compare saved grouped validation predictions. Never fit on evaluation rows."""
import json
from pathlib import Path
import numpy as np
from sklearn import metrics
from verify_run import development_rows


def evaluate(y, p):
    pred = p >= .5
    tn, fp, fn, tp = metrics.confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    bins = np.minimum((p * 10).astype(int), 9)
    return dict(n=len(y), tp=tp, fp=fp, tn=tn, fn=fn,
                auc=metrics.roc_auc_score(y, p), ap=metrics.average_precision_score(y, p),
                accuracy=metrics.accuracy_score(y, pred), precision=metrics.precision_score(y, pred),
                recall=metrics.recall_score(y, pred), specificity=tn/(tn+fp),
                f1=metrics.f1_score(y, pred), brier=metrics.brier_score_loss(y, p),
                logloss=metrics.log_loss(y, p),
                ece=sum(abs((p-y)[bins==j].sum()) for j in range(10))/len(p))


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]/'data/review'
    d = development_rows()
    y = (d.AdoptionSpeed.to_numpy() >= 3).astype(int)
    scores = {}
    for run, keys in [('track1_distill', ['profile','closer']), ('v9', ['risk'])]:
        with np.load(root/run/'oof.npz') as z:
            np.testing.assert_array_equal(z['pet'], d.PetID.to_numpy(str))
            for key in keys:
                scores['v9' if key=='risk' else key] = z[key]
    groups = dict(all=np.ones(len(y),bool), dog=d.Type==1, cat=d.Type==2,
                  kittens=(d.Quantity==1)&(d.Age<4)&(d.Type==2),
                  puppies=(d.Quantity==1)&(d.Age<4)&(d.Type==1),
                  boundary=d.AdoptionSpeed.isin([2,3]), no_photo=d.PhotoAmt==0,
                  one_photo=d.PhotoAmt==1, multiple=d.PhotoAmt>1)
    report = {g:{k:evaluate(y[i],p[i]) for k,p in scores.items()} for g,i in groups.items()}
    (root/'v9/comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['all']['v9'])
    for group, results in report.items():
        print(group,results['v9']['n'],[(round(v['auc'],4),round(v['recall'],4)) for v in results.values()])
