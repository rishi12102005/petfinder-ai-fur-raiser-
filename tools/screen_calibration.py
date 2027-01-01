"""Exploratory only. Saved OOF base models can share training rows across calibration folds."""
import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, log_loss, matthews_corrcoef,
    precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import GroupKFold
from verify_run import development_rows, ROOT


def evaluate(y, p):
    pred = p >= .5
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    bins = np.minimum((p * 10).astype(int), 9)
    return dict(n=len(y), auc=roc_auc_score(y, p), ap=average_precision_score(y, p),
        brier=brier_score_loss(y, p), logloss=log_loss(y, p),
        ece=np.abs(np.bincount(bins, weights=p-y)).sum()/len(y),
        accuracy=accuracy_score(y, pred), balanced=balanced_accuracy_score(y, pred),
        mcc=matthews_corrcoef(y, pred), precision=precision, recall=recall, f1=f1,
        specificity=tn/(tn+fp), confusion=[int(v) for v in (tn, fp, fn, tp)],
        top_precision={k: y[np.argsort(-p)[:round(len(y)*k/100)]].mean() for k in (5,10,20)})


def screen():
    df = development_rows()
    y = (df.AdoptionSpeed >= 3).to_numpy(int)
    groups = df.RescuerID.to_numpy()
    masks = dict(cat=df.Type==2, dog=df.Type==1, litter=df.Quantity>1, no_photo=df.PhotoAmt==0,
                 injured=df.Health>=2, senior=df.Age>=84, short=df.Description.fillna('').str.len()<50)
    result = {}
    with np.load(ROOT/'data/review/student_run/photo_risk.npz') as data:
        for key in ('profile','with_photo'):
            p = np.where(df.PhotoAmt.to_numpy() > 0, data[key], data['profile'])
            assert p.shape == y.shape and np.all((p>=0)&(p<=1))
            x = np.clip(p, 1e-7, 1-1e-7)
            features = {'sigmoid': np.log(x/(1-x))[:,None],
                        'beta': np.column_stack([np.log(x),-np.log1p(-x)])}
            runs = {'baseline':p}
            for seed in (1223,2311,407):
                out = {k:np.zeros_like(x) for k in ('sigmoid','beta','isotonic')}
                for tr, va in GroupKFold(5, shuffle=True, random_state=seed).split(x,y,groups):
                    assert not set(groups[tr]).intersection(groups[va])
                    for k, z in features.items():
                        fit = LogisticRegression().fit(z[tr],y[tr])
                        out[k][va] = fit.predict_proba(z[va])[:,1]
                    out['isotonic'][va] = IsotonicRegression(out_of_bounds='clip').fit(x[tr],y[tr]).predict(x[va])
                runs.update({f'{k}_{seed}':v for k,v in out.items()})
            result[key] = {name:dict(overall=evaluate(y,v), groups={
                k:evaluate(y[m],v[m]) for k,m in masks.items() if len(np.unique(y[m]))==2})
                for name,v in runs.items()}
    return result


if __name__ == '__main__':
    print(json.dumps(screen(),indent=2,allow_nan=False))
