"""Temporal, rescuer-disjoint day-seven engagement evaluation on private batches."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import logit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
try:
    from .prospective import lines, stamp, require
except ImportError:
    from prospective import lines, stamp, require


def partition(records, cutoff, prior_owners=()):
    train,test=[],[]
    seen=set()
    owners=set(prior_owners)
    versions=set()
    for row in records:
        require(row['PetID'] not in seen,'Repeated listing')
        seen.add(row['PetID'])
        versions.add(row['model'])
        require(row['day7'] is True and row['y'] in (0,1),'Expected eligible day-seven cases')
        require(0<=row['score']<=1,'Invalid frozen score')
        start,end=stamp(row['published']),stamp(row['observed'])
        require(start<end,'Invalid observation time')
        if start<cutoff:
            owners.add(row['RescuerID'])
            if end<cutoff:
                train.append(row)
        else:
            test.append(row)
    require(len(versions)==1,'Cannot pool different model versions')
    test=[r for r in test if r['RescuerID'] not in owners]
    for part in (train,test):
        require({r['y'] for r in part}=={0,1},'Both classes required in each period')
    return train,test,len(seen)-len(train)-len(test)


def design(records):
    x=[]
    for r in records:
        n=[r[k] for k in ('impression','visit','unique_visitors','inquiry','reply')]
        require(all(type(a)==int and a>=0 for a in n) and n[2]<=n[1],'Invalid activity counts')
        x.append([logit(np.clip(r['score'],1e-6,1-1e-6)),*np.log1p(n),
                  n[3]/(n[2]+1),n[4]/(n[3]+1)])
    return np.array(x)


def evaluate(records,cutoff,prior_owners=(),export=None):
    train,test,excluded=partition(records,cutoff,prior_owners)
    x,z=design(train),design(test)
    y=np.array([r['y'] for r in train])
    truth=np.array([r['y'] for r in test])
    models={'original':np.array([r['score'] for r in test])}
    for k,n in [('recalibrated',1),('exposure',4),('engagement',x.shape[1])]:
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500))
        model.fit(x[:,:n],y)
        models[k]=model.predict_proba(z[:,:n])[:,1]
        if k=='engagement' and export is not None:
            scale,lr=model.steps[0][1],model.steps[1][1]
            with Path(export).open('x',encoding='utf8') as f:
                json.dump(dict(cutoff=cutoff.isoformat(),model=train[0]['model'],
                               mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),
                               weights=lr.coef_[0].tolist(),bias=float(lr.intercept_[0])),f)
    report=dict(train=len(train),test=len(test),excluded=excluded,
                test_rescuers=len({r['RescuerID'] for r in test}))
    def _cap_stats(truth_arr, probs_arr, frac):
        k = max(1, int(round(len(truth_arr) * frac)))
        order = np.argsort(-probs_arr, kind='mergesort')[:k]
        hits = int(truth_arr[order].sum())
        return dict(capacity_n=k, detections=hits, precision=hits/k, recall=hits/max(int(truth_arr.sum()),1))

    def _cal_slope_intercept(truth_arr, probs_arr):
        if len(np.unique(truth_arr)) < 2 or np.std(probs_arr) < 1e-8:
            return None, None
        lg = logit(np.clip(probs_arr, 1e-6, 1-1e-6))[:, None]
        cal = LogisticRegression(C=1e4, max_iter=300).fit(lg, truth_arr)
        return float(cal.coef_[0, 0]), float(cal.intercept_[0])

    for key,p in models.items():
        hit=int(truth[p>=.5].sum())
        flags=int((p>=.5).sum())
        bins=np.minimum(9,(p*10).astype(int))
        slope, intercept = _cal_slope_intercept(truth, p)
        report[key]=dict(accuracy=float(((p>=.5)==truth).mean()),auc=roc_auc_score(truth,p),
                         brier=brier_score_loss(truth,p),
                         log_loss=float(log_loss(truth, np.clip(p,1e-7,1-1e-7), labels=[0,1])),
                         precision=hit/flags if flags else None,
                         f1=2*hit/(flags+int(truth.sum())),
                         specificity=float((p[truth==0]<.5).mean()),
                         ece=float(np.abs(np.bincount(bins,weights=p-truth)).sum()/len(p)),
                         cal_slope=slope, cal_intercept=intercept,
                         recall=hit/int(truth.sum()),
                         equal_capacity={f'top_{int(f*100)}pct': _cap_stats(truth, p, f) for f in (0.10, 0.20, 0.30)})
    # Paired cluster bootstrap, holding the time split and fitted coefficients fixed.
    ids=np.unique([r['RescuerID'] for r in test],return_inverse=True)[1]
    rng=np.random.default_rng(20261228)
    n=int(ids.max()+1)
    gains_eng_rec, gains_exp_rec, gains_eng_orig, gains_det20 = [], [], [], []
    for _ in range(500):
        w=np.bincount(rng.integers(n,size=n),minlength=n)[ids]
        if len(np.unique(truth[w>0]))==2:
            gains_eng_rec.append(roc_auc_score(truth,models['engagement'],sample_weight=w)-
                                 roc_auc_score(truth,models['recalibrated'],sample_weight=w))
            gains_exp_rec.append(roc_auc_score(truth,models['exposure'],sample_weight=w)-
                                 roc_auc_score(truth,models['recalibrated'],sample_weight=w))
            gains_eng_orig.append(roc_auc_score(truth,models['engagement'],sample_weight=w)-
                                  roc_auc_score(truth,models['original'],sample_weight=w))
            k20 = max(1, int(round(w.sum() * 0.20)))
            def _w_hits(pr):
                ord_i = np.argsort(-pr, kind='mergesort')
                rem, h = k20, 0
                for idx in ord_i:
                    if w[idx] <= 0:
                        continue
                    take = min(rem, int(w[idx]))
                    h += take * int(truth[idx])
                    rem -= take
                    if rem <= 0:
                        break
                return h
            gains_det20.append(_w_hits(models['engagement']) - _w_hits(models['recalibrated']))
    report['paired_auc_gain_95']=np.percentile(gains_eng_rec,[2.5,97.5]).tolist() if n>=10 and len(gains_eng_rec)>=400 else None
    report['paired_exposure_vs_recal_auc_95']=np.percentile(gains_exp_rec,[2.5,97.5]).tolist() if n>=10 and len(gains_exp_rec)>=400 else None
    report['paired_engagement_vs_original_auc_95']=np.percentile(gains_eng_orig,[2.5,97.5]).tolist() if n>=10 and len(gains_eng_orig)>=400 else None
    report['paired_top20_detections_gain_95']=np.percentile(gains_det20,[2.5,97.5]).tolist() if n>=10 and len(gains_det20)>=400 else None
    return report


def predict_week(model, records):
    from scipy.special import expit
    require(all(r['model']==model['model'] for r in records),'Different publication model')
    x=(design(records)-np.asarray(model['mean']))/np.asarray(model['scale'])
    return expit(x@np.asarray(model['weights'])+model['bias'])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('cutoff',type=stamp)
    cli.add_argument('batches',nargs='+')
    cli.add_argument('--export',type=Path)
    args=cli.parse_args()
    prior={r['RescuerID'] for file in args.batches for r in lines(Path(file).with_suffix('.roster.jsonl'))
           if stamp(r['published'])<args.cutoff}
    print(json.dumps(evaluate((r for file in args.batches for r in lines(file)),args.cutoff,prior,args.export),
                     indent=2,allow_nan=False))
