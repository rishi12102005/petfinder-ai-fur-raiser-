"""Independent public shelter benchmark. No linkage to Malaysian listings."""
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve,confusion_matrix
from scipy.special import logit
from threadpoolctl import threadpool_limits
from v9_compare import evaluate

ROOT = Path(__file__).resolve().parents[1]/'data/review/public_dec29'
URL = 'https://data.sonomacounty.ca.gov/resource/924a-vesw.csv?%24limit=120000'
KAGGLE = 'https://www.kaggle.com/api/v1/datasets/download/mexwell/sonoma-country-animal-shelter'


def fetch():
    import requests
    ROOT.mkdir(exist_ok=True)
    for name,url in [('sonoma.csv',URL),('kg_sonoma.zip',KAGGLE)]:
        path=ROOT/name
        if path.exists():
            continue
        r=requests.get(url,timeout=90)
        r.raise_for_status()
        if not r.content.startswith(b'PK' if name.endswith('zip') else b'"name"'):
            raise ValueError('Unexpected response')
        path.write_bytes(r.content)


def load():
    county=pd.read_csv(ROOT/'sonoma.csv',low_memory=False)
    old=pd.read_csv(ROOT/'kg_sonoma.zip',low_memory=False)
    if len(county)>=120000 or not county.impound_number.is_unique:
        raise ValueError('Check pagination and unique intakes')
    info=dict(rows=len(county),kaggle_rows=len(old),
              shared=int(old['Impound Number'].isin(county.impound_number).sum()),
              hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
                      for f in ['sonoma.csv','kg_sonoma.zip']})
    d=county.loc[county.type.isin(['CAT','DOG'])].copy()
    d['start']=pd.to_datetime(d.intake_date)
    d['end']=pd.to_datetime(d.outcome_date)
    # Retain first recorded episode only. Open or truncated observations are not outcomes.
    d=d.sort_values(['start','impound_number']).drop_duplicates('id')
    d=d[d.start.between('2014-01-01','2026-10-31')].reset_index(drop=True)
    d['days']=(d.end-d.start).dt.days
    d['age']=(d.start-pd.to_datetime(d.date_of_birth,errors='coerce')).dt.days
    d.loc[~d.age.between(0,365*30),'age']=np.nan
    d['adopted']=d.outcome_type.eq('ADOPTION')
    info['first_episodes']=len(d)
    return d,info


def features(d,offset):
    ts=d.start+pd.Timedelta(days=offset)
    profile=pd.get_dummies(d[['type','breed','color']].fillna('unknown'),dtype=float)
    profile['age']=d.age
    intake=pd.get_dummies(d[['intake_type','intake_subtype','intake_condition','intake_jurisdiction']]
                          .fillna('unknown'),dtype=float)
    history={}
    for species in ['DOG','CAT']:
        same=d.type==species
        # No current-day events and no future outcomes contribute.
        def counts(dates):
            dates=dates.dropna().sort_values()
            return np.asarray(dates.searchsorted(ts,side='left'))
        for window in [7,30,90]:
            for event,dates in [('admit',d.start[same]),('adopt',d.end[same&d.adopted&(d.days>=0)])]:
                ordered=dates.dropna().sort_values()
                history[f'{species}_{event}_{window}']=counts(ordered)-ordered.searchsorted(
                    ts-pd.Timedelta(days=window),side='left')
    history.update(month=ts.dt.month,weekday=ts.dt.weekday,year=ts.dt.year)
    return profile,intake,pd.DataFrame(history)


def run():
    fetch()
    d,report=load()
    known=(d.days>30)|(d.adopted&d.days.between(0,30))
    tr=(d.start+pd.Timedelta(days=30)<pd.Timestamp('2025-01-01'))&known
    test=(d.start>='2025-01-01')&known
    assert not set(d.id[tr]).intersection(d.id[test])
    y=(d.days>30).astype(int)
    report.update(train=int(tr.sum()),test=int(test.sum()),excluded=int((~known).sum()),
                  prevalence=float(y[test].mean()))
    scores={}
    saved={}
    def fit(name,X,mask):
        # Select columns using training rows alone, including rare category filtering.
        keep=X.loc[mask].count()>0
        keep &= (X.loc[mask]!=0).sum()>=15
        X=X.loc[:,keep]
        model=LGBMClassifier(n_estimators=140,num_leaves=12,learning_rate=.04,
                            reg_lambda=5,min_child_samples=45,random_state=42,n_jobs=3,verbosity=-1)
        model.fit(X.loc[mask].to_numpy(),y[mask])
        scores[name]=model.booster_.predict(X.to_numpy(),num_threads=3)
        saved[name]=(model,list(X.columns))
        # A separate, strictly historical calibration window. Never select on test labels.
        if name=='history':
            train=mask & (d.start+pd.Timedelta(days=30)<pd.Timestamp('2023-01-01'))
            cal=mask & (d.start>=pd.Timestamp('2023-01-01'))
            early=LGBMClassifier(**model.get_params())
            cols=X.columns[(X.loc[train]!=0).sum()>=15]
            early.fit(X.loc[train,cols].to_numpy(),y[train])
            raw=early.booster_.predict(X[cols].to_numpy(),num_threads=3)
            logits=logit(np.clip(raw,1e-6,1-1e-6))[:,None]
            scaler=LogisticRegression(C=1).fit(logits[cal],y[cal])
            scores['calibrated']=scaler.predict_proba(logits)[:,1]
            fpr,tpr,thresholds=roc_curve(y[cal],scores['calibrated'][cal])
            threshold=float(thresholds[np.argmax(tpr-fpr)])
            tn,fp,fn,tp=confusion_matrix(y[test],scores['calibrated'][test]>=threshold).ravel().tolist()
            report['historical_balanced_threshold']=dict(threshold=threshold,tn=tn,fp=fp,fn=fn,tp=tp,
                accuracy=(tp+tn)/(tp+tn+fp+fn),specificity=tn/(tn+fp),recall=tp/(tp+fn),
                precision=tp/(tp+fp) if tp+fp else None)
            saved['calibrated']=(early,list(cols),scaler)
            report['calibration_rows']=int(cal.sum())
            report['calibrated_fit_rows']=int(train.sum())
    base,intake,hist=features(d,0)
    fit('profile',base,tr)
    fit('intake',pd.concat([base,intake],axis=1),tr)
    fit('history',pd.concat([base,intake,hist],axis=1),tr)
    _,_,week=features(d,7)
    fit('week',pd.concat([base,intake,week],axis=1),tr&(d.days>7))
    for label,mask in [('all',test),('eventual_adoptions',test&d.adopted),('active_week',test&(d.days>7))]:
        report[label]={k:evaluate(y[mask].to_numpy(),p[mask]) for k,p in scores.items()
                       if k!='week' or label=='active_week'}
        print(label,[(k,round(v['auc'],4),round(v['accuracy'],4)) for k,v in report[label].items()])
    print(report['train'],report['test'],report['shared'])
    joblib.dump(saved,ROOT/'sonoma.joblib',compress=3)
    restored=joblib.load(ROOT/'sonoma.joblib')
    model,cols=restored['history']
    np.testing.assert_allclose(model.booster_.predict(pd.concat([base,intake,hist],axis=1)
        .loc[test,cols].to_numpy(),num_threads=3),scores['history'][test])
    early,cols,scaler=restored['calibrated']
    raw=early.booster_.predict(pd.concat([base,intake,hist],axis=1).loc[test,cols].to_numpy(),num_threads=3)
    np.testing.assert_allclose(scaler.predict_proba(logit(np.clip(raw,1e-6,1-1e-6))[:,None])[:,1],
                               scores['calibrated'][test])
    np.savez_compressed(ROOT/'test.npz',y=y[test],adopted=d.adopted[test],active=(d.days[test]>7),
                        **{k:(np.where(d.days[test]>7,p[test],np.nan) if k=='week' else p[test])
                           for k,p in scores.items()})
    (ROOT/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    with threadpool_limits(limits=3):
        run()
