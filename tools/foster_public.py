"""External proxy only: total in-shelter days for dogs with a final adoption."""
from pathlib import Path
import hashlib
import json
import joblib
import pandas as pd
import numpy as np
import requests
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from v9_compare import evaluate

ROOT=Path(__file__).resolve().parents[1]/'data/review/public_dec29'
API='https://dataverse.asu.edu/api/'


def originals():
    ROOT.mkdir(exist_ok=True)
    meta=ROOT/'asu.json'
    if not meta.exists():
        resp=requests.get(API+'datasets/:persistentId/?persistentId=doi:10.48349/ASU/DQLNHM',timeout=45)
        resp.raise_for_status()
        meta.write_bytes(resp.content)
    result={}
    for entry in json.loads(meta.read_text('utf8'))['data']['latestVersion']['files']:
        info=entry['dataFile']
        key=info['id']
        if key not in (9772,9773) or entry.get('restricted'):
            continue
        path=ROOT/f'original_{key}.xlsx'
        data=path.read_bytes() if path.exists() else requests.get(
            API+f'access/datafile/{key}?format=original',timeout=60).content
        if hashlib.md5(data).hexdigest()!=info['checksum']['value']:
            raise ValueError(f'Original file checksum mismatch for {key}')
        if not path.exists():
            path.write_bytes(data)
        result[key]=pd.read_excel(path,sheet_name='Labels')
    return result


def run():
    frames=originals()
    dogs=frames[9773]
    experiences=frames[9772]
    # Repeated foster experiences and any final outcomes are excluded from inputs.
    keep=dogs['D:Final_Outcome'].isin(['adoption-from foster','adoption-in shelter'])
    d=dogs.loc[keep & dogs['S:Shelter_LOS'].ge(0)].copy()
    assert d.Key.is_unique and d.Shelter_ID.notna().all()
    y=(d['S:Shelter_LOS']>30).to_numpy(int)
    basic=d[['D:Intake_Age_Mo','D:Weight_Kg_At_Intake']].apply(pd.to_numeric,errors='coerce')
    basic=basic.join(pd.get_dummies(d[['D:Sex','D:First_Intake']].astype(str),dtype=float))
    context=d[['S:2019_LRR_Dogs','S:2019_LOS_Dogs_6Mo+']].apply(pd.to_numeric,errors='coerce')
    report=dict(dogs=len(dogs),experiences=int(experiences.Key.notna().sum()),eligible=len(d),
                sites=int(d.Shelter_ID.nunique()),prevalence=float(y.mean()))
    models={}
    for label,X in [('animal',basic),('historical_context',basic.join(context))]:
        p=np.full(len(y),np.nan)
        for tr,va in LeaveOneGroupOut().split(X,y,d.Shelter_ID):
            model=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),
                                StandardScaler(),LogisticRegression(C=.1,max_iter=1000))
            model.fit(X.iloc[tr],y[tr])
            p[va]=model.predict_proba(X.iloc[va])[:,1]
        assert np.isfinite(p).all()
        report[label]=evaluate(y,p)
        models[label]=model.fit(X,y)
    (ROOT/'foster_metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    joblib.dump(models,ROOT/'foster_proxy.joblib',compress=3)
    restored=joblib.load(ROOT/'foster_proxy.joblib')
    np.testing.assert_allclose(restored[label].predict_proba(X),models[label].predict_proba(X))
    print(report)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        run()
