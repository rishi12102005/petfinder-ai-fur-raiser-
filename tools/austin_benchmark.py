"""Separate Austin shelter benchmark. Never merge with PetFinder listing records."""
import json
import pandas as pd
import requests
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from kernel_screen import ROOT, metrics

DEST=ROOT/'austin_benchmark'


def fetch(key,cols):
    file=DEST/(key+'.csv')
    if not file.exists():
        url='https://data.austintexas.gov/resource/'+key+'.csv'
        frames=[]
        for offset in range(0,1000000,40000):
            r=requests.get(url,params={'$select':cols,'$order':':id','$limit':40000,'$offset':offset},timeout=90)
            r.raise_for_status()
            from io import BytesIO
            f=pd.read_csv(BytesIO(r.content))
            assert list(f)==cols.split(',')
            frames.append(f)
            if len(f)<40000:
                break
        else:
            raise RuntimeError('Pagination incomplete')
        pd.concat(frames,ignore_index=True).to_csv(file,index=False)
    return pd.read_csv(file)


def main():
    DEST.mkdir(exist_ok=True)
    a=fetch('wter-evkm','animal_id,datetime,animal_type,intake_type,intake_condition,sex_upon_intake,age_upon_intake,breed,color')
    b=fetch('9t4d-g238','animal_id,datetime,outcome_type')
    def single(f):
        return f[f.animal_id.notna() & ~f.animal_id.duplicated(keep=False)]
    df=single(a).merge(single(b),on='animal_id',validate='1:1')
    # Use Austin calendar dates for both columns. The archive mixes offset
    # timestamps and local timestamps without an offset.
    start=pd.to_datetime(df.datetime_x.str[:10],format='%Y-%m-%d')
    end=pd.to_datetime(df.datetime_y.str[:10],format='%Y-%m-%d')
    days=(end-start).dt.days
    # Only eventual adoptions. Transfers, deaths, returns and unresolved stays are excluded.
    ok=df.animal_type.isin(['Cat','Dog']) & df.outcome_type.eq('Adoption') & (days>=0)
    x=df[['animal_type','intake_type','intake_condition','sex_upon_intake','age_upon_intake','breed','color']].fillna('unknown')
    y=(days>30).astype(int).to_numpy()
    report=dict(intakes=len(a),outcomes=len(b),single_matched=len(df),eligible=int(ok.sum()))
    for label,mask in [('intake',ok),('after_week',ok & (days>7))]:
        # Leave a full year between cohorts. No future outcome informs a training label.
        tr=mask & start.dt.year.between(2016,2021) & (end<'2023-01-01')
        va=mask & (start.dt.year==2023)
        assert set(df.animal_id[tr]).isdisjoint(df.animal_id[va])
        model=make_pipeline(OneHotEncoder(handle_unknown='ignore',min_frequency=20),
                            LogisticRegression(max_iter=500,solver='liblinear',random_state=42))
        model.fit(x[tr],y[tr])
        p=model.predict_proba(x[va])[:,1]
        report[label]=dict(train=int(tr.sum()),positive_rate=float(y[va].mean()),
                           majority_accuracy=float(max(y[va].mean(),1-y[va].mean())),**metrics(y[va],p))
    (DEST/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
