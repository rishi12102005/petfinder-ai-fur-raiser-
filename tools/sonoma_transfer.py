"""Exploratory external-data transfer. Never overwrite competition predictions."""
import json
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from sonoma_public import ROOT,load
from verify_run import development_rows
from v9_compare import evaluate


def shared(cat,months,black,white):
    return np.column_stack([cat,np.floor(months).clip(0,240),black,white]).astype(float)


def run():
    source,_=load()
    # Limit transfer to eventual adoptions. Transfers are not observations of adoption speed.
    train=source.adopted & source.days.ge(0) & (source.start<'2024-12-01')
    s=source[train]
    x=shared(s.type=='CAT',s.age/30.4375,s.color.str.contains('BLACK',na=False),
             s.color.str.contains('WHITE',na=False))
    y=(s.days>30).to_numpy(int)
    model=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=8,min_samples_leaf=60,
                                         l2_regularization=5,random_state=42).fit(x,y)
    joblib.dump(model,ROOT/'source_only.joblib')
    target=development_rows()
    colors=pd.read_csv(ROOT.parents[1]/'petfinder-adoption-prediction/color_labels.csv')
    names=colors.set_index('ColorID').ColorName.str.upper()
    coat=target[['Color1','Color2','Color3']].apply(lambda col:col.map(names))
    z=shared(target.Type==2,target.Age,coat.eq('BLACK').any(axis=1),coat.eq('WHITE').any(axis=1))
    external=model.predict_proba(z)[:,1]
    with np.load(ROOT.parent/'v9/routes/oof.npz') as saved:
        np.testing.assert_array_equal(saved['pet'],target.PetID.to_numpy(str))
        baseline=saved['gallery_gallery']
    # Fixed weak source contribution, centered on the source base rate. No target fitting.
    delta=.10*(logit(external.clip(.01,.99))-logit(y.mean()))
    candidate=expit(logit(baseline.clip(1e-6,1-1e-6))+delta)
    truth=(target.AdoptionSpeed>=3).to_numpy(int)
    report={'source_train':len(s)}
    for name,p in [('source_only',external),('v9',baseline),('transfer',candidate)]:
        report[name]=evaluate(truth,p)
        print(name,report[name]['auc'],report[name]['accuracy'],report[name]['recall'])
    (ROOT/'transfer.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    np.savez_compressed(ROOT/'transfer.npz',pet=target.PetID.to_numpy(str),
                        source=external,candidate=candidate,v9=baseline)


if __name__=='__main__':
    with threadpool_limits(limits=3):
        run()
