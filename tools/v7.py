import json
import numpy as np
from scipy.special import expit,logit
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits
from kernel_screen import ROOT,development_rows,metrics
from evaluate_risk_ensemble import build_base_features,common_breeds,CATEGORICAL_COLS


def main():
    d=development_rows()
    speed=d.AdoptionSpeed.to_numpy()
    y=(speed>=3).astype(int)
    g=d.RescuerID.to_numpy()
    kitten=((d.Type==2)&(d.Quantity==1)&(d.Age<4)).to_numpy()
    with np.load(ROOT/'v6/oof.npz') as f:
        np.testing.assert_array_equal(f['pet'],d.PetID.to_numpy(str))
        v4,v6=f['v4'],f['v6']
    def timing(tr,va):
        assert not np.intersect1d(g[tr],g[va]).size
        x=build_base_features(d,common_breeds(d.iloc[tr]))
        for col in CATEGORICAL_COLS:
            x[col]=x[col].map({k:i for i,k in enumerate(x.iloc[tr][col].unique())}).fillna(-1).astype(int)
        survival=np.ones(len(va))
        for band in (1,2):
            at=tr if band==1 else tr[speed[tr]>1]
            clf=LGBMClassifier(n_estimators=100,num_leaves=10,learning_rate=.045,n_jobs=3,verbosity=-1,random_state=7)
            clf.fit(x.iloc[at],speed[at]>band,categorical_feature=CATEGORICAL_COLS)
            survival*=clf.predict_proba(x.iloc[va])[:,1]
        return survival
    p=np.full(len(y),np.nan)
    for tr,va in GroupKFold(5).split(d,y,g):
        inner=np.zeros(len(tr))
        for a,b in GroupKFold(3).split(tr,groups=g[tr]):
            inner[b]=timing(tr[a],tr[b])
        raw=timing(tr,va)
        for flag in [True,False]:
            sel=kitten[tr]==flag
            test=kitten[va]==flag
            cal=LogisticRegression(C=.3).fit(logit(inner[sel,None]),y[tr[sel]])
            p[va[test]]=cal.predict_proba(logit(raw[test,None]))[:,1]
    v7=.9*v4+.1*p
    count=int((v4[kitten]>=.5).sum())
    result={}
    for name,s in dict(v4=v4,v6=v6,v7=v7).items():
        top=np.argsort(-s[kitten],kind='stable')[:count]
        result[name]=dict(**metrics(y,s),kitten_hits=int(y[kitten][top].sum()),reviews=count,
                          kitten_brier=float(np.mean((s[kitten]-y[kitten])**2)))
    delta=((v7>=.5)==y).astype(int)-((v6>=.5)==y).astype(int)
    _,ix=np.unique(g,return_inverse=True)
    n=np.bincount(ix)
    gain=np.bincount(ix,weights=delta)
    rng=np.random.default_rng(42)
    draws=[]
    for _ in range(2000):
        idx=rng.integers(len(n),size=len(n))
        draws.append(gain[idx].sum()/n[idx].sum())
    result['accuracy_change_95']=np.quantile(draws,[.025,.975]).tolist()
    dest=ROOT/'v7'
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/'oof.npz',pet=d.PetID.to_numpy(str),v4=v4,v6=v6,v7=v7,timing=p)
    (dest/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result['v7'],result['accuracy_change_95'],result['v6']['kitten_brier'])


if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
