"""Cross-fit a publication forecast and a conditional forecast for listings still active after day seven."""
import json
import joblib
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import v9
from v9_compare import evaluate

OUT = v9.OUT.parent/'v11'


def design(base,x,t,e,idx):
    z = v9.transform(base,x,t,e,idx)
    # Compare the harder neighboring categories directly and condition on reaching week two.
    mass = z[:,1:5]
    odds = np.log(np.clip(mass[:,2:],1e-6,1)/np.clip(mass[:,1:2],1e-6,1))
    active = mass[:,1:].sum(axis=1)
    late = mass[:,2:].sum(axis=1)
    extra = np.column_stack([odds,logit((active).clip(1e-6,1-1e-6)),
                             logit((late/np.maximum(active,1e-6)).clip(1e-6,1-1e-6))])
    return np.column_stack([z,extra])


def fit(x,t,e,s,g,tr):
    z = None
    for a,b in GroupKFold(3).split(tr,groups=g[tr]):
        base = v9.train_base(x,t,e,s,tr[a])
        vals = design(base,x,t,e,tr[b])
        if z is None:
            z = np.full((len(tr),vals.shape[1]),np.nan)
        z[b] = vals
    assert np.isfinite(z).all()
    scaler = StandardScaler().fit(z)
    z = scaler.transform(z)
    z = np.column_stack([z, .15*z*(x.Age.to_numpy()[tr,None]<4),
                         .15*z*(x.Type.to_numpy()[tr,None]==2)])
    active = s[tr]>=2
    def head(features,y):
        return LogisticRegression(C=.018,max_iter=600).fit(features,y)
    return (v9.train_base(x,t,e,s,tr),scaler,head(z,active),
            head(z[active],s[tr][active]>=3),head(z,s[tr]>=3))


def predict(model,x,t,e,idx):
    base,scale,first,second,direct = model
    z = scale.transform(design(base,x,t,e,idx))
    z = np.column_stack([z, .15*z*(x.Age.to_numpy()[idx,None]<4),
                         .15*z*(x.Type.to_numpy()[idx,None]==2)])
    active = first.predict_proba(z)[:,1]
    conditional = second.predict_proba(z)[:,1]
    return .5*(direct.predict_proba(z)[:,1]+active*conditional),conditional


def main():
    OUT.mkdir(exist_ok=True)
    d,e = v9.data()
    x,t = v9.inputs(d,e)
    s = d.AdoptionSpeed.to_numpy()
    g = d.RescuerID.to_numpy()
    with np.load(v9.OUT/'routes/oof.npz') as saved:
        np.testing.assert_array_equal(saved['pet'],d.PetID.to_numpy(str))
        folds,old = saved['folds'],saved['gallery_gallery']
    now,week = np.full(len(d),np.nan),np.full(len(d),np.nan)
    for fold in range(5):
        tr,va = np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
        assert not set(g[tr]).intersection(g[va])
        model = fit(x,t,e,s,g,tr)
        now[va],week[va] = predict(model,x,t,e,va)
        print('Finished fold',fold,flush=True)
    y = (s>=3).astype(int)
    active = s>=2
    results={}
    for name,p,mask in [('v9',old,s>=0),('v11',now,s>=0),
                        ('frozen_active',now,active),('day7_active',week,active)]:
        results[name] = evaluate(y[mask],p[mask])
        for key,m in [('kittens',(d.Type==2)&(d.Age<4)&(d.Quantity==1)),
                      ('boundary',np.isin(s,[2,3])),('puppies',(d.Type==1)&(d.Age<4)&(d.Quantity==1))]:
            results[name][key]=evaluate(y[mask&m],p[mask&m])
    np.savez_compressed(OUT/'oof.npz',pet=d.PetID.to_numpy(str),folds=folds,
                        publication=now,day7=np.where(active,week,np.nan))
    (OUT/'metrics.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    final=fit(x,t,e,s,g,np.arange(len(d)))
    joblib.dump(final,OUT/'survival.joblib',compress=3)
    idx=np.arange(48)
    np.testing.assert_allclose(predict(final,x,t,e,idx),
                               predict(joblib.load(OUT/'survival.joblib'),x,t,e,idx))
    print('Reload passed')


if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
