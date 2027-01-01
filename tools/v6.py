"""V6 development audit. Regional prevalence is a proxy, not dated demand."""
import json
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from kernel_screen import ROOT,development_rows,metrics


def features(r):
    age=str(np.searchsorted([1,3,6,12,24,48,84],r.Age))
    kind=str(r.Type)
    segment=kind+'_'+age+'_'+str(int(r.Quantity>1))
    x={k:str(getattr(r,k)) for k in ('Type','Breed1','Breed2','State','Gender','MaturitySize',
       'Color1','FurLength','Health','Vaccinated','Sterilized','Dewormed')}
    x.update(segment=segment,age=age,breed_age=str(r.Breed1)+'_'+age,
             fee=np.log1p(r.Fee),photos=np.log1p(r.PhotoAmt),quantity=np.log1p(r.Quantity),
             text=np.log1p(len(r.Description)) if isinstance(r.Description,str) else 0.,
             kitten_health=segment+'_'+str(r.Health))
    return x


def fit(rows,train,test,regional):
    def records(indices):
        for i in indices:
            r=rows.iloc[i]
            d=features(r)
            if regional:
                d.update(region_species=str(r.State)+'_'+str(r.Type),
                         region_age=str(r.State)+'_'+d['segment'],
                         region_breed=str(r.State)+'_'+str(r.Breed1))
            yield d
    vec=DictVectorizer()
    x=vec.fit_transform(records(train))
    z=vec.transform(records(test))
    speed=rows.AdoptionSpeed.to_numpy()[train]
    survival=np.ones(len(test))
    masses=[]
    heads=[]
    for k in range(4):
        mask=speed>=k
        model=LogisticRegression(C=.085,solver='liblinear',max_iter=400,random_state=11)
        model.fit(x[mask],speed[mask]>k)
        q=model.predict_proba(z)[:,1]
        masses.append(survival*(1-q))
        survival*=q
        heads.append([float(model.intercept_[0]),*model.coef_[0].tolist()])
    mass=np.column_stack([*masses,survival])
    np.testing.assert_allclose(mass.sum(1),1)
    return mass[:,3:].sum(1),mass,dict(names=vec.get_feature_names_out().tolist(),heads=heads)


def main():
    rows=development_rows()
    y=(rows.AdoptionSpeed>=3).to_numpy(int)
    def load(folder,key):
        with np.load(ROOT/folder/'oof.npz') as f:
            np.testing.assert_array_equal(f['pet'],rows.PetID.to_numpy(str))
            return f[key]
    models={k:load('kernel_screen',k) for k in ('profile','closer','guarded')}
    models.update(combined=load('v3_time_text','combined'),v4=load('v4_control','v4'))
    missed=np.all([(p>=.5)!=y for p in models.values()],axis=0)
    kitten=((rows.Type==2)&(rows.Quantity==1)&(rows.Age<4)).to_numpy()
    near=rows.AdoptionSpeed.isin([2,3]).to_numpy()
    dest=ROOT/'v6'
    dest.mkdir(exist_ok=True)
    report={'shared_errors':int(missed.sum())}
    audit=rows.assign(shared_error=missed,positive=y)
    for key in ['State','Breed1','AdoptionSpeed','Type','PhotoAmt']:
        summary=audit.groupby(key).agg(listings=('positive','size'),positives=('positive','sum'),
            errors=('shared_error','sum'),rate=('shared_error','mean')).sort_values('errors',ascending=False)
        summary.to_csv(dest/(key+'.csv'))
    audit.loc[missed,['PetID','State','Breed1','Type','Age','Quantity','PhotoAmt','AdoptionSpeed']].to_csv(dest/'private_review.csv',index=False)
    groups=rows.RescuerID.to_numpy()
    for regional,key in [(False,'timing'),(True,'regional')]:
        p=np.full(len(rows),np.nan)
        for tr,va in GroupKFold(5).split(rows,y,groups):
            assert not set(groups[tr]) & set(groups[va])
            p[va],_,_=fit(rows,tr,va,regional)
        models[key]=p
    models['v6']=.85*models['v4']+.15*models['regional']
    for key,p in models.items():
        assert np.isfinite(p).all()
        keep=(p<.28)|(p>=.72)
        # Same number of kitten reviews as V4 at the standard cutoff.
        count=int((models['v4'][kitten]>=.5).sum())
        top=np.argsort(-p[kitten],kind='stable')[:count]
        report[key]=dict(all=metrics(y,p),near=metrics(y[near],p[near]),kitten=metrics(y[kitten],p[kitten]),
            kitten_reviews=count,kitten_hits=int(y[kitten][top].sum()),coverage=float(keep.mean()),
            selective_accuracy=float(((p[keep]>=.5)==y[keep]).mean()),
            referred=int((~keep).sum()),shared_recovered=int(((p[missed]>=.5)==y[missed]).sum()))
    # Independent geography stress check within development only.
    state=int(rows.State.value_counts().index[1])
    test=np.flatnonzero(rows.State.to_numpy()==state)
    train=np.flatnonzero(~np.isin(groups,groups[test]))
    report['region_stress']=dict(state=state,train=len(train))
    for reg,key in [(False,'timing'),(True,'regional')]:
        p,_,_=fit(rows,train,test,reg)
        report['region_stress'][key]=metrics(y[test],p)
    p,mass,params=fit(rows,np.arange(len(rows)),np.arange(25),True)
    (dest/'regional.json').write_text(json.dumps(params,separators=(',',':')))
    (dest/'parity.json').write_text(json.dumps(dict(features=[features_for_check(r) for r in rows.iloc[:25].itertuples()],expected=p.tolist())))
    (dest/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    np.savez_compressed(dest/'oof.npz',pet=rows.PetID.to_numpy(str),**models)
    for k in ['v4','timing','regional','v6']:
        r=report[k]
        print(k,r['all']['accuracy'],r['all']['auc'],r['kitten_hits'],r['coverage'],r['selective_accuracy'],r['shared_recovered'])
    print(report['region_stress'])


def features_for_check(r):
    d=features(r)
    d.update(region_species=str(r.State)+'_'+str(r.Type),region_age=str(r.State)+'_'+d['segment'],
             region_breed=str(r.State)+'_'+str(r.Breed1))
    return d


if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
