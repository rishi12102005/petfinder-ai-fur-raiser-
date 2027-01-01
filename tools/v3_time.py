"""V3 phase 2. Cross-fitted multimodal time and specialist heads, development only."""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from lightgbm import LGBMClassifier
from kernel_screen import ROOT, metrics, development_rows
from evaluate_risk_ensemble import build_base_features, common_breeds, CATEGORICAL_COLS, fit_text_logit


def load(rows, path, keys):
    with np.load(ROOT / path) as data:
        np.testing.assert_array_equal(data['pet'], rows.PetID.to_numpy(str))
        return [data[k].astype('f') for k in keys]


def base(rows, speed, groups, vectors, tr, va):
    assert not np.intersect1d(groups[tr],groups[va]).size
    x = build_base_features(rows, common_breeds(rows.iloc[tr]))
    for col in CATEGORICAL_COLS:
        codes = {v:i for i,v in enumerate(sorted(x[col].iloc[tr].unique()))}
        x[col] = x[col].map(codes).fillna(-1).astype(int)
    model = LGBMClassifier(n_estimators=165, num_leaves=12, learning_rate=.045,
                           n_jobs=3, verbosity=-1, random_state=42)
    model.fit(x.iloc[tr],speed[tr],categorical_feature=CATEGORICAL_COLS)
    cols = [model.predict_proba(x.iloc[va])[:,1:]]
    target = (speed[tr,None] > np.arange(4)).astype('f')
    for v in vectors:
        scale = StandardScaler().fit(v[tr])
        ridge = Ridge(alpha=15000,solver='cholesky').fit(scale.transform(v[tr]),target)
        cols.append(ridge.predict(scale.transform(v[va])))
    cols.append(fit_text_logit(rows.iloc[tr],rows.iloc[va],speed[tr]>=3)[1])
    return np.column_stack(cols)


def head(x, y, test, c=.1):
    return LogisticRegression(C=c,max_iter=500).fit(x,y).predict_proba(test)[:,1]


def heads(inner, outer, speed, ctx, test_ctx):
    scale = StandardScaler().fit(inner)
    a,b = scale.transform(inner),scale.transform(outer)
    y = speed>=3
    shared = head(a,y,b)
    survival = np.ones(len(b))
    mass = []
    for band in range(4):
        active = speed>=band
        cont = head(a[active],speed[active]>band,b)
        mass.append(survival*(1-cont))
        survival *= cont
    mass = np.column_stack([*mass,survival])
    np.testing.assert_allclose(mass.sum(1),1)
    timing = mass[:,3:].sum(1)
    special = shared.copy()
    for label in (1,2):
        mask = ctx==label
        if (test_ctx==label).any():
            local = head(a[mask],y[mask],b[test_ctx==label],.025)
            special[test_ctx==label] = .5*(special[test_ctx==label]+local)

    def interactions(z, group):
        return np.column_stack([z]+[np.column_stack([z,np.ones(len(z))])*
                                    (group==label)[:,None] for label in (1,2,3)])
    # Logistic stacking estimates context-specific weights and calibration intercepts.
    contextual = head(interactions(a,ctx),y,interactions(b,test_ctx),.04)
    return dict(shared=shared,timing=timing,special=special,context=contextual),mass


def main():
    rows = development_rows()
    speed = rows.AdoptionSpeed.to_numpy(int)
    y = (speed>=3).astype(int)
    groups = rows.RescuerID.to_numpy()
    young = (rows.Age<4)&(rows.Quantity==1)
    ctx = np.where(young,rows.Type,np.where(rows.Type==2,3,0))
    vectors = load(rows,'ceiling/text_features.npz',['text'])
    vectors += load(rows,'ceiling/image_features.npz',['dino','siglip'])
    first = load(rows,'ceiling/image_features_first.npz',['dino','siglip'])
    # Difference between lead photo and pooled representation measures extra views.
    vectors.append(np.column_stack([x-z for x,z in zip(vectors[1:],first)]))
    scores = {k:np.full(len(y),np.nan) for k in ('shared','timing','special','context')}
    scores['semantic_only'] = np.full(len(y),np.nan)
    mass = np.zeros((len(y),5))
    for i,(tr,va) in enumerate(GroupKFold(5).split(rows,y,groups)):
        inner = np.full((len(tr),4*(1+len(vectors))+1),np.nan)
        for fit,val in GroupKFold(3).split(tr,groups=groups[tr]):
            inner[val] = base(rows,speed,groups,vectors,tr[fit],tr[val])
        outer = base(rows,speed,groups,vectors,tr,va)
        control,_ = heads(inner[:,:-1],outer[:,:-1],speed[tr],ctx[tr],ctx[va])
        scores['semantic_only'][va] = .5*(control['context']+control['timing'])
        pred,mass[va] = heads(inner,outer,speed[tr],ctx[tr],ctx[va])
        for key,p in pred.items():
            scores[key][va] = p
        print('Completed fold',i+1,flush=True)
    scores['guarded'], = load(rows,'kernel_screen/oof.npz',['guarded'])
    scores['combined'] = .75*scores['guarded']+.125*(scores['context']+scores['timing'])
    scores['control'] = .75*scores['guarded']+.25*scores['semantic_only']
    report = {}
    for key,p in scores.items():
        assert np.all((p>=0)&(p<=1))
        report[key] = {}
        for name,m in dict(all=np.ones(len(y),bool),puppies=ctx==1,kittens=ctx==2,
                           boundary=np.isin(speed,[2,3]),missing=rows.PhotoAmt.to_numpy()==0).items():
            r = metrics(y[m],p[m])
            bins = np.minimum((p[m]*10).astype(int),9)
            r['ece10'] = np.abs(np.bincount(bins,weights=p[m]-y[m])).sum()/m.sum()
            r['f1'] = 2*r['tp']/max(1,y[m].sum()+r['tp']+r['fp'])
            report[key][name] = r
        print(key, report[key]['all']['accuracy'])
    dest = ROOT/'v3_time_text'
    dest.mkdir(exist_ok=True)
    (dest/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    np.savez_compressed(dest/'oof.npz',pet=rows.PetID.to_numpy(str),mass=mass,**scores)


if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
