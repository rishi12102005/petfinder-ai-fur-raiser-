"""Standalone V10 training and inference. No pretrained weights or features."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from lightgbm import LGBMClassifier
from sklearn.pipeline import make_pipeline,FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score,accuracy_score,precision_score,recall_score,f1_score,brier_score_loss
from threadpoolctl import threadpool_limits
from v10_raw import OUT,rows,decode
from v10_image import splits,ConvNet,aggregate

FIELDS='Type Age Breed1 Breed2 Gender Color1 Color2 Color3 MaturitySize FurLength Vaccinated Dewormed Sterilized Health Quantity Fee State VideoAmt PhotoAmt'.split()
CATS=['State','Breed1','Breed2','segment']


def inputs(d):
    x=d[FIELDS].astype(float).copy()
    text=d.Description.fillna('').astype(str).str.normalize('NFKC').str.casefold()
    x['named']=d.Name.fillna('').astype(str).str.strip().ne('').astype(int)
    x['words']=text.str.count(r'\w+')
    x['chars']=text.str.len()
    x['log_age']=np.log1p(x.Age)
    x['segment']=x.Type*100+(x.Quantity>1)*10+np.searchsorted([1,3,6,12,36,72],x.Age)
    x['cost']=x.Fee/x.Quantity.clip(lower=1)
    x['pictures']=x.PhotoAmt/x.Quantity.clip(lower=1)
    x['unknown']=(x[['Vaccinated','Dewormed','Sterilized']]==3).sum(axis=1)
    x['care']=(x[['Vaccinated','Dewormed','Sterilized']]==1).sum(axis=1)
    x['young']=x.Age<=3
    x['litter']=x.Quantity>1
    x['mixed']=x.Breed2>0
    x['no_fee']=x.Fee==0
    x['colours']=(x[['Color1','Color2','Color3']]>0).sum(axis=1)
    return x,text.to_numpy()


def table(x,codes):
    t=x.copy()
    for c,mapping in codes.items():
        t[c]=x[c].map(mapping).astype(float)
    return t


def train(x,txt,s):
    codes={}
    for c in CATS:
        counts=x[c].value_counts()
        codes[c]={k:i for i,k in enumerate(sorted(counts[counts>=10].index))}
    t=table(x,codes)
    def tree(target,leaves):
        model=LGBMClassifier(num_leaves=leaves,n_estimators=200,learning_rate=.04,
            reg_lambda=3,min_child_samples=32,random_state=43,n_jobs=3,verbosity=-1)
        return model.fit(t,target,categorical_feature=CATS)
    trees=[tree(s>=3,12),tree(s,9)]
    vec=FeatureUnion([('words',TfidfVectorizer(ngram_range=(1,2),min_df=4,max_features=15000,
                        sublinear_tf=True,dtype=np.float32)),
                      ('chars',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,4),min_df=6,
                        max_features=16000,sublinear_tf=True,dtype=np.float32))])
    lang=make_pipeline(vec,LogisticRegression(C=.55,solver='liblinear',random_state=7,max_iter=500))
    lang.fit(txt,s>=3)
    return codes,trees,lang


def combine(base,x,txt,z):
    codes,trees,lang=base
    t=table(x,codes)
    a=trees[0].predict(t,raw_score=True)
    b=trees[1].predict_proba(t)
    c=lang.decision_function(txt)
    return np.column_stack([a,b[:,1:],c,z,x.PhotoAmt.to_numpy()>0])


def evaluate(y,p):
    pred=p>=.5
    return dict(accuracy=accuracy_score(y,pred),auc=roc_auc_score(y,p),precision=precision_score(y,pred),
        recall=recall_score(y,pred),f1=f1_score(y,pred),brier=brier_score_loss(y,p),
        top20=float(y[np.argsort(-p)[:round(.2*len(p))]].mean()))


def main():
    d=rows()
    x,text=inputs(d)
    s=d.AdoptionSpeed.to_numpy()
    y=(s>=3).astype(int)
    results={name:np.full(len(y),np.nan) for name in ('profile','text','image','full','refit')}
    for k,tr,cal,va in splits(d):
        idx=np.r_[cal,va]
        with np.load(OUT/f'cnn{k}.npz') as cnn:
            np.testing.assert_array_equal(cnn['ids'],d.PetID.to_numpy(str)[idx])
            z=cnn['z']
        base=train(x.iloc[tr],text[tr],s[tr])
        design=combine(base,x.iloc[idx],text[idx],z)
        for name,cols in [('profile',slice(0,6)),('text',slice(5,6)),('image',slice(6,None)),('full',slice(None))]:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=.055,max_iter=500))
            model.fit(design[:len(cal),cols],y[cal])
            results[name][va]=model.predict_proba(design[len(cal):,cols])[:,1]
        # Refit the tabular and lexical predictors on every outer training
        # rescuer after learning the fusion weights on the calibration split.
        outer=np.r_[tr,cal]
        base=train(x.iloc[outer],text[outer],s[outer])
        val=combine(base,x.iloc[va],text[va],z[len(cal):])
        results['refit'][va]=model.predict_proba(val)[:,1]
        file=OUT/f'refit{k}.joblib'
        joblib.dump((base,model),file,compress=3)
        restored,head=joblib.load(file)
        check=combine(restored,x.iloc[va[:8]],text[va[:8]],z[len(cal):len(cal)+8])
        np.testing.assert_allclose(head.predict_proba(check)[:,1],results['refit'][va[:8]])
        print('Completed',k+1,flush=True)
    report={}
    for name,p in results.items():
        assert np.isfinite(p).all()
        report[name]=evaluate(y,p)
        report[name]['cutoffs']={str(t):dict(accuracy=accuracy_score(y,p>=t),
            precision=precision_score(y,p>=t),recall=recall_score(y,p>=t),
            f1=f1_score(y,p>=t)) for t in (.45,.475,.5)}
        for group,m in dict(puppies=(d.Type==1)&(d.Age<4)&(d.Quantity==1),
                            kittens=(d.Type==2)&(d.Age<4)&(d.Quantity==1),boundary=np.isin(s,[2,3])).items():
            report[name][group]=evaluate(y[m],p[m])
    np.savez_compressed(OUT/'oof.npz',pet=d.PetID.to_numpy(str),**results)
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print({k: (r['accuracy'],r['auc'],r['recall']) for k,r in report.items()})


def predict(profile,paths):
    import torch
    torch.set_num_threads(3)
    row=json.loads(profile.read_text(encoding='utf-8-sig'))
    row.setdefault('Name','')
    row.setdefault('Description','')
    row.setdefault('PhotoAmt',len(paths))
    if row['PhotoAmt']!=len(paths) or row['Type'] not in (1,2) or row['Quantity']<1:
        raise ValueError('Check photo count, species and quantity')
    x,t=inputs(pd.DataFrame([row]))
    images=np.asarray([decode(path) for path in paths])
    values=[]
    for k in range(5):
        net=ConvNet()
        net.load_state_dict(torch.load(OUT/f'cnn{k}.pt',map_location='cpu',weights_only=True))
        z=aggregate(net.eval(),images,np.array([len(images)]),np.array([0]))
        base,head=joblib.load(OUT/f'refit{k}.joblib')
        values.append(head.predict_proba(combine(base,x,t,z))[0,1])
    print(json.dumps(dict(long_wait=float(np.mean(values)),fold_scores=values)))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--profile',type=Path)
    cli.add_argument('photos',nargs='*',type=Path)
    args=cli.parse_args()
    with threadpool_limits(limits=3):
        if args.profile:
            predict(args.profile,args.photos)
        else:
            main()
