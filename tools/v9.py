"""Train a standalone adoption model from labels and fixed generic embeddings."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from scipy.special import logit
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import make_pipeline
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits

DATA=Path(__file__).resolve().parents[1]/'data'
OUT=DATA/'review/v9'
FIELDS='Type Age Breed1 Breed2 Gender Color1 Color2 Color3 MaturitySize FurLength Vaccinated Dewormed Sterilized Health Quantity Fee State VideoAmt PhotoAmt'.split()
CATS=['State','Breed1','Breed2','segment','Type','Gender','Color1']


def inputs(df,emb):
    x=df[FIELDS].copy().astype(float)
    text=df.Description.fillna('').astype(str).str.casefold()
    x['named']=df.Name.fillna('').str.strip().ne('').astype(int)
    x['words']=text.str.count(r'\w+')
    x['length']=text.str.len()
    x['ideographs']=text.str.count('[一-鿿]')
    x['segment']=x.Type*100+(x.Quantity>1)*10+np.searchsorted([1,3,6,12,36,72],x.Age)
    x['cost']=x.Fee/x.Quantity.clip(lower=1)
    x['photos']=x.PhotoAmt/x.Quantity.clip(lower=1)
    x['young']=x.Age<=3
    x['care']=(x[['Sterilized','Dewormed','Vaccinated']]==1).sum(axis=1)
    x['unknown']=(x[['Sterilized','Dewormed','Vaccinated']]==3).sum(axis=1)
    x['colors']=(x[['Color1','Color2','Color3']]>0).sum(axis=1)
    for k in ('dino','siglip'):
        a,b=emb[k],emb[k+'_lead']
        x[k+'_similarity']=(a*b).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-7)
    return x,text.to_numpy()


def tree_inputs(frame,codes):
    x=frame.copy()
    for c in CATS:
        x[c]=x[c].map(codes[c]).fillna(-1).astype(int)
    return x


def train_base(x,text,emb,s,tr):
    codes={c:{v:i for i,v in enumerate(sorted(x[c].iloc[tr].unique()))} for c in CATS}
    table=tree_inputs(x.iloc[tr],codes)
    def tree(target,leaves):
        return LGBMClassifier(n_estimators=180,num_leaves=leaves,learning_rate=.04,
            min_child_samples=42,reg_lambda=3,colsample_bytree=.86,n_jobs=3,random_state=90,
            verbosity=-1).fit(table,target,categorical_feature=CATS)
    trees=[tree(s[tr]>=3,12),tree(s[tr],9)]
    words=make_pipeline(TfidfVectorizer(max_features=16000,min_df=4,ngram_range=(1,2),
        sublinear_tf=True,dtype=np.float32),LogisticRegression(C=.65,max_iter=350,solver='liblinear',random_state=42))
    words.fit(text[tr],s[tr]>=3)
    heads={}
    for k,v in emb.items():
        idx=tr if k=='text' else tr[x.PhotoAmt.to_numpy()[tr]>0]
        # Joint cumulative targets and a conditional contrast for the middle categories.
        labels=s[idx]
        target=np.column_stack([labels[:,None]>np.arange(4),(labels==3).astype(int)-(labels==2)]).astype('f')
        head=make_pipeline(StandardScaler(),Ridge(alpha=12*v.shape[1],solver='cholesky'))
        head.fit(v[idx],target)
        heads[k]=(head,target.mean(0))
    return codes,trees,words,heads


def transform(model,x,text,emb,idx):
    codes,trees,words,heads=model
    table=tree_inputs(x.iloc[idx],codes)
    b=trees[0].predict_proba(table)[:,1]
    m=trees[1].predict_proba(table)
    cols=[logit(b),m[:,1:],logit(m[:,3:].sum(1)),words.decision_function(text[idx])]
    has=x.PhotoAmt.to_numpy()[idx]>0
    for k,(head,center) in heads.items():
        z=head.predict(emb[k][idx])-center
        if k!='text':
            z[~has]=0
        cols.append(z)
    return np.column_stack(cols+[has])


def fit(x,text,emb,s,g,tr):
    z=None
    for a,b in GroupKFold(3).split(tr,groups=g[tr]):
        assert not np.intersect1d(g[tr[a]],g[tr[b]]).size
        base=train_base(x,text,emb,s,tr[a])
        val=transform(base,x,text,emb,tr[b])
        if z is None:
            z=np.full((len(tr),val.shape[1]),np.nan)
        z[b]=val
    assert np.isfinite(z).all()
    scaler=StandardScaler().fit(z)
    y=s[tr]
    # Independent risk and five-category likelihoods, fitted on unseen rescuers.
    direct=LogisticRegression(C=.025,max_iter=600).fit(scaler.transform(z),y>=3)
    ordinal=LogisticRegression(C=.012,max_iter=600).fit(scaler.transform(z),y)
    return train_base(x,text,emb,s,tr),scaler,direct,ordinal


def predict(model,x,text,emb,idx):
    base,scale,direct,ordinal=model
    z=scale.transform(transform(base,x,text,emb,idx))
    p=direct.predict_proba(z)[:,1]
    mass=ordinal.predict_proba(z)
    return p,mass


def data():
    d=pd.read_csv(DATA/'petfinder-adoption-prediction/train/train.csv')
    ix,_=next(GroupShuffleSplit(1,test_size=.15,random_state=20270228).split(d,groups=d.RescuerID))
    d=d.iloc[ix].reset_index(drop=True)
    assert d.PetID.is_unique and d.RescuerID.notna().all()
    emb={}
    for file,keys,suffix in [('text_features',['text'],''),('image_features',['dino','siglip'],''),
                              ('image_features_first',['dino','siglip'],'_lead')]:
        with np.load(DATA/'review/ceiling'/(file+'.npz')) as f:
            np.testing.assert_array_equal(f['pet'],d.PetID.to_numpy(str))
            for k in keys:
                emb[k+suffix]=f[k].astype('f')
    return d,emb


def main():
    OUT.mkdir(exist_ok=True)
    d,emb=data()
    x,text=inputs(d,emb)
    s=d.AdoptionSpeed.to_numpy(int)
    y=(s>=3).astype(int)
    g=d.RescuerID.to_numpy()
    p=np.full(len(d),np.nan)
    mass=np.zeros((len(d),5))
    for i,(tr,va) in enumerate(GroupKFold(5).split(x,groups=g)):
        assert not np.intersect1d(g[tr],g[va]).size
        model=fit(x,text,emb,s,g,tr)
        p[va],mass[va]=predict(model,x,text,emb,va)
        print('Fold',i+1,flush=True)
    np.testing.assert_allclose(mass.sum(1),1)
    assert np.isfinite(p).all()
    # Fit final standalone artifact before opening prior score files.
    final=fit(x,text,emb,s,g,np.arange(len(d)))
    file=OUT/'adoption.joblib'
    joblib.dump(final,file,compress=3)
    idx=np.arange(50)
    for a,b in zip(predict(final,x,text,emb,idx),predict(joblib.load(file),x,text,emb,idx)):
        np.testing.assert_allclose(a,b,atol=1e-7)
    np.savez_compressed(OUT/'oof.npz',pet=d.PetID.to_numpy(str),risk=p,mass=mass)
    with np.load(DATA/'review/v4_control/oof.npz') as ref:
        np.testing.assert_array_equal(ref['pet'],d.PetID.to_numpy(str))
        v4=ref['v4']
    report={}
    for name,r in dict(v9=p,v9_time=mass[:,3:].sum(1),v4=v4).items():
        flag=r>=.5
        m=dict(auc=roc_auc_score(y,r),accuracy=accuracy_score(y,flag),precision=precision_score(y,flag),
            recall=recall_score(y,flag),f1=f1_score(y,flag),brier=brier_score_loss(y,r),
            ap=average_precision_score(y,r),top20=float(y[np.argsort(-r)[:2552]].mean()))
        for label,mask in dict(near=np.isin(s,[2,3]),kittens=(d.Type==2)&(d.Age<4)&(d.Quantity==1),
                               puppies=(d.Type==1)&(d.Age<4)&(d.Quantity==1)).items():
            m[label]=roc_auc_score(y[mask],r[mask])
        report[name]=m
        print(name,m)
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
