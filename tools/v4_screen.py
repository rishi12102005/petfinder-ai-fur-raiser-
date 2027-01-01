"""Matched V3 controls and nested V4 multimodal forecasting on development rows."""
import json
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from lightgbm import LGBMClassifier
from kernel_screen import ROOT, metrics, development_rows
from evaluate_risk_ensemble import build_base_features, common_breeds, CATEGORICAL_COLS
from v3_time import load

DEST=ROOT/'v4_control'


def folds(groups):
    return list(GroupKFold(5).split(groups,groups=groups))


def probe(x,y,tr,va):
    s=StandardScaler().fit(x[tr])
    return LogisticRegression(C=.0004,max_iter=500).fit(s.transform(x[tr]),y[tr]).predict_proba(s.transform(x[va]))[:,1]


def controls(rows,y,groups,profile,vectors):
    import torch
    torch.set_num_threads(3)
    results={}
    for name in ('vision','language'):
        have=rows.PhotoAmt.to_numpy()>0 if name=='vision' else np.ones(len(rows),bool)
        small,large=(vectors[k] for k in (('vision112','vision224') if name=='vision' else ('language96','language256')))
        out={key:profile.copy() for key in ('full','head_only','regularized','larger')}
        for fold,(tr,va) in enumerate(folds(groups)):
            tr,va=tr[have[tr]],va[have[va]]
            with np.load(ROOT/f'v3_full/{name}_{fold}.npz') as z:
                np.testing.assert_array_equal(z['ids'],rows.PetID.to_numpy(str)[va])
                out['full'][va]=z['pred']
            torch.manual_seed(275+fold)
            head=torch.nn.Linear(small.shape[1],1)
            opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
            order=np.random.default_rng(275+fold).permutation(tr)
            for i in range(0,len(order),32):
                batch=order[i:i+32]
                logits=head(torch.from_numpy(small[batch])).flatten()
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor(y[batch],dtype=torch.float32))
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                out['head_only'][va]=head(torch.from_numpy(small[va])).flatten().sigmoid().numpy()
            out['regularized'][va]=probe(small,y,tr,va)
            out['larger'][va]=probe(large,y,tr,va)
        results[name]={key:metrics(y[have],p[have]) for key,p in out.items()}
    text,=load(rows,'ceiling/text_features.npz',['text'])
    p=np.empty(len(rows))
    for tr,va in folds(groups):
        p[va]=probe(text,y,tr,va)
    results['language']['e5']=metrics(y,p)
    return results


def features(rows,speed,groups,blocks,tr,va):
    assert not np.intersect1d(groups[tr],groups[va]).size
    y=(speed>=3).astype(int)
    x=build_base_features(rows,common_breeds(rows.iloc[tr]))
    for col in CATEGORICAL_COLS:
        codes={k:i for i,k in enumerate(sorted(x[col].iloc[tr].unique()))}
        x[col]=x[col].map(codes).fillna(-1).astype(int)
    args=dict(learning_rate=.045,n_estimators=165,num_leaves=12,n_jobs=3,verbosity=-1,random_state=42)
    def tree(t):
        net=LGBMClassifier(**args).fit(x.iloc[tr],t[tr],categorical_feature=CATEGORICAL_COLS)
        return net.predict_proba(x.iloc[va])[:,1:]
    cols=[tree(y),tree(speed)]
    # Learn both overall and near-boundary contrasts. The outcome categories
    # determine training targets only. No test listing's category is an input.
    for modality,v in blocks.items():
        photo=modality in ('vision224','dino','siglip','pe')
        active=rows.PhotoAmt.to_numpy()>0 if photo else np.ones(len(y),bool)
        train=tr[active[tr]]
        test=va[active[va]]
        s=StandardScaler().fit(v[train])
        target=np.column_stack([y[train],speed[train]==2,speed[train]==3,speed[train]==4]).astype('f')
        reg=Ridge(alpha=15*v.shape[1],solver='cholesky').fit(s.transform(v[train]),target)
        pred=np.zeros((len(va),4))
        pred[active[va]]=reg.predict(s.transform(v[test]))-target.mean(0)
        cols.append(pred)
    cols.append((rows.PhotoAmt.to_numpy()[va]>0).astype(float))
    return np.column_stack(cols)


def stack(a,b,speed):
    scale=StandardScaler().fit(a)
    a,b=scale.transform(a),scale.transform(b)
    def fit(mask,label):
        return LogisticRegression(C=.015,max_iter=500).fit(a[mask],label[mask]).predict_proba(b)[:,1]
    all_rows=np.ones(len(speed),bool)
    direct=fit(all_rows,speed>=3)
    middle=fit(all_rows,np.isin(speed,[2,3]))
    near=fit(np.isin(speed,[2,3]),speed==3)
    far=fit(~np.isin(speed,[2,3]),speed==4)
    return direct,middle*near+(1-middle)*far


def choose_cut(a,speed,groups):
    # Operates only on the outer training fold's out-of-fold features.
    scores=np.full(len(speed),np.nan)
    for fit,val in GroupKFold(3).split(a,groups=groups):
        direct,mix=stack(a[fit],a[val],speed[fit])
        scores[val]=(direct+mix)/2
    assert np.isfinite(scores).all()
    cuts=np.linspace(.40,.60,41)
    accuracy=((scores[:,None]>=cuts)==(speed[:,None]>=3)).mean(axis=0)
    eligible=cuts[accuracy==accuracy.max()]
    return float(eligible[np.argmin(abs(eligible-.5))])


def main():
    rows=development_rows()
    groups=rows.RescuerID.to_numpy()
    speed=rows.AdoptionSpeed.to_numpy(int)
    y=(speed>=3).astype(int)
    profile,guarded=load(rows,'kernel_screen/oof.npz',['profile','guarded'])
    vectors={k:load(rows,'v4_control/'+k+'.npz',['x'])[0] for k in ('vision112','vision224','language96','language256')}
    report={'controls':controls(rows,y,groups,profile,vectors)}
    blocks={k:vectors[k] for k in ('vision224','language256')}
    blocks['dino'],blocks['siglip']=load(rows,'ceiling/image_features.npz',['dino','siglip'])
    blocks['e5'],=load(rows,'ceiling/text_features.npz',['text'])
    blocks['pe']=np.load(ROOT/'encoders/pe_browser.npy',mmap_mode='r')
    np.testing.assert_array_equal(np.any(blocks['pe']!=0,axis=1),rows.PhotoAmt.to_numpy()>0)
    scores=dict(guarded=guarded,direct=np.full(len(y),np.nan),boundary_mix=np.full(len(y),np.nan))
    cutoffs=np.full(len(y),np.nan)
    cuts=[]
    for tr,va in folds(groups):
        b=features(rows,speed,groups,blocks,tr,va)
        a=np.full((len(tr),b.shape[1]),np.nan)
        for fit,val in GroupKFold(3).split(tr,groups=groups[tr]):
            a[val]=features(rows,speed,groups,blocks,tr[fit],tr[val])
        scores['direct'][va],scores['boundary_mix'][va]=stack(a,b,speed[tr])
        cutoffs[va]=choose_cut(a,speed[tr],groups[tr])
        cuts.append(cutoffs[va[0]])
    base=(scores['direct']+scores['boundary_mix'])/2
    report['cutoff_test']=dict(cuts=cuts,standard=float(((base>=.5)==y).mean()),
        learned=float(((base>=cutoffs)==y).mean()),tp=int(y[base>=cutoffs].sum()),
        fp=int((1-y[base>=cutoffs]).sum()))
    scores['v4']=.5*guarded+.25*(scores['direct']+scores['boundary_mix'])
    young=(rows.Quantity==1)&(rows.Age<4)
    for name,p in scores.items():
        assert np.all((p>=0)&(p<=1))
        report[name]={}
        for key,m in dict(all=np.ones(len(y),bool),near=np.isin(speed,[2,3]),far=~np.isin(speed,[2,3]),
                          puppies=young&(rows.Type==1),kittens=young&(rows.Type==2)).items():
            report[name][key]=metrics(y[m],p[m])
    owners,idx=np.unique(groups,return_inverse=True)
    delta=((scores['v4']>=.5)==y).astype(int)-((guarded>=.5)==y).astype(int)
    counts=np.bincount(idx)
    gains=np.bincount(idx,weights=delta)
    rng=np.random.default_rng(42)
    dist=[]
    for _ in range(2000):
        pick=rng.integers(len(owners),size=len(owners))
        dist.append(gains[pick].sum()/counts[pick].sum())
    report['paired_accuracy_delta_99']=np.quantile(dist,[.005,.995]).tolist()
    report['required_extra_correct_for_80']=int(np.ceil(.8*len(y))-((scores['v4']>=.5)==y).sum())
    (DEST/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    np.savez_compressed(DEST/'oof.npz',pet=rows.PetID.to_numpy(str),**scores)
    print(report['v4']['all'])


if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
