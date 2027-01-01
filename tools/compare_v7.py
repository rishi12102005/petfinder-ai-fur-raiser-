"""Paired development comparison. Re-run v7.py first for saved predictions."""
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from verify_run import DATA,development_rows
from itertools import combinations

d=development_rows()
y=(d.AdoptionSpeed>=3).to_numpy(int)
_,ix=np.unique(d.RescuerID,return_inverse=True)
root=DATA/'review'
def read(path,keys):
    with np.load(root/path/'oof.npz') as z:
        np.testing.assert_array_equal(z['pet'],d.PetID.to_numpy(str))
        return {k:z[k] for k in keys}
scores={**read('kernel_screen',['profile','closer']),**read('v7',['v4','v6','v7','timing'])}
def auc_fn(p):
    _,r=np.unique(p,return_inverse=True)
    def auc(w):
        a=np.bincount(r,weights=w*y)
        b=np.bincount(r,weights=w*(1-y))
        return (a*(b.cumsum()-.5*b)).sum()/(a.sum()*b.sum())
    return auc
fns={k:auc_fn(p) for k,p in scores.items()}
for k,p in scores.items():
    auc=fns[k](np.ones(len(y)))
    assert abs(auc-roc_auc_score(y,p))<1e-9
    print(k,'auc AP top20hits accuracy brier',round(auc,6),round(average_precision_score(y,p),5),y[np.argsort(-p)[:2552]].sum(),round(((p>=.5)==y).mean(),5),round(((p-y)**2).mean(),6))
rng=np.random.default_rng(27)
n=ix.max()+1
draws=[]
for _ in range(2000):
    w=np.bincount(rng.integers(n,size=n),minlength=n)[ix]
    draws.append([fns[k](w) for k in scores])
draws=np.array(draws)
for a,b in [('v4','closer'),('v7','v6'),('v7','v4'),('v6','v4')]:
    print(a,b,'95% auc delta',np.quantile(draws[:,list(scores).index(a)]-draws[:,list(scores).index(b)],[.025,.975]),'flips',((scores[a]>=.5)!=(scores[b]>=.5)).sum())
p=scores['v4']
for a,b in [(0,.3),(.3,.4),(.4,.6),(.6,.7),(.7,1)]:
    m=(p>=a)&(p<b)
    print(a,b,m.sum(),round(p[m].mean(),3),round(y[m].mean(),3),int(((p[m]>=.5)!=y[m]).sum()))
for key,m in [('kitten',(d.Age<4)&(d.Type==2)&(d.Quantity==1)),('puppy',(d.Age<4)&(d.Type==1)&(d.Quantity==1)),('near',d.AdoptionSpeed.isin([2,3]))]:
    print(key,[(k,round(roc_auc_score(y[m],s[m]),4),int(((s[m]>=.5)&(y[m]==1)).sum())) for k,s in scores.items()])
