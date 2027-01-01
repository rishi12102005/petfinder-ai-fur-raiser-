"""V8 development screen. Reuses V4 folds and frozen representations."""
import json
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from lightgbm import LGBMClassifier
from kernel_screen import ROOT,development_rows,metrics
from v4_screen import features,load
from verify_run import sponsor_text_figures

dest=ROOT/'v8'
dest.mkdir(exist_ok=True)


def breed_rate(key, species, y, train, valid, strength=10):
    """Estimate held-out breed rates using only fit rows and a species prior."""
    from collections import defaultdict
    counts = defaultdict(lambda: [0, 0])
    for i in train:
        for group in [(species[i],), (species[i],key[i])]:
            counts[group][0] += y[i]
            counts[group][1] += 1
    rates = []
    for i in valid:
        hits,n = counts[species[i],]
        prior = (hits+1)/(n+2)
        hits,n = counts[species[i],key[i]]
        rates.append((hits+strength*prior)/(n+strength))
    return np.asarray(rates)


def stack(x, y, test):
    """Regularized logistic stack for heads oriented toward the same outcome."""
    from scipy.optimize import minimize
    from scipy.special import expit
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    def loss(w):
        logits = z @ w[1:] + w[0]
        err = expit(logits)-y
        value = np.sum(np.logaddexp(0,logits)-y*logits) + .5*np.dot(w[1:],w[1:])
        return value, np.r_[err.sum(), z.T @ err + w[1:]]
    result = minimize(loss, np.zeros(z.shape[1]+1), jac=True,
                      bounds=[(None,None)]+[(0,None)]*z.shape[1])
    if not result.success:
        raise RuntimeError(result.message)
    w = result.x
    return expit(scaler.transform(test) @ w[1:]+w[0]), w[1:]


def extra(d):
    import cv2
    import pandas as pd
    patterns=['friendly|playful|manja|mesra|亲人','indoor|dalam rumah|室内','urgent|segera|急',
              'injur|surgery|treatment|rawatan|治疗','transport|deliver|hantar|接送',
              'bonded|together|bersama|一起','litter trained|toilet trained|猫砂',
              'deposit|adoption fee|bayaran|领养费','children|kids|kanak|小孩',
              'follow.up|home visit|家访','aggress|garang|凶','shy|timid|takut|胆小']
    text=d.Description.fillna('').str.casefold()
    x=pd.DataFrame({str(i):text.str.contains(p).astype(int) for i,p in enumerate(patterns)})
    x['unknown_care']=(d[['Vaccinated','Dewormed','Sterilized']]==3).sum(axis=1)
    x['fee_per_pet']=d.Fee/d.Quantity.clip(lower=1)
    x['age_size']=np.log1p(d.Age)*d.MaturitySize
    x['age_type']=np.log1p(d.Age)*d.Type
    path=dest/'foreground.npz'
    if not path.exists():
        cv2.setNumThreads(1)
        cv2.setRNGSeed(84)
        pixels=np.load(ROOT/'encoders/first_pixels.npy',mmap_mode='r')
        have=np.flatnonzero(d.PhotoAmt.to_numpy()>0)
        assert len(have)==len(pixels)
        visual=np.zeros((len(d),6))
        for i,img in zip(have,pixels):
            a=cv2.resize(img,(48,48),interpolation=cv2.INTER_AREA)
            gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
            mask=np.zeros(gray.shape,np.uint8)
            cv2.grabCut(a,mask,(5,4,38,40),None,None,1,cv2.GC_INIT_WITH_RECT)
            fg=mask%2==1
            visual[i]=[gray.mean(),gray.std(),cv2.Laplacian(gray,cv2.CV_32F).var(),
                       fg.mean(),gray[fg].mean()-gray[~fg].mean() if fg.any() else 0,gray[~fg].std()]
        np.savez(path,pet=d.PetID.to_numpy(str),x=visual)
    return np.column_stack([x,load(d,'v8/foreground.npz',['x'])[0]])


def main():
    d=development_rows()
    g=d.RescuerID.to_numpy()
    s=d.AdoptionSpeed.to_numpy()
    y=(s>=3).astype(int)
    v4,=load(d,'v4_control/oof.npz',['v4'])
    profile,=load(d,'kernel_screen/oof.npz',['profile'])
    blocks={k:load(d,'v4_control/'+k+'.npz',['x'])[0] for k in ('vision224','language256')}
    blocks['dino'],blocks['siglip']=load(d,'ceiling/image_features.npz',['dino','siglip'])
    blocks['e5'],=load(d,'ceiling/text_features.npz',['text'])
    blocks['pe']=np.load(ROOT/'encoders/pe_browser.npy',mmap_mode='r')
    extra_x=extra(d)
    cats=d.Type.to_numpy()==2
    young=(d.Age.to_numpy()<4)&(d.Quantity.to_numpy()==1)
    masks=[young&cats,young&~cats,~young&cats,~young&~cats,d.Age.to_numpy()>=72,
           d.Quantity.to_numpy()>1,d.Health.to_numpy()>1,d.PhotoAmt.to_numpy()==0]
    def base(tr,va):
        raw=features(d,s,g,blocks,tr,va)
        x=np.column_stack([extra_x,d[['Age','Quantity','Health','Type','PhotoAmt','Fee','State','Breed1','MaturitySize','Sterilized']]])
        survival=np.ones(len(va))
        cols=[raw]
        for k in range(3):
            active=tr[s[tr]>=k]
            model=LGBMClassifier(n_estimators=100,num_leaves=9,learning_rate=.045,n_jobs=3,verbosity=-1,random_state=42)
            model.fit(x[active],s[active]>k)
            survival*=model.predict_proba(x[va])[:,1]
            cols.append(survival.copy())
        return np.column_stack(cols)
    pred=np.full(len(y),np.nan)
    for tr,va in GroupKFold(5).split(d,y,g):
        b=base(tr,va)
        a=np.empty((len(tr),b.shape[1]))
        for fit,val in GroupKFold(3).split(tr,groups=g[tr]):
            a[val]=base(tr[fit],tr[val])
        scale=StandardScaler().fit(a)
        def design(z,idx):
            z=scale.transform(z)
            return np.column_stack([z]+[.35*np.column_stack([z,np.ones(len(idx))])*m[idx,None] for m in masks])
        head=LogisticRegression(C=.02,max_iter=800).fit(design(a,tr),y[tr])
        pred[va]=head.predict_proba(design(b,va))[:,1]
    assert np.isfinite(pred).all()
    report={}
    for key,p in [('v4',v4),('v8',pred)]:
        r=metrics(y,p)
        r['f1']=2*r['tp']/int(y.sum()+r['tp']+r['fp'])
        r['top20']=float(y[np.argsort(-p)[:2552]].mean())
        for label,m in zip(['kittens','puppies','adult_cats','adult_dogs','senior','multiple','medical','missing'],masks):
            r[label]=metrics(y[m],p[m])
        confident=(p<.28)|(p>=.72)
        r['coverage']=float(confident.mean())
        r['selective_accuracy']=float(((p[confident]>=.5)==y[confident]).mean())
        r['sponsor']=sponsor_text_figures(d,y,p,goal_scores=profile)
        report[key]=r
        print(key,r['accuracy'],r['auc'],r['top20'],r['kittens']['auc'],r['puppies']['auc'],r['sponsor']['protected'])
    (dest/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    np.savez_compressed(dest/'oof.npz',pet=d.PetID.to_numpy(str),v4=v4,v8=pred)


if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
