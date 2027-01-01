"""V5 multilingual lexical controls and matched day-seven retrospective study."""
import json
import re
import unicodedata
import numpy as np
from scipy.special import expit, logit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from kernel_screen import ROOT, development_rows, metrics

CJK=re.compile(r'[\u3400-\u9fff]')
MALAY=re.compile(r'\b(?:untuk|dan|yang|kucing|anjing|saya|dalam|sudah|boleh|dengan|jantan|betina|nak|bulan)\b')


def clean(s):
    s=unicodedata.normalize('NFKC',s).casefold()
    s=re.sub(r'https?://\S+|www\.\S+',' link ',s)
    s=re.sub(r'(?<!\w)\+?\d(?:[\s()-]*\d){7,}',' contact ',s)
    return ' '.join(CJK.sub(lambda m:' '+m[0]+' ',s).split())


def conditional(mass):
    assert mass.ndim==2 and mass.shape[1]==5 and np.all(mass>=0)
    np.testing.assert_allclose(mass.sum(1),1)
    remaining=mass[:,2:].sum(1)
    if np.any(remaining<=0):
        raise ValueError('No survival probability at day seven')
    return mass[:,3:].sum(1)/remaining


def stats(y,p,groups):
    out=metrics(y,p)
    out['specificity']=1-out['fp']/int((y==0).sum())
    out['balanced_accuracy']=(out['recall']+out['specificity'])/2
    out['f1']=2*out['tp']/(int(y.sum())+out['tp']+out['fp'])
    out['rescuers']=len(np.unique(groups))
    return out


def main():
    rows=development_rows()
    y=(rows.AdoptionSpeed>=3).to_numpy(int)
    active=(rows.AdoptionSpeed>=2).to_numpy()
    group=rows.RescuerID.to_numpy()
    text=rows.Description.fillna('').map(clean).to_numpy()
    def load(folder,key):
        with np.load(ROOT/folder/'oof.npz') as f:
            np.testing.assert_array_equal(f['pet'],rows.PetID.to_numpy(str))
            return f[key]
    mass=load('v3_time_text','mass')
    prior=load('v4_control','v4')
    adjusted=conditional(mass)
    lexical=np.full(len(y),np.nan)
    day7=np.full(len(y),np.nan)
    baseline=np.zeros(len(y))
    for tr,va in GroupKFold(5).split(text,y,group):
        assert set(group[tr]).isdisjoint(group[va])
        # Learn vocabulary on training rescuers only. Character features
        # cross word boundaries to retain sequences of Chinese characters.
        vec=FeatureUnion([
            ('word',TfidfVectorizer(ngram_range=(1,2),token_pattern=r'(?u)\b\w+\b',
                                    min_df=4,max_features=30000,sublinear_tf=True)),
            ('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=6,
                                    max_features=50000,sublinear_tf=True))])
        x=vec.fit_transform(text[tr])
        v=vec.transform(text[va])
        def fit(mask):
            return LogisticRegression(C=1.5,max_iter=500,solver='liblinear',random_state=42).fit(
                x[mask],y[tr][mask]).predict_proba(v)[:,1]
        lexical[va]=fit(np.ones(len(tr),bool))
        day7[va]=fit(active[tr])
        baseline[va]=y[tr][active[tr]].mean()
    models={'v4':prior,'lexical':lexical,
            'v5':expit(.9*logit(prior)+.1*logit(lexical))}
    day_models={'prevalence':baseline,'v4_at_listing':prior,'timing_at_listing':mass[:,3:].sum(1),
                'updated':adjusted,'lexical7':day7,'updated_blend':.9*adjusted+.1*day7}
    report={'day7':{},'listing':{}}
    for key,p in day_models.items():
        report['day7'][key]=stats(y[active],p[active],group[active])
    report['day7']['positive_fraction']=float(y[active].mean())
    for label,m in [('all',np.ones(len(y),bool)),('chinese_characters',np.array([bool(CJK.search(t)) for t in text])),
                    ('malay_markers',np.array([bool(MALAY.search(t)) for t in text])),
                    ('boundary',np.isin(rows.AdoptionSpeed,[2,3]))]:
        report['listing'][label]={k:stats(y[m],p[m],group[m]) for k,p in models.items()}
    # Matched rescuer bootstrap of the day-seven update versus the same timing model.
    _,ix=np.unique(group[active],return_inverse=True)
    a=day_models['timing_at_listing'][active]
    b=adjusted[active]
    t=y[active]
    delta=((b>=.5)==t).astype(int)-((a>=.5)==t).astype(int)
    rng=np.random.default_rng(72)
    hits=np.bincount(ix,weights=delta)
    counts=np.bincount(ix)
    draws=[]
    for _ in range(2000):
        picked=rng.integers(len(counts),size=len(counts))
        draws.append(hits[picked].sum()/counts[picked].sum())
    report['day7']['accuracy_delta_99']=np.quantile(draws,[.005,.995]).tolist()
    dest=ROOT/'v5'
    dest.mkdir(exist_ok=True)
    (dest/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    np.savez_compressed(dest/'oof.npz',pet=rows.PetID.to_numpy(str),**models,
                        active=active,updated=np.where(active,adjusted,np.nan))
    print(report['day7']['updated'],report['listing']['all']['v5'])


if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
