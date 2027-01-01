"""Paired V9 evaluation under the app's actual input constraints."""
import json
import argparse
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
import v9
from v9_compare import evaluate

OUT = v9.OUT / 'routes'


def route(d, emb, mode):
    if mode == 'gallery':
        return (*v9.inputs(d, emb), emb)
    e = dict(emb)
    for k in ('dino','siglip'):
        lead = e[k+'_lead']
        e[k] = e[k+'_lead'] = lead if mode=='first' else np.zeros_like(lead)
    rows = d.assign(PhotoAmt=(d.PhotoAmt>0).astype(int) if mode=='first' else 0)
    return (*v9.inputs(rows, e), e)


def profile_inputs(d, text_embedding):
    # No pixels available does not imply the listing itself has no photos.
    blank = np.zeros((len(d),1),dtype='f')
    x,text = v9.inputs(d, {key:blank for key in ['dino','dino_lead','siglip','siglip_lead']})
    return x.drop(columns=['dino_similarity','siglip_similarity']),text,{'text':text_embedding}


def run(profile_only=False):
    OUT.mkdir(exist_ok=True)
    d, emb = v9.data()
    speed = d.AdoptionSpeed.to_numpy()
    y = (speed>=3).astype(int)
    groups = d.RescuerID.to_numpy()
    with np.load(v9.OUT.parent/'clean_slate_survival/oof.npz') as z:
        np.testing.assert_array_equal(z['pet'],d.PetID.to_numpy(str))
        folds = z['folds']
    assert set(folds)==set(range(5))
    if profile_only:
        modes = {'profile':profile_inputs(d,emb['text'])}
    else:
        modes = {k:route(d,emb,k) for k in ['gallery','first','empty']}
    predictions = {}
    for fold in range(5):
        tr, va = np.where(folds!=fold)[0], np.where(folds==fold)[0]
        assert not set(groups[tr]).intersection(groups[va])
        for train in (['profile'] if profile_only else ['gallery','first']):
            model = v9.fit(*modes[train],speed,groups,tr)
            for target in (list(modes) if train!='first' else ['first','empty']):
                key = train+'_'+target
                p, mass = v9.predict(model,*modes[target],va)
                predictions.setdefault(key,np.full(len(y),np.nan))[va]=p
                predictions.setdefault(key+'_ordinal',np.full(len(y),np.nan))[va]=mass[:,3:].sum(1)
            print('Completed',fold,train,flush=True)
    assert all(np.isfinite(p).all() for p in predictions.values())
    report = {}
    masks = dict(all=np.ones(len(y),bool),multiple=d.PhotoAmt>1,
                 kitten=(d.Type==2)&(d.Quantity==1)&(d.Age<4),
                 puppy=(d.Type==1)&(d.Quantity==1)&(d.Age<4),boundary=np.isin(speed,[2,3]))
    for key,p in predictions.items():
        report[key] = {k:evaluate(y[m],p[m]) for k,m in masks.items()}
        print(key,report[key]['all']['auc'],report[key]['all']['accuracy'])
    prefix = 'profile_' if profile_only else ''
    (OUT/(prefix+'metrics.json')).write_text(json.dumps(report,indent=2,allow_nan=False))
    np.savez_compressed(OUT/(prefix+'oof.npz'), pet=d.PetID.to_numpy(str),folds=folds,**predictions)
    mode='profile' if profile_only else 'first'
    candidate=v9.fit(*modes[mode],speed,groups,np.arange(len(y)))
    file=OUT/('profile.joblib' if profile_only else 'single.joblib')
    joblib.dump(candidate,file,compress=3)
    for obj in [candidate,joblib.load(file)]:
        p,_=v9.predict(obj,*modes[mode],np.arange(40))
        if obj is candidate:
            expected=p
        else:
            np.testing.assert_allclose(expected,p)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--profile-only',action='store_true')
    with threadpool_limits(limits=3):
        run(cli.parse_args().profile_only)
