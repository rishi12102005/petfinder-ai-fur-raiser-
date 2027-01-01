"""Development-only V3 screen. Install dependencies from tools/v3-requirements.txt."""
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from kernel_screen import ROOT, metrics, development_rows
from evaluate_risk_ensemble import build_base_features, common_breeds, add_interaction_features

sys.path.insert(0, str(ROOT / 'v3_deps'))
import torch
from tabm import TabM
from catboost import CatBoostClassifier

CATS = ['Breed1','Breed2','State','Color1','Color2','Color3','Gender','Type']


def features(rows, tr):
    train = rows.iloc[tr]
    x = add_interaction_features(build_base_features(rows, common_breeds(train)), rows)
    fees = train.groupby(['State','Type']).Fee.median()
    x['relative_fee'] = np.log1p(rows.Fee) - np.log1p(
        rows.set_index(['State','Type']).index.map(fees).fillna(train.Fee.median()).to_numpy())
    x['age_size'] = x.age_log * x.MaturitySize
    x['care_age'] = x.age_log * x.care_done
    x['photos_per_month'] = x.PhotoAmt / (1+x.Age)
    for name,pattern in {'urgent':r'urgent|segera|emergency|急',
                         'medical':r'injur|surgery|treatment|ubat|rawatan|受伤',
                         'contact':r'whatsapp|call|contact|hubungi|联系'}.items():
        x[name] = rows.Description.fillna('').str.contains(pattern,case=False).astype(float)
    assert not set(x) & {'AdoptionSpeed','RescuerID','PetID'}
    x[CATS] = x[CATS].astype(int)
    return x


def neural(x, speed, tr, va, seed):
    torch.manual_seed(seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    a = x.drop(columns=CATS)
    num = StandardScaler().fit(a.iloc[tr]).transform(a).clip(-4,4)
    cat = OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(x.iloc[tr][CATS])
    z = torch.tensor(np.column_stack([num,cat.transform(x[CATS])]),dtype=torch.float32,device=dev)
    target = torch.tensor(speed,dtype=torch.long,device=dev)
    model = TabM.make(n_num_features=z.size(1),d_out=5,k=8,n_blocks=2,
                      d_block=128,dropout=.2).to(dev)
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    idx = torch.tensor(tr,device=dev)
    for _ in range(16):
        for batch in idx[torch.randperm(len(tr),device=dev)].split(256):
            logits = model(z[batch])
            truth = target[batch,None].expand(-1,logits.size(1))
            loss = torch.nn.functional.cross_entropy(logits.transpose(1,2),truth)
            binary = logits[:,:,3:].logsumexp(-1)-logits[:,:,:3].logsumexp(-1)
            loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(binary,(truth>=3).float())
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return model(z[va]).softmax(-1).mean(1)[:,3:].sum(1).cpu().numpy()


def main():
    torch.set_num_threads(3)
    rows = development_rows()
    speed = rows.AdoptionSpeed.to_numpy(int)
    y = (speed>=3).astype(int)
    assert rows.PetID.is_unique and rows.RescuerID.notna().all()
    assert set(speed)==set(range(5))
    desc = rows.Description.fillna('').str.lower().str.replace(r'\s+',' ',regex=True).str.strip()
    repeated = (desc.str.len()>=40) & (rows.RescuerID.groupby(desc).transform('nunique')>1)
    audit = dict(rows=len(y), rescuers=rows.RescuerID.nunique(), cross_rescuer_text_rows=int(repeated.sum()),
                 empty_text=int(desc.eq('').sum()), missing_photo=int(rows.PhotoAmt.eq(0).sum()))
    with np.load(ROOT/'kernel_screen/oof.npz') as old:
        np.testing.assert_array_equal(old['pet'], rows.PetID.to_numpy(str))
        scores = {k:old[k] for k in ['profile','guarded']}
    for k in ['catboost','tabm']:
        scores[k] = np.full(len(y),np.nan)
    for i,(tr,va) in enumerate(GroupKFold(5).split(rows,y,rows.RescuerID)):
        assert set(rows.RescuerID.iloc[tr]).isdisjoint(rows.RescuerID.iloc[va])
        x = features(rows,tr)
        scores['tabm'][va] = neural(x,speed,tr,va,42+i)
        model = CatBoostClassifier(iterations=350,learning_rate=.055,depth=6,l2_leaf_reg=5,
            thread_count=3,random_seed=42+i,verbose=False,allow_writing_files=False)
        model.fit(x.iloc[tr],y[tr],cat_features=CATS)
        scores['catboost'][va] = model.predict_proba(x.iloc[va])[:,1]
    scores['pair'] = (scores['catboost']+scores['tabm'])/2
    scores['v3'] = .75*scores['guarded']+.25*scores['pair']
    young = (rows.Quantity==1)&(rows.Age<4)
    masks = dict(all=np.ones(len(y),bool),boundary=np.isin(speed,[2,3]),
                 kittens=young&(rows.Type==2),puppies=young&(rows.Type==1),unique_text=~repeated)
    report = {'audit':audit}
    for name,p in scores.items():
        assert np.all((p>=0)&(p<=1))
        report[name] = {g:metrics(y[m],p[m]) for g,m in masks.items()}
        print(name,report[name]['all'])
    dest = ROOT/'v3_screen'
    dest.mkdir(exist_ok=True)
    (dest/'metrics.json').write_text(json.dumps(report,allow_nan=False,indent=2))
    np.savez_compressed(dest/'oof.npz',pet=rows.PetID.to_numpy(str),**scores)


if __name__ == '__main__':
    main()
