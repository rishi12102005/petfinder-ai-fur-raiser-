"""Private development audit. Report only aggregate evidence, never infer identity."""
from collections import defaultdict
from itertools import combinations
import hashlib
import json
import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from verify_run import DATA, development_rows, sponsor_text_figures

ROOT = DATA/'review'


def pairs(groups):
    return {pair for entries in groups.values() for pair in combinations(sorted(entries),2)}


def main():
    rows = development_rows().reset_index(drop=True)
    y = (rows.AdoptionSpeed>=3).to_numpy(int)
    owners = rows.RescuerID.to_numpy()
    fold = np.full(len(y),-1)
    for i,(_,va) in enumerate(GroupKFold(5).split(rows,y,owners)):
        fold[va] = i
    assert (fold>=0).all()
    text,photos = defaultdict(set),defaultdict(set)
    folder = DATA/'petfinder-adoption-prediction/train_images'
    count = 0
    for i,r in enumerate(rows.itertuples()):
        s = ' '.join(str(r.Description).casefold().split())
        if len(s)>=40:
            text[s].add(i)
        for k in range(1,int(r.PhotoAmt)+1):
            digest = hashlib.sha256((folder/f'{r.PetID}-{k}.jpg').read_bytes()).digest()
            photos[digest].add(i)
            count += 1
    matches = dict(text=pairs(text),exact=pairs(photos))
    with np.load(ROOT/'ceiling/image_features_first.npz') as z:
        np.testing.assert_array_equal(z['pet'],rows.PetID.to_numpy(str))
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        torch.set_num_threads(3)
        vectors = [torch.nn.functional.normalize(torch.tensor(z[k],device=device,dtype=torch.float32))
                   for k in ['dino','siglip']]
    similar = set()
    for start in range(0,len(y),256):
        a,b = vectors
        keep = (a[start:start+256] @ a.T >= .985) & (b[start:start+256] @ b.T >= .985)
        similar.update((start+i,j) for i,j in keep.nonzero().tolist() if start+i<j)
    matches['similar_first'] = similar
    matches['same_text_photo'] = matches['text'] & matches['exact']
    report = {'photos':count,'matching':{}}
    for key,links in matches.items():
        report['matching'][key] = dict(pairs=len(links),rows=len({i for pair in links for i in pair}),
            different_outcomes=sum(int(y[i]!=y[j]) for i,j in links),
            cross_fold=sum(int(fold[i]!=fold[j]) for i,j in links))
    flagged = {i for links in matches.values() for pair in links if fold[pair[0]]!=fold[pair[1]] for i in pair}
    clean = ~np.isin(np.arange(len(y)),list(flagged))
    report['cross_fold_rows'] = len(flagged)
    with np.load(ROOT/'kernel_screen/oof.npz') as old, np.load(ROOT/'v3_time_text/oof.npz') as new:
        for archive in (old,new):
            np.testing.assert_array_equal(archive['pet'],rows.PetID.to_numpy(str))
        scores = dict(profile=old['profile'],guarded=old['guarded'],combined=new['combined'],timing=new['timing'])
    for key,p in scores.items():
        correct = (p>=.5)==y
        result = dict(full=float(correct.mean()),unflagged=float(correct[clean].mean()),
            dynamic=sponsor_text_figures(rows,y,p),
            fixed=sponsor_text_figures(rows,y,p,goal_scores=scores['profile']))
        if key=='profile':
            assert result['fixed']==result['dynamic']
        for t in [.35,.30,.25,.20,.15]:
            mask = (p<t)|(p>=1-t)
            result[str(t)] = dict(n=int(mask.sum()),coverage=float(mask.mean()),
                                  accuracy=float(correct[mask].mean()) if mask.any() else None)
        report[key] = result
    (ROOT/'v3_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['matching'],report['cross_fold_rows'])
    for key in scores:
        r=report[key]
        print(key,r['unflagged'],r['dynamic']['balanced'],r['fixed']['balanced'],r['0.25'])


if __name__=='__main__':
    main()
