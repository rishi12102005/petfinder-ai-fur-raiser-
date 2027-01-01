"""Fixed cutoffs, clustered uncertainty and equal-budget litter protection replay."""
import json
import numpy as np
from verify_run import development_rows, DATA, sponsor_text_figures


def main():
    rows=development_rows()
    y=(rows.AdoptionSpeed>=3).to_numpy(int)
    root=DATA/'review'
    models={}
    for path,key in [('kernel_screen','profile'),('v3_time_text','combined'),('v3_time_text','timing')]:
        with np.load(root/path/'oof.npz') as z:
            np.testing.assert_array_equal(z['pet'],rows.PetID.to_numpy(str))
            models[key]=z[key]
    report={}
    owners,index=np.unique(rows.RescuerID,return_inverse=True)
    for key,p in models.items():
        correct=((p>=.5)==y)
        policy=sponsor_text_figures(rows,y,p,goal_scores=models['profile'])
        result={'fixed':policy,'dynamic':sponsor_text_figures(rows,y,p)}
        for t in (.25,.27,.28):
            keep=(p<t)|(p>=1-t)
            counts=np.bincount(index,weights=keep)
            hits=np.bincount(index,weights=keep&correct)
            rng=np.random.default_rng(20261227)
            samples=[]
            for _ in range(1000):
                ix=rng.integers(len(owners),size=len(owners))
                samples.append(hits[ix].sum()/counts[ix].sum())
            result[str(t)]=dict(n=int(keep.sum()),accuracy=correct[keep].mean(),coverage=keep.mean(),
                interval95=np.quantile(samples,[.025,.975]).tolist(),remaining=correct[~keep].mean())
        print(key,policy['protected'],result['dynamic']['protected'])
        print([(t,round(r['accuracy'],4),round(r['coverage'],4),round(r['interval95'][0],4)) for t,r in result.items() if 'accuracy' in r])
        report[key]=result
    (root/'protected_replay.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
