"""Refit gallery scoring on the exact cleaned V6/V7 outer folds."""
import json
import joblib
import numpy as np
from tools import v9
from tools.v6_train import out,d,locked,binary
from threadpoolctl import threadpool_limits


def run():
    dest=out.parent/"matched_gallery"
    dest.mkdir(exist_ok=True)
    ref=np.load(out.parent/"v7/nested_rank_fixed.npz")
    ids,f=ref["ids"],ref["folds"]
    raw=np.load(d/"adoption_v6_private_oof.npz")
    rows,emb=v9.data()
    idx=rows.set_index("PetID").index.get_indexer(ids)
    if (idx<0).any() or set(f)!={1,2,3,4} or len(set(ids))!=len(ids):
        raise ValueError("Invalid matched cohort")
    np.testing.assert_array_equal(raw["pet"],rows.PetID)
    np.testing.assert_array_equal(raw["fold_cc"][idx],f)
    groups=raw["cc"][idx]
    locked(groups,f)
    rows=rows.iloc[idx].reset_index(drop=True)
    locked(rows.RescuerID.to_numpy(),f)
    emb={k:a[idx] for k,a in emb.items()}
    inputs=(*v9.inputs(rows,emb),emb)
    speed=rows.AdoptionSpeed.to_numpy(int)
    p=np.full(len(f),np.nan)
    for fold in np.unique(f):
        tr,te=np.where(f!=fold)[0],np.where(f==fold)[0]
        model=v9.fit(*inputs,speed,groups,tr)
        p[te]=v9.predict(model,*inputs,te)[0]
        joblib.dump(model,dest/f"gallery_{fold}.joblib",compress=1)
        print("completed",fold,flush=True)
    np.savez(dest/"oof.npz",ids=ids,folds=f,p=p)
    report={}
    for name,file in [("V6",out/"nested_rank_fixed.npz"),("V7",out.parent/"v7/nested_rank_fixed.npz"),("V9",dest/"oof.npz")]:
        z=np.load(file)
        np.testing.assert_array_equal(ids,z["ids"])
        np.testing.assert_array_equal(f,z["folds"])
        report[name]=binary((speed>=3).astype(int),z["p"])
    (dest/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report["V9"])


if __name__=="__main__":
    with threadpool_limits(3):
        run()
