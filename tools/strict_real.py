from pathlib import Path
from tools import v9
from tools.v6_train import binary,locked,base,d,out
import json,hashlib,joblib,numpy as np,pandas as pd
from threadpoolctl import threadpool_limits

dest=out.parent/"strict_real"
gate=out.parent/"real_audit_dec30"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run():
    for file,sha in json.loads((gate/"audit.json").read_text())["sha256"].items():
        if digest(gate/file)!=sha:
            raise ValueError(file)
    if digest(dest/"dogs.csv")!=json.loads((dest/"source.json").read_text())["source"]["sha256_hash"]:
        raise ValueError("Survey integrity")
    survey=pd.read_csv(dest/"dogs.csv")
    if survey.Token.isna().any() or not survey.Token.is_unique:
        raise ValueError("Ambiguous response")
    pref=survey.iloc[:,4].str.strip().replace({"Compatability with other pets in the home":"Compatibility with other pets in the home"})
    pref.value_counts().to_csv(dest/"preference_counts.csv")
    targets=pd.read_csv(gate/"adoption_targets.csv",dtype={"PetID":str})
    ids=targets.PetID.to_numpy(str)
    f=targets.fold.to_numpy()
    raw,emb=v9.data()
    idx=pd.Index(raw.PetID).get_indexer(ids)
    if (idx<0).any() or not targets.PetID.is_unique:
        raise ValueError("Unmatched ID")
    prior=np.load(out.parent/"matched_gallery/oof.npz")
    old=pd.Index(prior["ids"]).get_indexer(ids)
    if (old<0).any():
        raise ValueError("Missing reference")
    np.testing.assert_array_equal(f,prior["folds"][old])
    rows=pd.read_csv(Path("data/processed/clean_v2/adoption_train.csv")).set_index("PetID").loc[ids].reset_index()
    np.testing.assert_array_equal(raw.AdoptionSpeed.to_numpy()[idx],targets.AdoptionSpeed)
    np.testing.assert_array_equal(rows.AdoptionSpeed,targets.AdoptionSpeed)
    groups=targets.component.to_numpy()
    locked(groups,f)
    locked(rows.RescuerID.to_numpy(),f)
    emb={k:a[idx] for k,a in emb.items()}
    inputs=(*v9.inputs(rows,emb),emb)
    speed=targets.AdoptionSpeed.to_numpy(int)
    y=(speed>=3).astype(int)
    p=np.full(len(ids),np.nan)
    for fold in np.unique(f):
        tr,te=np.where(f!=fold)[0],np.where(f==fold)[0]
        model=v9.fit(*inputs,speed,groups,tr)
        p[te]=v9.predict(model,*inputs,te)[0]
        joblib.dump(model,dest/f"gallery_{fold}.joblib",compress=1)
        print("completed",fold,flush=True)
    np.savez(dest/"oof.npz",ids=ids,folds=f,p=p)
    result={"prior_same_rows":binary(y,prior["p"][old]),"clean":binary(y,p)}
    mask=np.isin(speed,[2,3])
    result["boundary"]=binary(y[mask],p[mask])
    (dest/"metrics.json").write_text(json.dumps(result,allow_nan=False,indent=2))
    print(result)


if __name__=="__main__":
    with threadpool_limits(3):
        run()
