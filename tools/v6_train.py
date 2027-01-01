"""Fold-safe, offline state context ablation. No competition-test labels."""
import json
import hashlib
import numpy as np
import pandas as pd
from tools.v6_sources import out
from tools.v6_integrity import base
from tools.v4_repairs import d, locked
from tools.v5_challengers import binary
from tools.all123_features import build_rich_tabular


def source(name):
    raw = (out/(name+".csv")).read_bytes()
    meta = json.loads((out/(name+".source.json")).read_text())
    if hashlib.sha256(raw).hexdigest()!=meta["sha256"]:
        raise ValueError("DOSM source changed")
    return pd.read_csv(out/(name+".csv"))


def context():
    pop = source("population")
    pop = pop[(pop.sex=="both")&(pop.age=="overall")&(pop.ethnicity=="overall")]
    pop = pop[pop.date.isin(["2000-01-01","2005-01-01"])].pivot(index="state",columns="date",values="population")
    income = source("historical")
    income = income[income.date=="2004-01-01"].set_index("state")
    state = pd.read_csv(base/"tables/state_labels.csv").set_index("StateID")
    state["state"] = state.StateName.replace({"Kuala Lumpur":"W.P. Kuala Lumpur","Labuan":"W.P. Labuan"})
    frame = state.join(pop,on="state",validate="one_to_one").join(income,on="state",validate="one_to_one")
    if frame["2005-01-01"].isna().any() or frame.loc[frame.StateName!="Labuan","income_median"].isna().any():
        raise ValueError("Incomplete state mapping")
    data = pd.DataFrame(index=frame.index)
    data["log_population"] = np.log(frame["2005-01-01"])
    data["growth"] = frame["2005-01-01"]/frame["2000-01-01"]-1
    data["median_rm"] = frame.income_median
    data["income_unknown"] = frame.income_median.isna().astype(int)
    return data


def quarantine(images, ids, folds, dataset="adoption"):
    fold = pd.Series(folds,index=ids)
    if not fold.index.is_unique:
        raise ValueError("duplicate IDs")
    # Only rows in the selected pool may share hashes within their own fold.
    own = (images.dataset==dataset)&(images.split=="train")&images.record_id.isin(ids)
    partition = images.record_id.map(fold).where(own,-1)
    mixed = partition.groupby(images.sha256).transform("nunique")>1
    return set(images.loc[own&mixed,"record_id"])


def prepare():
    integrity=json.loads((out/"integrity.json").read_text())
    if integrity["failed_images"] or integrity["failed_tables"]:
        raise ValueError("Failed integrity check")
    z=np.load(d/"adoption_v6_private_oof.npz")
    use=z["fold_cc"]!=0
    ids,folds,y=[z[k][use] for k in ("pet","fold_cc","y")]
    locked(z["cc"],z["fold_cc"])
    images=pd.read_csv(base/"image_manifest.csv",dtype={"record_id":str})
    df=pd.read_csv(base/"tables/adoption_train.csv",dtype={"PetID":str}).set_index("PetID")
    if not df.index.is_unique:
        raise ValueError("Duplicate listing")
    df=df.loc[ids]
    np.testing.assert_array_equal(df.AdoptionSpeed>=3,y)
    if not df.AdoptionSpeed.isin(range(5)).all() or df.RescuerID.isna().any():
        raise ValueError("invalid labels or groups")
    locked(df.RescuerID.to_numpy(),folds)
    actual=images[(images.dataset=="adoption")&(images.split=="train")].groupby("record_id").size()
    mismatch=df.PhotoAmt.ne(actual.reindex(ids,fill_value=0))
    unsafe=quarantine(images,ids,folds)
    keep=~(df.index.isin(unsafe)|mismatch.to_numpy())
    audit=dict(initial=len(ids),cross_partition_photo_ids=len(unsafe),photo_count_mismatch=int(mismatch.sum()),
               missing_name=int(df.Name.isna().sum()),missing_description=int(df.Description.isna().sum()),kept=int(keep.sum()))
    pd.DataFrame(dict(id=ids,fold=folds,kept=keep,hash_overlap=df.index.isin(unsafe),count_error=mismatch.to_numpy())).to_csv(out/"selection.csv",index=False)
    df=df.loc[keep].copy()
    for col in ["Name","Description"]:
        df[col]=df[col].fillna("").str.normalize("NFC").str.replace(r"\s+"," ",regex=True).str.strip()
    features=build_rich_tabular(df)
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Invalid base features")
    geo=context()
    geo.to_csv(out/"state_context.csv")
    full=features.join(geo,on="State",validate="many_to_one")
    if full.log_population.isna().any():
        raise ValueError("Unmatched state")
    full["fee_income"]=full.Fee/full.median_rm
    full.to_csv(out/"numeric_features.csv")
    return features,full,y[keep],folds[keep],keep,audit


def run():
    from catboost import CatBoostClassifier
    x,full,y,folds,keep,audit=prepare()
    print(audit,flush=True)
    result=dict(audit=audit)
    for name,features in [("control",x),("context",full)]:
        p=np.full(len(y),np.nan)
        for fold in np.unique(folds):
            test=folds==fold
            clf=CatBoostClassifier(iterations=320,depth=6,learning_rate=.055,l2_leaf_reg=6,random_seed=42,
                                   allow_writing_files=False,verbose=False,thread_count=4)
            clf.fit(features[~test],y[~test])
            p[test]=clf.predict_proba(features[test])[:,1]
            clf.save_model(str(out/f"{name}_{fold}.cbm"))
        result[name]=binary(y,p)
        np.savez(out/(name+".npz"),p=p,fold=folds,ids=features.index.to_numpy(str))
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)


if __name__=="__main__":
    run()
