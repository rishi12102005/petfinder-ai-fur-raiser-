"""Package reproducibility evidence without including any raw records in reports."""
from tools.v6_sources import out,Path,hashlib,json,pd
from tools.v6_train import np,d,base
from tools.v5_challengers import binary
from catboost import CatBoostClassifier


def verify():
    z=np.load(d/"adoption_v6_private_oof.npz")
    keep=z["fold_cc"]!=0
    selection=pd.read_csv(out/"selection.csv",dtype={"id":str})
    np.testing.assert_array_equal(selection.id,z["pet"][keep])
    m=selection.kept.to_numpy()
    ids=selection.id.to_numpy()[m]
    y=z["y"][keep][m]
    folds=z["fold_cc"][keep][m]
    raw=pd.read_csv(out/"numeric_features.csv",index_col=0,dtype={"PetID":str})
    np.testing.assert_array_equal(raw.index,ids)
    scores={}
    for name in ["control","context","nested_rank_fixed"]:
        obj=np.load(out/(name+".npz"))
        np.testing.assert_array_equal(obj["ids"],ids)
        np.testing.assert_array_equal(obj["fold" if name!="nested_rank_fixed" else "folds"],folds)
        scores[name]=binary(y,obj["p"])
        if name=="nested_rank_fixed":
            continue
        for f in np.unique(folds):
            model=CatBoostClassifier().load_model(str(out/f"{name}_{f}.cbm"))
            x=raw.loc[folds==f,model.feature_names_]
            np.testing.assert_allclose(model.predict_proba(x)[:,1],obj["p"][folds==f],atol=1e-6)
    old=np.load(d.parent/"v4_repairs/nested_rank_fixed.npz")
    np.testing.assert_array_equal(old["folds"],z["fold_cc"][keep])
    scores["prior_same_rows_unfiltered_training"]=binary(y,old["p"][m])
    paw=np.load(out/"paw_kernel.npz")
    if np.intersect1d(paw["train_ids"],paw["test_ids"]).size:
        raise ValueError("photo split overlap")
    y=pd.read_csv(base/"tables/pawpularity_train.csv").set_index("Id").loc[paw["test_ids"]].Pawpularity.to_numpy()
    err=(paw["pred"]-y)**2
    report=json.loads((out/"paw_metrics.json").read_text())
    np.testing.assert_allclose(np.sqrt(err[paw["strict"]].mean()),report["kernel"]["rmse"])
    np.testing.assert_allclose(np.sqrt(err.mean()),report["original_kernel"]["rmse"])
    (out/"verified.json").write_text(json.dumps(scores,indent=2,allow_nan=False))
    manifest={}
    for p in sorted(out.iterdir()):
        if p.is_file() and p.name!="digests.json":
            with p.open("rb") as f:
                manifest[p.name]=hashlib.file_digest(f,"sha256").hexdigest()
    (out/"digests.json").write_text(json.dumps(manifest,indent=2))
    print(len(manifest),scores["prior_same_rows_unfiltered_training"],scores["nested_rank_fixed"])


if __name__=="__main__":
    verify()
