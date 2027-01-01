"""Isolated schema correction experiment on the V6 population."""
from tools.v6_train import base,out,np,pd,json,binary,locked
from tools.all123_features import build_rich_tabular,corrected_listing_features
from catboost import CatBoostClassifier


def run():
    z=np.load(out/"nested_rank_fixed.npz")
    ids,folds=z["ids"],z["folds"]
    rows=pd.read_csv(base/"tables/adoption_train.csv").set_index("PetID").loc[ids]
    locked(rows.RescuerID.to_numpy(),folds)
    for col in ["Name","Description"]:
        rows[col]=rows[col].fillna("").str.normalize("NFC").str.replace(r"\s+"," ",regex=True).str.strip()
    y=(rows.AdoptionSpeed>=3).astype(int).to_numpy()
    before=build_rich_tabular(rows)
    after=corrected_listing_features(rows)
    report={"changed":{c:int((before[c]!=after[c]).sum()) for c in ("is_mixed_breed","has_contact","has_medical")},
            "old_pedigree_proxy":int(((before.is_purebred==1)&(after.single_named_breed==0)).sum())}
    cache=np.load(out/"control.npz")
    np.testing.assert_array_equal(cache["ids"],ids)
    np.testing.assert_array_equal(cache["fold"],folds)
    report["control"]=binary(y,cache["p"])
    dest=out.parent/"v7"
    dest.mkdir(exist_ok=True)
    p=np.full(len(ids),np.nan)
    for fold in np.unique(folds):
        test=folds==fold
        clf=CatBoostClassifier(iterations=320,depth=6,learning_rate=.055,l2_leaf_reg=6,random_seed=42,
                               allow_writing_files=False,verbose=False,thread_count=4)
        clf.fit(after[~test],y[~test])
        p[test]=clf.predict_proba(after[test])[:,1]
        clf.save_model(str(dest/f"corrected_{fold}.cbm"))
    report["corrected"]=binary(y,p)
    np.savez(dest/"predictions.npz",ids=ids,folds=folds,p=p)
    (dest/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)


if __name__=="__main__":
    run()
