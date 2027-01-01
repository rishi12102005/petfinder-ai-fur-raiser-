"""Full development refit and retrospective evaluation on separate rescuers."""
from tools.day30_routes import inputs,score,train,out,gate,dest,v9,binary,np,pd,Path,json,joblib,threadpool_limits
from tools.v6_train import d,base
import hashlib


def run():
    target=pd.read_csv(gate/"adoption_targets.csv").set_index("PetID")
    z=np.load(d/"adoption_v6_private_oof.npz")
    raw,cache=v9.data()
    np.testing.assert_array_equal(raw.PetID,z["pet"])
    clean=pd.read_csv(Path("data/processed/clean_v2/adoption_train.csv")).set_index("PetID").loc[z["pet"]]
    train_mask=clean.index.isin(target.index)
    held=z["fold_cc"]==0
    imgs=pd.read_csv(base/"image_manifest.csv",dtype={"record_id":str})
    own=imgs.dataset.eq("adoption")&imgs.split.eq("train")&imgs.record_id.isin(clean.index[held])
    other=imgs.loc[~own,"sha256"]
    shared=imgs.loc[own&imgs.sha256.isin(other),"record_id"]
    texts=clean.Description.fillna("").str.casefold().str.strip()
    clash=texts.str.len().ge(40)&texts.isin(texts[train_mask])
    eligible=held&~clean.component.isin(clean.component[train_mask]).to_numpy()&~clean.index.isin(shared)&~clash.to_numpy()
    eligible &= ~(clean.breed_unknown|clean.breed_species_mismatch).to_numpy()
    tr,te=np.where(train_mask)[0],np.where(eligible)[0]
    if len(tr)!=10014 or not len(te) or set(clean.RescuerID.iloc[tr])&set(clean.RescuerID.iloc[te]) or clean.locked_holdout.any():
        raise ValueError("Cohort mismatch")
    rows=clean.reset_index()
    s=rows.AdoptionSpeed.to_numpy(int)
    has=rows.PhotoAmt.to_numpy()[te]>0
    y=(s[te]>=3).astype(int)
    folder=out/"refit"
    folder.mkdir(exist_ok=True)
    report=dict(train=len(tr),eligible=len(te),excluded=int(held.sum()-len(te)),rescuer_count=rows.RescuerID.iloc[te].nunique(),with_photos=int(has.sum()))
    predictions={}
    for profile in [True,False]:
        name="profile" if profile else "gallery"
        data=inputs(rows,cache,profile)
        model=train(data,s,rows.component.to_numpy(),tr)
        path=folder/(name+".joblib")
        joblib.dump(model,path,compress=1)
        fresh=score(joblib.load(path),data,te)
        np.testing.assert_allclose(fresh,score(model,data,te),atol=1e-7)
        predictions[name]=fresh[0]
        report[name]=binary(y,fresh[0])
        report[name+"_hazard"]=binary(y,fresh[1])
        print(name,report[name],flush=True)
    # All images withheld from the image-bearing subset. Real labels are unchanged.
    blank={k:(v if k=='text' else np.zeros_like(v)) for k,v in cache.items()}
    prior=score(model,inputs(rows.assign(PhotoAmt=0),blank,False),te)[0]
    report["zeroed_gallery"]=binary(y[has],prior[has])
    report["fallback"]=binary(y[has],predictions["profile"][has])
    report["natural_no_photo"]=binary(y[~has],predictions["gallery"][~has])
    np.savez(folder/"scores.npz",ids=z["pet"][te],zeroed=prior,**predictions)
    report["digests"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob("*.joblib")}
    (folder/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report["eligible"],report["zeroed_gallery"],report["fallback"])


if __name__=="__main__":
    with threadpool_limits(3):
        run()
