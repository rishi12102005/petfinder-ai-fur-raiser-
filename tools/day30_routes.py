"""Strict fold comparison of image-independent fallback and discrete adoption hazards."""
import joblib
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tools.strict_real import v9,gate,dest,Path,pd,np,json,binary,locked,threadpool_limits

out=dest.parent/"day30_routes"


def inputs(rows,emb,profile):
    if not profile:
        return (*v9.inputs(rows,emb),emb)
    blank=np.zeros((len(rows),1))
    x,text=v9.inputs(rows.assign(PhotoAmt=0),dict.fromkeys(("siglip","dino","siglip_lead","dino_lead"),blank))
    return x.drop(columns=["photos","siglip_similarity","dino_similarity"]),text,{"text":emb["text"]}


def train(data,s,g,tr):
    for a,b in GroupKFold(3).split(tr,groups=g[tr]):
        base=v9.train_base(*data,s,tr[a])
        val=v9.transform(base,*data,tr[b])
        if 'z' not in locals():
            z=np.full((len(tr),val.shape[1]),np.nan)
        z[b]=val
    scale=StandardScaler().fit(z)
    x=scale.transform(z)
    y=s[tr]
    heads=[]
    for k in range(3):
        risk=y>=k
        heads.append(LogisticRegression(C=.025,max_iter=600).fit(x[risk],y[risk]==k))
    direct=LogisticRegression(C=.025,max_iter=600).fit(x,y>=3)
    return v9.train_base(*data,s,tr),scale,heads,direct


def score(model,data,idx):
    base,scale,heads,direct=model
    x=scale.transform(v9.transform(base,*data,idx))
    hazard=np.prod([head.predict_proba(x)[:,0] for head in heads],axis=0)
    return direct.predict_proba(x)[:,1],hazard


def route(pixels_available,gallery,profile):
    return np.where(pixels_available,gallery,profile)


def run():
    out.mkdir(exist_ok=True)
    ref=np.load(dest/"oof.npz")
    ids,f=ref["ids"],ref["folds"]
    t=pd.read_csv(gate/"adoption_targets.csv").set_index("PetID").loc[ids]
    np.testing.assert_array_equal(t.fold,f)
    g=t.component.to_numpy()
    locked(g,f)
    locked(t.RescuerID.to_numpy(),f)
    rows=pd.read_csv(Path("data/processed/clean_v2/adoption_train.csv")).set_index("PetID").loc[ids].reset_index()
    raw,cache=v9.data()
    ix=pd.Index(raw.PetID).get_indexer(ids)
    if (ix<0).any() or rows.locked_holdout.any():
        raise ValueError("Invalid cohort")
    emb={k:v[ix] for k,v in cache.items()}
    s=t.AdoptionSpeed.to_numpy(int)
    np.testing.assert_array_equal(s,rows.AdoptionSpeed)
    y=(s>=3).astype(int)
    has=rows.PhotoAmt.to_numpy()>0
    lost=(np.random.default_rng(33).random(len(s))<.25)&has
    predictions={}
    for profile in [True,False]:
        data=inputs(rows,emb,profile)
        name="profile" if profile else "gallery"
        p=np.full((2,len(f)),np.nan)
        for fold in np.unique(f):
            tr,te=np.where(f!=fold)[0],np.where(f==fold)[0]
            model=train(data,s,g,tr)
            path=out/f"{name}_{fold}.joblib"
            joblib.dump(model,path,compress=1)
            p[:,te]=score(joblib.load(path),data,te)
            print(name,fold,flush=True)
        predictions[name],predictions[name+"_hazard"]=p
        np.savez(out/"scores.npz",ids=ids,folds=f,**predictions)
    np.testing.assert_allclose(predictions["gallery"],ref["p"],atol=1e-6)
    report={}
    for suffix in ["","_hazard"]:
        gal,pro=predictions["gallery"+suffix],predictions["profile"+suffix]
        normal=gal
        degraded=route(~lost,gal,pro)
        boundary=np.isin(s,[2,3])
        report["direct" if not suffix else "hazard"]=dict(
            gallery_all=binary(y,normal),masked=binary(y,degraded),profile=binary(y,pro),
            natural_missing=binary(y[~has],pro[~has]),boundary=binary(y[boundary],normal[boundary]))
    report["legacy_missing"]=binary(y[~has],ref["p"][~has])
    report["missing_count"]=int((~has).sum())
    report["masked_count"]=int(lost.sum())
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report["direct"]["masked"],report["hazard"]["gallery_all"])


if __name__=="__main__":
    with threadpool_limits(3):
        run()
