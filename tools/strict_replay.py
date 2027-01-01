from tools.strict_real import dest,gate,v9,pd,np,joblib,json,Path,binary,digest,threadpool_limits
from sklearn.metrics import roc_auc_score


def run():
    z=np.load(dest/"oof.npz")
    ids,f=z["ids"],z["folds"]
    meta=pd.read_csv(gate/"adoption_targets.csv").set_index("PetID").loc[ids]
    rows=pd.read_csv(Path("data/processed/clean_v2/adoption_train.csv")).set_index("PetID").loc[ids].reset_index()
    y=(meta.AdoptionSpeed.to_numpy()>=3).astype(int)
    raw,cache=v9.data()
    idx=pd.Index(raw.PetID).get_indexer(ids)
    if (idx<0).any():
        raise ValueError("Unmatched ID")
    emb={k:a[idx] for k,a in cache.items()}
    rng=np.random.default_rng(33)
    missing=(rng.random(len(ids))<.25)&rows.PhotoAmt.gt(0).to_numpy()
    stress={k:a.copy() for k,a in emb.items()}
    for k in ("dino","siglip","dino_lead","siglip_lead"):
        stress[k][missing]=0
    changed=rows.copy()
    changed.loc[missing,"PhotoAmt"]=0
    scenarios=[(*v9.inputs(r,e),e) for r,e in [(rows,emb),(changed,stress)]]
    scores=np.zeros((2,len(ids)))
    for fold in np.unique(f):
        model=joblib.load(dest/f"gallery_{fold}.joblib")
        te=np.where(f==fold)[0]
        for i,inputs in enumerate(scenarios):
            scores[i,te]=v9.predict(model,*inputs,te)[0]
    np.testing.assert_allclose(scores[0],z["p"],atol=1e-7)
    prior=np.load(dest.parent/"matched_gallery/oof.npz")
    old=pd.Series(prior["p"],index=prior["ids"]).loc[ids].to_numpy()
    g=pd.factorize(meta.component)[0]
    n=g.max()+1
    delta=[]
    for _ in range(1000):
        w=np.bincount(rng.integers(n,size=n),minlength=n)[g]
        delta.append(roc_auc_score(y,scores[0],sample_weight=w)-roc_auc_score(y,old,sample_weight=w))
    report=dict(masked=int(missing.sum()),synthetic_photo_loss=binary(y,scores[1]),auc_delta95=np.quantile(delta,[.025,.975]).tolist())
    (dest/"stress.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    (dest/"manifest.json").write_text(json.dumps({p.name:digest(p) for p in dest.iterdir() if p.name!="manifest.json"},indent=2))
    print(report)


if __name__=="__main__":
    with threadpool_limits(3):
        run()
