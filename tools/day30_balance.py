"""Compare weighting at the gallery fusion layer on fixed, disjoint rescuers."""
from tools.day30_routes import *
from tools.day30_routes import out as routes
from sklearn.metrics import roc_auc_score


def run():
    directory=routes/"balanced"
    directory.mkdir(exist_ok=True)
    ref=np.load(routes/"refit/scores.npz")
    train_ids=pd.read_csv(gate/"adoption_targets.csv").PetID
    raw,cache=v9.data()
    rows=pd.read_csv(Path("data/processed/clean_v2/adoption_train.csv")).set_index("PetID").loc[raw.PetID].reset_index()
    tr=np.flatnonzero(rows.PetID.isin(train_ids))
    te=pd.Index(rows.PetID).get_indexer(ref["ids"])
    if len(tr)!=10014 or min(te)<0 or rows.locked_holdout.any():
        raise ValueError("Unexpected cohort")
    for key in ("component","RescuerID"):
        if set(rows[key][tr]) & set(rows[key][te]):
            raise ValueError(key)
    data=inputs(rows,cache,False)
    s=rows.AdoptionSpeed.to_numpy(int)
    g=rows.component.to_numpy()
    base,scale,_,direct=joblib.load(routes/"refit/gallery.joblib")
    test=scale.transform(v9.transform(base,*data,te))
    np.testing.assert_allclose(direct.predict_proba(test)[:,1],ref["gallery"],atol=1e-7)
    z=np.full((len(tr),test.shape[1]),np.nan)
    for a,b in GroupKFold(3).split(tr,groups=g[tr]):
        fitted=v9.train_base(*data,s,tr[a])
        z[b]=v9.transform(fitted,*data,tr[b])
    np.testing.assert_allclose(z.mean(0),scale.mean_,atol=1e-6)
    x=scale.transform(z)
    owner=rows.RescuerID.iloc[tr]
    size=owner.map(owner.value_counts()).to_numpy()
    balance=np.minimum(1,np.sqrt(25/size))
    focus=np.where(np.isin(s[tr],[2,3]),1.5,1.)
    actual=(s[te]>=3).astype(int)
    border=np.isin(s[te],[2,3])
    owners=rows.RescuerID.iloc[te]
    large=owners.isin(owners.value_counts().index[:3]).to_numpy()
    report={}
    results={}
    for name,w in dict(control=np.ones(len(tr)),balanced=balance,border=focus,both=balance*focus).items():
        model=LogisticRegression(C=.025,max_iter=600).fit(x,s[tr]>=3,sample_weight=w/w.mean())
        p=model.predict_proba(test)[:,1]
        if name=="control":
            np.testing.assert_allclose(p,ref["gallery"],atol=1e-6)
        results[name]=p
        report[name]=dict(**binary(actual,p),border_auc=roc_auc_score(actual[border],p[border]),
            top3_auc=roc_auc_score(actual[large],p[large]),other_auc=roc_auc_score(actual[~large],p[~large]),
            hits_at_477=int(actual[np.argsort(-p)[:477]].sum()))
        joblib.dump(model,directory/(name+".joblib"))
        print(name,report[name],flush=True)
    np.savez(directory/"scores.npz",ids=ref["ids"],**results)
    (directory/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    with threadpool_limits(3):
        run()
