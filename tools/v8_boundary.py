"""Private boundary specialist, validation-only calibration and isolated synthetic stress test."""
from datetime import datetime, timezone
from scipy.special import expit,logit
from sklearn.linear_model import LinearRegression,LogisticRegression
from sklearn.preprocessing import normalize,StandardScaler
from threadpoolctl import threadpool_limits
from tools.v6_train import base,d,out,np,pd,json,locked,binary
from tools.v7_photo import fit
from tools.v4_repairs import checked_photos
from tools.all123_features import corrected_listing_features
from tools.day7_engagement import evaluate

dest=out.parent/"v8_boundary"


def specialist(x,speed,folds):
    result=np.full(len(speed),np.nan)
    for f in np.unique(folds):
        test=folds==f
        train=(~test)&np.isin(speed,[2,3])
        model=LogisticRegression(C=.02,max_iter=500,class_weight="balanced")
        scaler=StandardScaler().fit(x[train])
        model.fit(scaler.transform(x[train]).clip(-5,5),speed[train]==3)
        result[test]=model.decision_function(scaler.transform(x[test]).clip(-5,5))
    return result


def adoption():
    z=np.load(out.parent/"v7/nested_rank_fixed.npz")
    ids,folds,p=z["ids"],z["folds"],z["p"]
    old=np.load(d/"adoption_v6_private_oof.npz")
    ix=pd.Index(old["pet"]).get_indexer(ids)
    if (ix<0).any() or (folds==0).any():
        raise ValueError("Unknown or excluded listing")
    np.testing.assert_array_equal(folds,old["fold_cc"][ix])
    locked(old["cc"][ix],folds)
    df=pd.read_csv(base/"tables/adoption_train.csv").set_index("PetID").loc[ids]
    locked(df.RescuerID.to_numpy(),folds)
    for col in ("Name","Description"):
        df[col]=df[col].fillna("").str.normalize("NFC").str.replace(r"\s+"," ",regex=True).str.strip()
    speed=df.AdoptionSpeed.to_numpy()
    y=(speed>=3).astype(int)
    np.testing.assert_array_equal(y,old["y"][ix])
    x=corrected_listing_features(df).to_numpy(float)
    cache=checked_photos(old["pet"])
    visual=normalize(sum(cache["U"+k][ix] for k in "123"))
    aux=specialist(np.column_stack([x,visual]),speed,folds)
    # At inference only the original probability determines the gate.
    gate=np.exp(-.5*((p-.5)/.12)**2)
    q=expit(logit(p)+.12*gate*np.clip(aux,-2,2))
    report={}
    boundary=np.isin(speed,[2,3])
    for name,s in [("previous",p),("specialist",q)]:
        selected=np.zeros(len(s),bool)
        for f in np.unique(folds):
            idx=np.where(folds==f)[0]
            selected[idx[np.argsort(-s[idx],kind="stable")[:round(.2*len(idx))]]]=True
        report[name]=dict(**binary(y,s),boundary_auc=binary(y[boundary],s[boundary])["auc"],
                          reviews=int(selected.sum()),hits=int(y[selected].sum()))
    np.savez(dest/"adoption.npz",ids=ids,p=q,folds=folds)
    return report


def shrink_only(pred, target, test):
    model=LinearRegression().fit(pred[:,None],target)
    slope=float(np.clip(model.coef_[0],0,1))
    return (target.mean()+slope*(test-pred.mean())).clip(1,100)


def photo():
    selection=pd.read_csv(out/"paw_selection.csv")
    ids=selection.id.to_numpy(str)
    s=np.load(d/"v3_splits.npz")
    np.testing.assert_array_equal(ids,s["all_ids"])
    locked(s["groups"],selection.split.to_numpy())
    a,v,t=[(selection.kept&(selection.split==k)).to_numpy() for k in range(3)]
    y=pd.read_csv(base/"tables/pawpularity_train.csv").set_index("Id").loc[ids].Pawpularity.to_numpy()
    sims=[]
    for name in ("siglip2_so400m_384","pecore_l14_336"):
        x=normalize(np.load(d.parent/"paw_gold_push"/(name+"_4tta.npz"))["emb_4tta"].astype("f"))
        sims.append(x@x.T)
    val=fit(*sims,y,a,v,.5,1.5)[0]
    lr=LinearRegression().fit(val[:,None],y[v])
    old=np.load(out.parent/"v7/paw.npz")
    np.testing.assert_array_equal(ids[t],old["test_ids"])
    np.testing.assert_array_equal(ids[a|v],old["train_ids"])
    pred=old["p"]
    adjusted=lr.predict(pred[:,None]).clip(1,100)
    def metrics(p):
        err=p-y[t]
        return dict(rmse=np.sqrt(np.mean(err**2)),mae=np.mean(abs(err)),bias=err.mean())
    return dict(slope=lr.coef_[0],intercept=lr.intercept_,original=metrics(pred),adjusted=metrics(adjusted),
                shrink_only=metrics(shrink_only(val,y[v],pred)))


def simulation():
    rng=np.random.default_rng(71)
    records=[]
    for i in range(2400):
        year=2023 if i<1600 else 2025
        score=rng.normal()
        interest=rng.normal()
        visits=int(rng.poisson(18))
        inquiries=int(rng.binomial(visits,expit(interest-2)))
        records.append(dict(PetID=f"sim{i}",RescuerID=f"sim{i//4}",model="synthetic-only",day7=True,
            published=f"{year}-01-01T00:00:00Z",observed=f"{year}-03-01T00:00:00Z",
            impression=100,visit=visits,unique_visitors=visits,inquiry=inquiries,reply=inquiries//2,
            score=float(expit(score)),y=int(rng.random()<expit(score-interest))))
    result=evaluate(records,datetime(2024,1,1,tzinfo=timezone.utc))
    return dict(synthetic_only=True,train=result["train"],test=result["test"],
                baseline=result["original"]["auc"],simulated=result["engagement"]["auc"])


if __name__=="__main__":
    dest.mkdir(exist_ok=True)
    with threadpool_limits(3):
        for task in (adoption,photo,simulation):
            report=json.dumps(task(),allow_nan=False,indent=2)
            (dest/(task.__name__+".json")).write_text(report)
            print(report,flush=True)
