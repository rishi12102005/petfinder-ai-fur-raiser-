"""Audit the saved refit on disjoint rescuers. Calibrate on development predictions only."""
import json
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from tools.v6_train import binary,np,pd,out
from tools.strict_real import dest,Path

folder=out.parent/"day30_routes/refit"


def features(df,p):
    risk=logit(np.clip(p,1e-6,1-1e-6))
    cat=(df.Type==2).to_numpy()
    young=(df.Age<=4).to_numpy()
    return np.column_stack([risk,cat,young,cat&young,df.Quantity>1,df.PhotoAmt==0,cat*risk,young*risk])


def summarize(df,p):
    y=(df.AdoptionSpeed>=3).to_numpy(int)
    return dict(n=len(y),rate=y.mean(),bias=p.mean()-y.mean(),**binary(y,p))


def run():
    rows=pd.read_csv(Path("data/processed/clean_v2/adoption_train.csv")).set_index("PetID")
    dev=np.load(dest/"oof.npz")
    test=np.load(folder/"scores.npz")
    a,b=[rows.loc[z["ids"]] for z in (dev,test)]
    for key in ("RescuerID","component"):
        if set(a[key])&set(b[key]):
            raise ValueError("Overlapping "+key)
    report={}
    for name,df,p in [("dev",a,dev["p"]),("refit",b,test["gallery"])]:
        big=df.RescuerID.isin(df.RescuerID.value_counts().index[:3])
        boundary=df.AdoptionSpeed.isin([2,3])
        report[name]={}
        for k,m in dict(all=df.Type>0,top3=big,others=~big,boundary=boundary,outside=~boundary,
                        cats=df.Type==2,dogs=df.Type==1,large=df.RescuerID.map(df.RescuerID.value_counts())>=100).items():
            if df[m].AdoptionSpeed.ge(3).nunique()<2:
                continue
            r=summarize(df[m],p[m])
            report[name][k]=r
            print(name,k,r["n"],*[round(r[t],4) for t in ("auc","bias","ece","recall")])
    for name,n in [("platt",1),("subgroups",8)]:
        model=LogisticRegression(C=.1,max_iter=500).fit(features(a,dev["p"])[:,:n],a.AdoptionSpeed>=3)
        q=model.predict_proba(features(b,test["gallery"])[:,:n])[:,1]
        report[name]=dict(weights=model.coef_[0].tolist(),intercept=model.intercept_[0],metrics=summarize(b,q))
        print(name,report[name]["metrics"])
    (folder/"drift.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    run()
