"""Diagnostic only. Do not fit model or thresholds on the confirmation rows."""
from tools.recheck_all123_v3 import d,b,root,read
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score


def adoption():
    z=np.load(d/"adoption_v6_private_oof.npz")
    df=pd.read_csv(root.parent/"petfinder-adoption-prediction/train/train.csv").set_index("PetID").loc[z["pet"]]
    conf=z["fold_cc"]==0
    p=z["oof_pl_dev"].copy()
    p[conf]=z["p_pl_conf"]
    df["score"]=p
    df["truth"]=z["y"]
    df["error"]=(p>=.5)!=df.truth
    df["squared"]=(p-df.truth)**2
    for title,part in [("development",df[~conf]),("confirmation",df[conf])]:
        print(title,"n errors actual predicted AUC Brier")
        owners=part.RescuerID.value_counts()
        for key,g in [("all",part),("largest",part[part.RescuerID==owners.index[0]]),
                      ("top3",part[part.RescuerID.isin(owners.index[:3])]),
                      ("rest",part[~part.RescuerID.isin(owners.index[:3])]),
                      ("cats",part[part.Type==2]),("dogs",part[part.Type==1]),
                      ("middle",part[part.AdoptionSpeed.isin([2,3])]),
                      ("multi",part[part.Quantity>1]),("single",part[part.Quantity==1]),
                      ("no photos",part[part.PhotoAmt==0])]:
            print(key,len(g),int(g.error.sum()),*[round(v,4) for v in
                  (g.truth.mean(),g.score.mean(),roc_auc_score(g.truth,g.score),g.squared.mean())])
        print("errors by speed",part.groupby("AdoptionSpeed").error.sum().tolist())
        by=part.groupby("RescuerID")
        pairs=by.truth.sum()*(by.size()-by.truth.sum())
        within=(by.score.rank()*part.truth).sum()-(by.truth.sum()*(by.truth.sum()+1)/2).sum()
        print("within rescuer AUC",within/pairs.sum(),"owners",len(owners))


def photos():
    s=np.load(d/"v3_splits.npz")
    df=pd.read_csv(root.parent/"petfinder-pawpularity-score/train.csv").set_index("Id").loc[s["all_ids"]]
    df["group"]=s["groups"]
    for key in ["tr_mask","va_mask","te_mask"]:
        g=df[s[key]]
        n=g.group.value_counts()
        print(key,"groups",len(n),"largest",n.head(4).tolist(),"effective groups",(n.sum()**2)/(n**2).sum(),
              "mean sd >=70",g.Pawpularity.mean(),g.Pawpularity.std(),(g.Pawpularity>=70).mean())
    t=df[s["te_mask"]].copy()
    h=read(b/"paw_ordinal_hurdle_v3.json")["linear_1view"]
    x=np.load(d/"paw_fresh_test_int8_embeddings.npz")["U_int8_1s"].astype(float)
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    t["pred"]=100*expit(x@h["w"]+h["b"])
    t["err"]=t.pred-t.Pawpularity
    t["sq"]=t.err**2
    big=t.group.value_counts().index[0]
    for key,g in [("all",t),("largest",t[t.group==big]),("remaining",t[t.group!=big]),
                  ("high",t[t.Pawpularity>=70]),("low",t[t.Pawpularity<30]),
                  ("blur",t[t.Blur==1]),("no face",t[t.Face==0])]:
        print(key,len(g),"rmse bias error share",*[round(v,4) for v in
              (np.sqrt(g.sq.mean()),g.err.mean(),g.sq.sum()/t.sq.sum())])
    print("equal group RMSE",np.sqrt(t.groupby("group").sq.mean().mean()))
    giants=t.group.value_counts().index[:2]
    for key,g in t.groupby(t.group.isin(giants)):
        print("in two largest",key,len(g),"RMSE",np.sqrt(g.sq.mean()),"high",sum(g.Pawpularity>=70))
    from scipy.sparse.csgraph import connected_components
    from threadpoolctl import threadpool_limits
    pixels=np.load(d/"paw_browser_area224_u8.npy",mmap_mode="r")
    thumb=pixels[:,::14,::14,:].mean(3).reshape(len(df),-1).astype("f")
    thumb-=thumb.mean(1,keepdims=True)
    with threadpool_limits(limits=2):
        for group in giants:
            ids=np.flatnonzero(s["groups"]==group)
            links=np.zeros((len(ids),len(ids)),bool)
            for name in ["thumbnail","siglip2_so400m_384_4tta","pecore_l14_336_4tta"]:
                x=thumb[ids] if name=="thumbnail" else np.load(root/"paw_gold_push"/(name+".npz"))["emb_4tta"][ids].astype("f")
                x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-6)
                sim=x@x.T
                edges=sim>.97 if name=="thumbnail" else sim>=.93
                links|=edges
                print(group,name,"direct links",int(np.triu(edges,1).sum()),"largest connected set",
                      np.bincount(connected_components(edges,directed=False)[1]).max())
            print("combined largest set",np.bincount(connected_components(links,directed=False)[1]).max(),
                  "direct pair fraction",np.triu(links,1).sum()*2/(len(ids)*(len(ids)-1)))


if __name__=="__main__":
    adoption()
    photos()
