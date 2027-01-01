"""Private ordinal and nonlinear challengers. No production exports."""
import json
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import expit, logit
from sklearn.preprocessing import normalize
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
from threadpoolctl import threadpool_limits
from tools.all123_features import build_rich_tabular
from tools.v4_repairs import root, d, out, locked


def ordinal(tab, speed, folds):
    from catboost import CatBoostClassifier
    scores = np.full((len(speed),3),np.nan)
    for f in np.unique(folds):
        held = folds == f
        for col,cut in enumerate([2,3,4]):
            model = CatBoostClassifier(iterations=320,depth=6,learning_rate=.055,
                l2_leaf_reg=6,random_seed=42,allow_writing_files=False,verbose=False,thread_count=4)
            model.fit(tab[~held],(speed[~held]>=cut).astype(int))
            scores[held,col] = model.predict(tab[held],prediction_type="RawFormulaVal")
    return scores


def binary(y,p):
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("invalid probabilities")
    prec,rec,f1,_ = precision_recall_fscore_support(y,p>=.5,average="binary",zero_division=0)
    return dict(auc=roc_auc_score(y,p),accuracy=np.mean(y==(p>=.5)),precision=prec,
                recall=rec,f1=f1,brier=np.mean((p-y)**2),
                ece=pd.Series(y-p).groupby(np.minimum(9,(p*10).astype(int))).sum().abs().sum()/len(y))


def adoption():
    z = np.load(d/"adoption_v6_private_oof.npz")
    locked(z["cc"],z["fold_cc"])
    use = z["fold_cc"]!=0
    ids,folds,y = [z[k][use] for k in ("pet","fold_cc","y")]
    frame = pd.read_csv(root.parent/"petfinder-adoption-prediction/train/train.csv").set_index("PetID").loc[ids]
    locked(frame.RescuerID.to_numpy(),folds)
    speed = frame.AdoptionSpeed.to_numpy()
    np.testing.assert_array_equal(y,speed>=3)
    cached = np.load(out/"nested_rank_fixed.npz")
    np.testing.assert_array_equal(folds,cached["folds"])
    ref = cached["p"]
    scores = ordinal(build_rich_tabular(frame),speed,folds)
    ord_logit = scores@np.array([.2,.6,.2])
    preds = dict(reference=ref,binary_tree=expit(scores[:,1]),ordinal=expit(ord_logit),
                 hybrid=expit(.8*logit(ref)+.2*ord_logit))
    np.savez(out/"ordinal.npz",ids=ids,folds=folds,**preds)
    result = {}
    for name,p in preds.items():
        errors = (p>=.5)!=y
        result[name] = dict(**binary(y,p),errors_by_speed=np.bincount(speed[errors],minlength=5).tolist())
    return result


def kernel_predict(k,y,train,test,alpha):
    if np.any(train & test):
        raise ValueError("training and prediction overlap")
    mat = k[np.ix_(train,train)]
    mat.flat[::len(mat)+1] += alpha
    mu = y[train].mean()
    w = solve(mat,y[train]-mu,assume_a="pos")
    return np.clip(mu+k[np.ix_(test,train)]@w,1,100),w,mu


def photos():
    s = np.load(d/"v3_splits.npz")
    ids,g = s["all_ids"],s["groups"]
    a,v,t,res = [s[k].astype(bool) for k in ("tr_mask","va_mask","te_mask","res_mask")]
    if not np.all(a.astype(int)+v+t==1) or not t[res].all():
        raise ValueError("invalid split")
    locked(g,v.astype(int)+2*t)
    frozen = pd.read_csv(out/"frozen.csv")
    np.testing.assert_array_equal(frozen.id,ids)
    np.testing.assert_array_equal(frozen.split,np.select([a,v],["train","val"],"test"))
    y = pd.read_csv(root.parent/"petfinder-pawpularity-score/train.csv").set_index("Id").loc[ids].Pawpularity.to_numpy()
    x = np.column_stack([normalize(np.load(root/"paw_gold_push"/(k+"_4tta.npz"))["emb_4tta"].astype("f"))
                for k in ("siglip2_so400m_384","pecore_l14_336")])
    r = np.load(out/"ridge.npz")
    ref = (x[t]@r["w"]+r["b"]).clip(1,100)
    k = (x@x.T).astype(float)
    k -= 2
    np.exp(k,out=k)
    alpha = min([.05,.3,1.5],key=lambda h:np.mean((kernel_predict(k,y,a,v,h)[0]-y[v])**2))
    pred,w,mu = kernel_predict(k,y,a|v,t,alpha)
    np.savez(out/"kernel.npz",train_ids=ids[a|v],test_ids=ids[t],w=w,mu=mu,alpha=alpha,pred=pred)
    def metrics(p):
        e = p-y[t]
        return dict(rmse=np.sqrt(np.mean(e**2)),mae=np.mean(abs(e)),
                    reserved=np.sqrt(np.mean(e[res[t]]**2)),
                    macro=np.sqrt(pd.Series(e**2).groupby(g[t]).mean().mean()),
                    high_bias=e[y[t]>=70].mean())
    sums = pd.DataFrame(dict(new=(pred-y[t])**2,old=(ref-y[t])**2,n=1)).groupby(g[t]).sum().to_numpy()
    b = np.random.default_rng(16).multinomial(len(sums),np.full(len(sums),1/len(sums)),2000)@sums
    ci = np.quantile(np.sqrt(b[:,0]/b[:,2])-np.sqrt(b[:,1]/b[:,2]),[.025,.975])
    return dict(alpha=alpha,ridge=metrics(ref),kernel=metrics(pred),delta95=ci.tolist())


if __name__=="__main__":
    with threadpool_limits(4):
        for task in (adoption,photos):
            report = json.dumps(task(),indent=2,allow_nan=False)
            (out/("v5_"+task.__name__+".json")).write_text(report)
            print(report,flush=True)


def threshold_audit():
    """Retrospective upper bound only. Never use these labels to set a cutoff."""
    from sklearn.metrics import roc_curve
    z = np.load(d/"adoption_v6_private_oof.npz")
    y = z["y"][z["fold_cc"]!=0]
    p = np.load(out/"nested_rank_fixed.npz")["p"]
    fp,tp,_ = roc_curve(y,p,drop_intermediate=False)
    accuracy = tp*y.mean()+(1-fp)*(1-y.mean())
    return dict(best_accuracy=accuracy.max(),best_at_requested_recall=accuracy[tp>=.7628].max())
