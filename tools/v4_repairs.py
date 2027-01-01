"""Private V4 experiments. Run from repository root. No production writes."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

root = Path("data/review")
d = root / "all123_v3_private_audits"
out = root / "v4_repairs"


def locked(groups, folds):
    if pd.Series(folds).groupby(groups).nunique().max() != 1:
        raise ValueError("component crosses folds")


def pairs(owner, y):
    rng = np.random.default_rng(47)
    result = []
    for idx in pd.Series(owner).groupby(owner).indices.values():
        a, b = idx[y[idx] == 1], idx[y[idx] == 0]
        if len(a) and len(b):
            k = rng.choice(len(a)*len(b), min(32, len(a)*len(b)), replace=False)
            result.extend(zip(a[k//len(b)], b[k%len(b)]))
    return np.array(result, dtype=int).reshape(-1, 2)


def adoption():
    from lightgbm import LGBMClassifier
    z = np.load(d/"adoption_v6_private_oof.npz")
    keep = z["fold_cc"] != 0
    f, y = z["fold_cc"][keep], z["y"][keep].astype(int)
    locked(z["cc"], z["fold_cc"])
    df = pd.read_csv(root.parent/"petfinder-adoption-prediction/train/train.csv").set_index("PetID").loc[z["pet"][keep]]
    owner = df.RescuerID.to_numpy()
    locked(owner, f)
    tab = df["Type Age Breed1 Breed2 Gender Color1 Color2 Color3 MaturitySize FurLength Vaccinated Dewormed Sterilized Health Quantity Fee State VideoAmt PhotoAmt".split()].astype(float)
    tab["length"] = df.Description.fillna("").str.len()
    tab["named"] = df.Name.notna().astype(int)
    tab["age_log"] = np.log1p(tab.Age)
    vis = normalize(checked_photos(z["pet"])["U1"][keep])
    scores = {"v3":z["oof_pl_dev"][keep]}
    for name in ("control","balanced","rank","combined"):
        scores[name] = np.full(len(f), np.nan)
    for test in np.unique(f):
        t = f == test
        a = ~t
        x = StandardScaler().fit(tab[a]).transform(tab).clip(-4,4)
        x = np.column_stack([x, vis*5])
        i,j = pairs(owner[a], y[a]).T
        delta = x[a][i]-x[a][j]
        rank = LogisticRegression(C=.02,fit_intercept=False).fit(np.vstack([delta,-delta]), np.repeat([1,0],len(i)))
        r = rank.decision_function(x[t])
        r -= rank.decision_function(x[a]).mean()
        n = pd.Series(owner[a]).groupby(owner[a]).transform("size").to_numpy()
        w = np.minimum(1,np.sqrt(25/n))
        for base, variant, weight in [("control","rank",None),("balanced","combined",w/w.mean())]:
            tree = LGBMClassifier(n_estimators=140,num_leaves=15,learning_rate=.04,n_jobs=3,verbosity=-1,random_state=31)
            tree.fit(tab[a],y[a],sample_weight=weight)
            lr = LogisticRegression(C=.08,max_iter=500).fit(x[a],y[a],sample_weight=weight)
            s = .65*tree.predict(tab[t],raw_score=True)+.35*lr.decision_function(x[t])
            scores[base][t] = expit(s)
            scores[variant][t] = expit(.85*s+.15*r)
    large = pd.Series(owner).groupby(owner).transform("size").to_numpy() >= 100
    np.savez(out/"dev.npz", **scores,fold=f)
    def evaluate(p):
        by = pd.Series(p).groupby(owner)
        pos = pd.Series(y).groupby(owner).sum()
        within = ((by.rank()*y).sum()-(pos*(pos+1)/2).sum())/(pos*(by.size()-pos)).sum()
        prec,rec,f1,_ = precision_recall_fscore_support(y,p>=.5,average="binary")
        return dict(auc=roc_auc_score(y,p),within=within,large=roc_auc_score(y[large],p[large]),
                    large_n=int(large.sum()),brier=np.mean((y-p)**2),accuracy=np.mean((p>=.5)==y),
                    precision=prec,recall=rec,f1=f1, boundary_error=np.mean(((p>=.5)!=y)[df.AdoptionSpeed.isin([2,3])]),
                    ece=pd.Series(y-p).groupby(np.floor(p*10)).sum().abs().sum()/len(y))
    return {k:evaluate(p) for k,p in scores.items()}


def threshold(y,p):
    # One-sided Wilson lower bound on validation, ties kept together.
    order = np.argsort(-p)
    n = np.arange(1,len(y)+1)
    q = np.cumsum(y[order])/n
    z = 1.645
    lower = (q+z*z/(2*n)-z*np.sqrt(q*(1-q)/n+z*z/(4*n*n)))/(1+z*z/n)
    ok = np.where((lower>=.8)&(n>=20)&np.r_[np.diff(p[order])!=0,True])[0]
    return float(p[order[ok[-1]]]) if len(ok) else None


def photos():
    s = np.load(d/"v3_splits.npz")
    ids,g = s["all_ids"],s["groups"]
    a,v,t,res = [s[k].astype(bool) for k in ("tr_mask","va_mask","te_mask","res_mask")]
    assert np.all(a.astype(int)+v+t==1) and np.all(t[res])
    locked(g,v.astype(int)+2*t)
    df = pd.read_csv(root.parent/"petfinder-pawpularity-score/train.csv").set_index("Id").loc[ids]
    big = pd.Series(g[t]).value_counts().index[:2]
    manifest = pd.DataFrame(dict(id=ids,component=g,split=np.select([a,v],["train","val"],"test"),reserved=res))
    path = out/"frozen.csv"
    raw = manifest.to_csv(index=False).encode()
    if path.exists() and path.read_bytes()!=raw:
        raise ValueError("split drift")
    path.write_bytes(raw)
    result = {"sha256":hashlib.sha256(raw).hexdigest()}
    pixels = np.load(d/"paw_browser_area224_u8.npy",mmap_mode="r")
    thumb = pixels[:,::14,::14,:].mean(3).reshape(len(ids),-1).astype("f")
    features = [normalize(np.load(root/"paw_gold_push"/(k+"_4tta.npz"))["emb_4tta"].astype("f"))
                for k in ("siglip2_so400m_384","pecore_l14_336")]
    rows = []
    for group in big:
        ix = np.where(g==group)[0]
        h,sig,pe = [x[ix]@x[ix].T for x in [normalize(thumb-thumb.mean(1,keepdims=True)),*features]]
        i,j = np.where(np.triu((sig>=.93)&(pe<.93)&(h<=.97),1))
        rows.extend(zip(ids[ix[i]],ids[ix[j]]))
    if not (out/"blind_pairs.csv").exists():
        pd.DataFrame(rows,columns=["left","right"]).sample(frac=1,random_state=5).assign(same_animal="",duplicate="").to_csv(out/"blind_pairs.csv",index=False)
    result["pending_pairs"] = len(rows)
    y = df.Pawpularity.to_numpy()
    head = json.loads((root/"all123_v3_offline_candidate/models/paw_ordinal_hurdle_v3.json").read_text())["linear_1view"]
    u = normalize(np.load(d/"paw_fresh_test_int8_embeddings.npz")["U_int8_1s"].astype(float))
    predictions = {"v3":100*expit(u@head["w"]+head["b"])}
    x = np.column_stack(features)
    alpha = min([.1,1,10,100],key=lambda k:np.mean((Ridge(k).fit(x[a],y[a]).predict(x[v])-y[v])**2))
    model = Ridge(alpha).fit(x[a|v],y[a|v])
    predictions["ridge"] = model.predict(x[t]).clip(1,100)
    np.savez(out/"ridge.npz",w=model.coef_,b=model.intercept_,alpha=alpha)
    result["alpha"] = alpha
    for name,p in predictions.items():
        err = (p-y[t])**2
        result[name] = dict(rmse=np.sqrt(err.mean()),macro=np.sqrt(pd.Series(err).groupby(g[t]).mean().mean()),
                            reserved=np.sqrt(err[res[t]].mean()),other=np.sqrt(err[~np.isin(g[t],big)].mean()))
    errors = pd.DataFrame({k:(p-y[t])**2 for k,p in predictions.items()})
    totals = errors.assign(n=1).groupby(g[t]).sum().to_numpy()
    draws = np.random.default_rng(49).multinomial(len(totals),np.full(len(totals),1/len(totals)),2000) @ totals
    result["paired_rmse_delta_95"] = np.quantile(np.sqrt(draws[:,1]/draws[:,2])-np.sqrt(draws[:,0]/draws[:,2]),[.025,.975]).tolist()
    cache = np.load(root/"unconstrained_upgrade/paw_native_3x3_features.npz")
    np.testing.assert_array_equal(cache["ids"],ids)
    native = cache["X"]
    x = normalize(np.load(d/"v3_paw_embeddings.npz")["U_1s"].astype(float))
    x[t] = u
    scale = StandardScaler().fit(native[a])
    x = np.column_stack([x*10,scale.transform(native).clip(-5,5)])
    for tip,y in [("Blur",df.Blur.to_numpy()),("not_Face",1-df.Face.to_numpy())]:
        clf = LogisticRegression(C=.1,max_iter=500).fit(x[a],y[a])
        p = clf.predict_proba(x)[:,1]
        cut = threshold(y[v],p[v])
        hit = p[t]>=(cut if cut is not None else np.inf)
        result[tip] = dict(ap=average_precision_score(y[t],p[t]),cut=cut,coverage=hit.mean(),
                           precision=y[t][hit].mean() if hit.any() else None,recall=hit[y[t]==1].mean())
        if cut is not None:
            path = out/(tip+".npz")
            np.savez(path,w=clf.coef_[0],b=clf.intercept_[0],mean=scale.mean_,scale=scale.scale_,cut=cut)
            saved = np.load(path)
            replay = np.column_stack([u*10,((native[t]-saved["mean"])/saved["scale"]).clip(-5,5)])
            np.testing.assert_allclose(expit(replay@saved["w"]+saved["b"]),p[t],atol=1e-6)
        if (out/(tip+"_review.csv")).exists():
            continue
        pool = np.where(a)[0]
        review = pool[np.argsort(abs(p[pool]-.5))[:150]]
        pd.DataFrame(dict(id=ids[review],rater1="",rater2="",resolved="")).to_csv(out/(tip+"_review.csv"),index=False)
    return result


def face_budget():
    split = np.load(d/"v3_splits.npz")
    test = split["te_mask"].astype(bool)
    native = np.load(root/"unconstrained_upgrade/paw_native_3x3_features.npz")
    np.testing.assert_array_equal(native["ids"], split["all_ids"])
    labels = pd.read_csv(root.parent/"petfinder-pawpularity-score/train.csv").set_index("Id")
    y = 1-labels.loc[split["all_ids"][test],"Face"].to_numpy()
    u = normalize(np.load(d/"paw_fresh_test_int8_embeddings.npz")["U_int8_1s"].astype(float))
    saved = np.load(out/"not_Face.npz")
    x = np.column_stack([u*10,((native["X"][test]-saved["mean"])/saved["scale"]).clip(-5,5)])
    scores = expit(x@saved["w"]+saved["b"])
    best = np.argsort(-scores)[:52]
    return dict(alerts=len(best),correct=int(y[best].sum()),precision=y[best].mean(),recall=y[best].sum()/y.sum())


def validate_partition(folds, mask, inner, raw=False):
    if mask.dtype != bool or mask.shape != folds.shape or mask.ndim != 1:
        raise ValueError("Invalid training mask")
    if len(inner) < (2 if raw else 3) or len(set(inner)) != len(inner):
        raise ValueError("Insufficient distinct folds")
    if set(folds[mask]) != set(inner) or not np.array_equal(np.isin(folds, inner), mask):
        raise ValueError("Missing, partial or overlapping folds")


def crossfit_profile(x, y, folds):
    scores = np.full(len(y), np.nan)
    for fold in np.unique(folds):
        t = folds == fold
        model = LogisticRegression(C=.5, max_iter=400).fit(x[~t], y[~t])
        scores[t] = model.decision_function(x[t])
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete profile scores")
    return scores


def checked_photos(ids, folder=d, images=root.parent/"petfinder-adoption-prediction/train_images"):
    ids = np.asarray(ids, dtype=str)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate listing IDs")
    with np.load(folder/"v3_ad_photos_123.npz") as cache:
        if "pet" in cache:
            stored = cache["pet"]
        else:
            with np.load(folder/"adoption_v6_private_oof.npz") as reference:
                stored = reference["pet"]
        if not np.array_equal(ids, stored):
            raise ValueError("Photo cache row order mismatch")
        files = {p.stem for p in images.glob("*.jpg")}
        result = {}
        for k in ("1", "2", "3"):
            u, h = cache["U"+k], cache["has"+k]
            if h.dtype != bool or not np.array_equal(h, [pid+"-"+k in files for pid in ids]):
                raise ValueError("Photo presence mismatch")
            if u.shape != (len(ids),768) or not np.isfinite(u).all() or np.any(u[~h]):
                raise ValueError("Invalid photo embedding")
            if not np.allclose(np.linalg.norm(u[h],axis=1),1,atol=.005):
                raise ValueError("Unnormalized photo embedding")
            result["U"+k], result["has"+k] = u,h
    return result


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    with threadpool_limits(3):
        for task in (adoption,photos):
            report = json.dumps(task(),indent=2,allow_nan=False)
            (out/(task.__name__+".json")).write_text(report)
            print(report,flush=True)


