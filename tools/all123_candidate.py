"""Rebuild private ALL123 candidate with grouped cross-fitting and portable heads."""
import json
import shutil

import numpy as np
from lightgbm import LGBMClassifier
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from tools.all123_features import build_rich_tabular
from tools.audit_all123 import B, D, ROOT, read
from tools.audit_all4 import replay
from tools.synthetic_trial import metrics
from tools.verify_run import development_rows

OUT = ROOT / "all123_repaired"
MODELS = OUT / "models"


def save(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")), encoding="utf8")


def tree(node):
    if "leaf_value" in node:
        return node["leaf_value"]
    assert node["decision_type"] == "<="
    return dict(f=node["split_feature"], t=node["threshold"], d=int(node["default_left"]),
                l=tree(node["left_child"]), r=tree(node["right_child"]))


def export_trees(model):
    return [tree(t["tree_structure"]) for t in model.booster_.dump_model()["tree_info"]]


def linear(model):
    return dict(w=model.coef_[0].tolist(), b=float(model.intercept_[0]))


def classify(x, y):
    return LogisticRegression(C=.5, max_iter=600).fit(x, y)


def boost(x, y):
    return LGBMClassifier(n_estimators=120, num_leaves=13, learning_rate=.04,
                          min_child_samples=70, reg_lambda=6, colsample_bytree=.8,
                          random_state=42, n_jobs=3, verbosity=-1).fit(x, y)


def assess(y, p):
    report = metrics(y, p)
    bins = np.minimum((p*10).astype(int), 9)
    report["ece10"] = float(abs(np.bincount(bins, weights=p-y)).sum()/len(y))
    for t in (.2,.25):
        flags = (p <= t) | (p >= 1-t)
        report[str(t)] = dict(low=int(sum(p<=t)), high=int(sum(p>=1-t)),
                              coverage=float(flags.mean()),
                              accuracy=float(np.mean((p[flags]>=.5)==y[flags])))
    return report


def adoption():
    rows = development_rows()
    with np.load(ROOT/"clean_slate_survival/oof.npz", allow_pickle=True) as a:
        np.testing.assert_array_equal(a["pet"], rows.PetID)
        np.testing.assert_array_equal(a["speed"], rows.AdoptionSpeed)
        fold = a["folds"]
    assert rows.assign(fold=fold).groupby("RescuerID").fold.nunique().max()==1
    y = (rows.AdoptionSpeed.to_numpy()>=3).astype(int)
    has = rows.PhotoAmt.to_numpy()>0
    with np.load(D/"student_ns_caches.npz") as z:
        u,v = (normalize(z[k].astype(float)) for k in ("U_ad_p1","U_ad_p13"))
        cosine = z["gal_cos_12"]
    for x in (u,v):
        np.testing.assert_array_equal(has,np.linalg.norm(x,axis=1)>0)
    profile = build_rich_tabular(rows)
    names = list(profile.columns)
    x = profile.to_numpy(dtype=float)
    photo = read(B/"photo_model.json")["pecore_heads"]
    aux = expit(u@np.asarray(photo["weights"][:13]).T+photo["biases"][:13])
    aux[:,0] *= 100
    aux[~has] = 0
    extra = ["profile_logit","visual_logit","cosine","popularity"]+[f"aux{i}" for i in range(12)]
    extra += ["age_visual","cat_visual","care_visual","profile_visual"]
    all_folds = frozenset(np.unique(fold))
    idx = np.arange(len(y))
    memo = {}

    def train_ids(excluded):
        return idx[~np.isin(fold,list(excluded))]

    def base(excluded):
        # Each cache key excludes every validation fold above this layer.
        if excluded not in memo:
            tr = train_ids(excluded)
            photos = tr[has[tr]]
            tab = boost(x[tr],y[tr])
            vis = classify(v[photos],y[photos])
            pl = tab.predict(x,raw_score=True)
            vl = np.where(has,vis.decision_function(v),0.)
            memo[excluded] = np.column_stack([pl,vl])
            if not excluded:
                model["profile"] = export_trees(tab)
                model["visual"] = linear(vis)
        return memo[excluded]

    def cross(layer, excluded):
        chunks = []
        for f in sorted(all_folds-excluded):
            va = idx[fold==f]
            chunks.append((va,layer(excluded|{f})[va]))
        ids = np.concatenate([i for i,_ in chunks])
        return np.vstack([z for _,z in chunks])[np.argsort(ids)]

    def mixed(ids, z):
        pl,vl=z.T
        return np.column_stack([x[ids],z,cosine[ids],aux[ids],
            *[profile[k].to_numpy()[ids]*vl for k in ("age_log","is_cat","care_done")],pl*vl])

    second = {}
    def stack(excluded):
        if excluded not in second:
            tr = train_ids(excluded)
            z = cross(base,excluded)
            current = base(excluded)
            ok = has[tr]
            logits = []
            for key,emb in (("first",u),("pooled",v)):
                clf = classify(np.column_stack([z[ok,0],emb[tr[ok]]]),y[tr[ok]])
                value = clf.decision_function(np.column_stack([current[:,0],emb]))
                logits.append(np.where(has,value,current[:,0]))
                if not excluded:
                    model[key] = linear(clf)
            gb = boost(mixed(tr,z),y[tr])
            logits.append(gb.predict(mixed(idx,current),raw_score=True))
            second[excluded] = np.column_stack(logits)
            if not excluded:
                model["trees"] = export_trees(gb)
        return second[excluded]

    model = dict(version=4, profile_names=names, feature_names=names+extra,
                 calibration="platt3", tiers=[.25,.75], no_photo_visual_logit=0)
    oof = np.full(len(y),np.nan)
    for f in sorted(all_folds):
        excluded = frozenset([f])
        train = train_ids(excluded)
        platt = classify(cross(stack,excluded),y[train])
        oof[fold==f]=platt.predict_proba(stack(excluded)[fold==f])[:,1]
    assert np.isfinite(oof).all()
    empty=frozenset()
    final=classify(cross(stack,empty),y)
    model["platt"]=linear(final)
    fitted=final.predict_proba(stack(empty))[:,1]
    save(MODELS/"adoption_fusion_v4.json",model)
    np.savez_compressed(OUT/"adoption_private.npz",pet=rows.PetID.to_numpy(str),y=y,fold=fold,
                        oof=oof,fitted=fitted)
    return assess(y,oof)


def shelters():
    import pandas as pd
    from tools.all4_shelter_ablation import corrected_matrix
    from tools.audit_all4 import ARCHIVE
    df=pd.read_parquet(ROOT/"track2_loso_shelter/unified_8_shelters.parquet")
    years=read(ARCHIVE/"offline_teachers/lever1_survival_report.json")["test_years"]
    df=df[df.shelter.isin(years)].reset_index(drop=True)
    x,names=corrected_matrix(df)
    y=df.not_adopted_30d.to_numpy(dtype=int)
    dates=pd.to_datetime(df.intake_date)
    boundary=df.shelter.map(years).to_numpy()
    valid=(dates+pd.Timedelta(days=30)).dt.year.to_numpy()<boundary
    bundle=dict(feature_names=names, defaults=dict(zip(names,np.median(x[valid],axis=0).tolist())),
                landmarks={})
    report={}
    for day in [0,3,7,14]:
        active=df.days.to_numpy()>=day
        tr=valid&active
        va=(df.year.to_numpy()==boundary)&active
        fit=LGBMClassifier(n_estimators=85,learning_rate=.06,num_leaves=15,min_child_samples=100,
            subsample=.8,subsample_freq=1,colsample_bytree=.85,random_state=42+day,
            n_jobs=4,verbosity=-1).fit(x[tr],y[tr])
        trees=export_trees(fit)
        pred,_=replay(trees,x[va],names)
        np.testing.assert_allclose(pred,fit.predict_proba(x[va])[:,1],atol=1e-8)
        key=f"day_{day}"
        bundle["landmarks"][key]=dict(day=day,trees=trees)
        report[key]=dict(n=int(va.sum()),**assess(y[va],pred))
    save(MODELS/"shelter_survival_day0_14.json",bundle)
    return report


def main():
    MODELS.mkdir(parents=True,exist_ok=True)
    (OUT/"parity.json").unlink(missing_ok=True)
    for filename in ("labels.json","photo_model.json","paw_distributional_head.json",
                     "coaching_mlp_fp16.bin","coaching_mlp_meta.json","petoptics_mlp_fp16.bin",
                     "petoptics_mlp_meta.json","claim_safeguard_v2.json"):
        shutil.copy2(B/filename,MODELS/filename)
    shutil.copytree(B/"encoder",MODELS/"encoder",dirs_exist_ok=True)
    results=dict(adoption=adoption(),shelters=shelters())
    save(OUT/"metrics.json",results)
    print(results["adoption"])
    print({k:v["auc"] for k,v in results["shelters"].items()})


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
