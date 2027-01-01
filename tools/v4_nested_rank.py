"""Evaluate a cross-fitted pairwise ranking feature inside the V3 stack."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
from threadpoolctl import threadpool_limits
from tools.v4_repairs import d, root, out, locked, pairs, checked_photos


def rank_column(tab, vision, owner, y, folds, outer):
    locked(owner, folds)
    scores = np.full(len(y), np.nan)
    for fold in np.unique(folds):
        train = (folds != outer) & (folds != fold)
        test = folds == fold
        scaled = StandardScaler().fit(tab[train]).transform(tab).clip(-4, 4)
        x = np.column_stack([scaled, 5 * vision])
        i, j = pairs(owner[train], y[train]).T
        delta = x[train][i] - x[train][j]
        if not len(delta):
            raise ValueError("No within-rescuer pairs")
        clf = LogisticRegression(fit_intercept=False, C=.02, max_iter=500)
        clf.fit(np.vstack([delta, -delta]), np.repeat([1, 0], len(delta)))
        scores[test] = clf.decision_function(x[test]) - clf.decision_function(x[train]).mean()
    assert np.isfinite(scores).all()
    return scores


def run(clean=False, corrected=False):
    from tools import all123_v3_step3_adoption_and_shelters as v3
    z = np.load(d/"adoption_v6_private_oof.npz")
    locked(z["cc"], z["fold_cc"])
    keep = z["fold_cc"] != 0
    destination = out
    if corrected:
        from tools.v6_train import out as previous, base
        from tools.all123_features import corrected_listing_features
        clean = True
        destination = previous.parent/"v7"
        destination.mkdir(exist_ok=True)
        prior = np.load(previous/"nested_rank_fixed.npz")
        keep &= np.isin(z["pet"],prior["ids"])
        np.testing.assert_array_equal(z["pet"][keep],prior["ids"])
        np.testing.assert_array_equal(z["fold_cc"][keep],prior["folds"])
    elif clean:
        from tools.v6_train import prepare, out as destination, base
        features,_,_,_,approved,_ = prepare()
        keep[keep] = approved
    folds, y, ref = [z[k][keep] for k in ("fold_cc","y","oof_pl_dev")]
    rows = pd.read_csv(root.parent/"petfinder-adoption-prediction/train/train.csv").set_index("PetID").loc[z["pet"][keep]].reset_index()
    if clean:
        rows = pd.read_csv(base/"tables/adoption_train.csv").set_index("PetID").loc[z["pet"][keep]].reset_index()
        rows["Description"] = rows.Description.fillna("").str.normalize("NFC").str.replace(r"\s+"," ",regex=True).str.strip()
        if corrected:
            rows["Name"] = rows.Name.fillna("").str.normalize("NFC").str.replace(r"\s+"," ",regex=True).str.strip()
            features = corrected_listing_features(rows.set_index("PetID"))
            ref = prior["p"]
        np.testing.assert_array_equal(features.index,rows.PetID)
    np.testing.assert_array_equal(rows.AdoptionSpeed >= 3, y)
    owner = rows.RescuerID.to_numpy()
    tab = features if clean else v3.build_rich_tabular(rows)
    idx = tuple(tab.columns.get_loc(k) for k in ("age_log","is_cat","care_done"))
    tab = tab.to_numpy(float).round(4)
    texts = rows.Description.fillna("").astype(str).tolist()
    cache = checked_photos(z["pet"])
    a,b,c = [cache[k][keep].astype(float) for k in ("U1","U2","U3")]
    h,i,j = [cache[k][keep].astype(bool) for k in ("has1","has2","has3")]
    pooled = normalize(a*h[:,None]+b*i[:,None]+c*j[:,None])
    a = normalize(a)
    cos = np.where(h&i,(a*normalize(b)).sum(1),1.)
    head = json.loads((v3.MODELS/"photo_model.json").read_text())["pecore_heads"]
    aux = expit(a@np.array(head["weights"][:13]).T+head["biases"][:13])
    aux[:,0] *= 100
    aux[~h] = 0
    p = np.full(len(y),np.nan)
    for fold in np.unique(folds):
        rank = rank_column(tab,pooled,owner,y,folds,fold)
        train = folds != fold
        predict,_,_ = v3.fit_v6_pipeline(tab,texts,a,pooled,cos,aux,h,y,folds,train,
            list(np.unique(folds[train])),idx,rank_feature=rank)
        p[~train] = predict(np.flatnonzero(~train))[0]
        print(fold,roc_auc_score(y[~train],p[~train]),flush=True)
    def metrics(s):
        groups = pd.Series(s).groupby(owner)
        pos = pd.Series(y).groupby(owner).sum()
        within = ((groups.rank()*y).sum()-(pos*(pos+1)/2).sum())/(pos*(groups.size()-pos)).sum()
        prec,rec,f1,_ = precision_recall_fscore_support(y,s>=.5,average="binary")
        return dict(auc=roc_auc_score(y,s),within=within,accuracy=np.mean((s>=.5)==y),
                    precision=prec,recall=rec,f1=f1,brier=np.mean((s-y)**2),
                    ece=pd.Series(y-s).groupby(np.floor(s*10)).sum().abs().sum()/len(y))
    report = {"v6" if corrected else "v3":metrics(ref),"rank":metrics(p)}
    print(report)
    np.savez(destination/"nested_rank_fixed.npz",p=p,folds=folds,ids=z["pet"][keep])
    (destination/"nested_rank_fixed.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(3):
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--clean",action="store_true")
        parser.add_argument("--corrected",action="store_true")
        args=parser.parse_args()
        run(args.clean,args.corrected)
