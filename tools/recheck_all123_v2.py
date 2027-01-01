"""Read-only check of the archived V2 files, including threshold cross-fitting."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold

ROOT=Path(__file__).resolve().parents[1]/"data/review"
R=ROOT/"all123_v2_offline_candidate"
A=R/"audits"
B=R/"models"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def operating(y,hit):
    y=y.astype(bool)
    return dict(n=len(y),hits=int(hit[y].sum()),false_alerts=int(hit[~y].sum()),
                recall=hit[y].mean(),fpr=hit[~y].mean(),precision=y[hit].mean())


def check_adoption():
    z=np.load(A/"adoption_v5_private_oof.npz",allow_pickle=False)
    ids=z["pet"].astype(str)
    df=pd.read_csv(ROOT.parent/"petfinder-adoption-prediction/train/train.csv").set_index("PetID").loc[ids]
    y=(df.AdoptionSpeed.to_numpy()>=3).astype(int)
    np.testing.assert_array_equal(y,z["y"])
    fold=z["fold_cc"]
    cc=z["cc"]
    assert df.index.is_unique
    for group in [cc, df.RescuerID.to_numpy()]:
        assert pd.Series(fold).groupby(group).nunique().max()==1
    results={}
    for name in ("oof_platt","oof_pchip"):
        p=z[name]
        bins=np.minimum((10*p).astype(int),9)
        res=dict(auc=roc_auc_score(y,p),ap=average_precision_score(y,p),
                 brier=np.mean((p-y)**2),ece=abs(np.bincount(bins,weights=p-y)).sum()/len(y),
                 accuracy=np.mean((p>=.5)==y),low=int(sum(p<=.2)),high=int(sum(p>=.8)))
        for species,key in [(2,"kitten"),(1,"puppy")]:
            sub=((df.Type==species)&(df.Age<=4)&(df.Quantity==1)).to_numpy()
            scores=p[sub]
            labels=y[sub]
            t=np.quantile(scores[labels==0],.8)
            # A fold's predictor never saw labels from that fold. Split that fold
            # again by CC, so its threshold never sees the scored groups either.
            thresholds=np.full(len(y),np.nan)
            for f in np.unique(fold):
                ids_f=np.flatnonzero(sub & (fold==f))
                for tr,va in GroupKFold(3).split(ids_f,groups=cc[ids_f]):
                    calibration=ids_f[tr]
                    negatives=p[calibration[y[calibration]==0]]
                    thresholds[ids_f[va]]=np.nextafter(np.quantile(negatives,.8,method="higher"),np.inf)
            assert np.isfinite(thresholds[sub]).all()
            res[key]=dict(auc=roc_auc_score(labels,scores),base=operating(labels,scores>=.5),
                          same_labels=operating(labels,scores>=t),threshold=t,
                          crossfit=operating(labels,scores>=thresholds[sub]))
        results[name]=res
    return results


def check_photos():
    z=np.load(A/"paw_test1466_int8_embeddings.npz")
    df=pd.read_csv(ROOT.parent/"petfinder-pawpularity-score/train.csv").set_index("Id").loc[z["ids"].astype(str)]
    assert df.index.is_unique
    y=df.Pawpularity.to_numpy()
    model=read(B/"paw_ordinal_hurdle_head.json")
    result={}
    for key,suffix in [("U_int8_1s","1view"),("U_int8_2t","2view_optional")]:
        x=z[key].astype(float)
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        linear=model["linear_"+suffix]
        p=100*expit(x@linear["w"]+linear["b"])
        h=model["ordinal_hurdle_"+suffix]
        mu=x@h["w_mu"]
        scale=np.exp(h["scale_clip_tanh"]*np.tanh(x@h["w_s"]+h["b_s"]))
        high=expit(x@h["w_100"]+h["b_100"])
        exceed=high[:,None]+(1-high[:,None])*expit((mu[:,None]+h["alphas"])/scale[:,None])
        assert np.all(np.diff(np.column_stack([exceed,high]),axis=1)<=0)
        result[suffix]=dict(n=len(y),rmse=np.sqrt(np.mean((p-y)**2)),
                            mae=np.mean(abs(p-y)),spearman=spearmanr(y,p).statistic,
                            auc70=roc_auc_score(y>=70,exceed[:,13]),auc100=roc_auc_score(y==100,high))
    return result


def check_shelters(model_path=None):
    from tools.audit_all4 import replay, ARCHIVE
    from tools.all4_shelter_ablation import corrected_matrix
    model=read(model_path or B/"shelter_survival_v2_day0_14.json")
    years=read(ARCHIVE/"offline_teachers/lever1_survival_report.json")["test_years"]
    df=pd.read_parquet(ROOT/"track2_loso_shelter/unified_8_shelters.parquet")
    end=pd.to_datetime(df.outcome_date,utc=True)
    start=pd.to_datetime(df.intake_date,utc=True)
    mask=(df.year==df.shelter.map(years)) & end.notna() & (
        start+pd.Timedelta(days=30)<=end.groupby(df.shelter).transform("max"))
    df=df[mask].reset_index(drop=True)
    x,names=corrected_matrix(df)
    assert names==model["feature_names"]
    result={}
    for key,point in model["landmarks"].items():
        active=df.days.to_numpy()>=point["day"]
        p,_=replay(point["trees"],x[active],names)
        co=point["platt_calibration"]
        pred=expit(co["w"]*np.log(p/(1-p))+co["b"])
        y=df.not_adopted_30d.to_numpy()[active]
        bins=np.minimum((10*pred).astype(int),9)
        result[key]=dict(n=len(y),auc=roc_auc_score(y,p),
                         calibrated_ece=abs(np.bincount(bins,weights=pred-y)).sum()/len(y))
    return result


if __name__=="__main__":
    for directory in (R,ROOT/"best_model_2026-12-29_all4_apache2",ROOT/"best_model_2026-12-30_all123_apache2"):
        manifest=read(next(directory.glob("BEST*MANIFEST.json")))
        assert len(manifest["files"])==manifest["file_count"]
        for entry in manifest["files"]:
            p=directory/entry["path"]
            assert p.resolve().is_relative_to(directory.resolve()) and p.stat().st_size==entry["bytes"]
            with p.open("rb") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==entry["sha256"]
    print(json.dumps(dict(adoption=check_adoption(),photos=check_photos(),shelters=check_shelters()),indent=2))
