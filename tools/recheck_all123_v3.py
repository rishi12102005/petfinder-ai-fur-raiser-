"""Independent, read-only replay of V3 saved outputs and split checks."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score, r2_score

root=Path(__file__).resolve().parents[1]/"data/review"
r=root/"all123_v3_offline_candidate"
b=r/"models"
d=root/"all123_v3_private_audits"
prev=root/"all123_v2_offline_candidate"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def verify():
    m=read(r/"BEST_V3_MANIFEST.json")
    assert {x["path"] for x in m["files"]}=={f.relative_to(r).as_posix() for f in r.rglob("*")
                                            if f.is_file() and f.name!="BEST_V3_MANIFEST.json"}
    for item in m["files"]:
        f=r/item["path"]
        assert f.stat().st_size==item["bytes"]
        with f.open("rb") as stream:
            assert hashlib.file_digest(stream,"sha256").hexdigest()==item["sha256"]
    h=hashlib.sha256()
    for part in sorted((b/"encoder").glob("pe-*.bin")):
        h.update(part.read_bytes())
    with (d/"pe_v3_grouped_int8.onnx").open("rb") as stream:
        assert h.hexdigest()==hashlib.file_digest(stream,"sha256").hexdigest()
    print("Manifest",len(m["files"]),m["total_bytes"])


def adoption():
    a=np.load(d/"adoption_v6_private_oof.npz")
    old=np.load(prev/"audits/adoption_v5_private_oof.npz")
    df=pd.read_csv(root.parent/"petfinder-adoption-prediction/train/train.csv").set_index("PetID").loc[a["pet"]]
    y=a["y"]
    np.testing.assert_array_equal(y,df.AdoptionSpeed>=3)
    f=a["fold_cc"]
    for g in (df.RescuerID.to_numpy(),a["cc"]):
        assert pd.Series(f).groupby(g).nunique().max()==1
    test=f==0
    print("Previously in V2 development",np.isin(a["pet"][test],old["pet"]).sum())
    owners=df.RescuerID.to_numpy()[test]
    sizes=pd.Series(owners).value_counts()
    print("Largest rescuer counts",sizes.values[:5])
    for count in [1,3]:
        keep=~np.isin(owners,sizes.index[:count])
        print("Sensitivity only, excluding",count,roc_auc_score(y[test][keep],a["p_pl_conf"][keep]))
    old_scores=pd.Series(old["oof_platt"],index=old["pet"]).loc[df.index[test]]
    print("V2 OOF on same confirmation IDs",roc_auc_score(y[test],old_scores))
    for name,p,t in [("dev",a["oof_pl_dev"][~test],y[~test]),("confirmation",a["p_pl_conf"],y[test]),
                    ("pchip",a["p_pc_conf"],y[test])]:
        bins=np.minimum((p*10).astype(int),9)
        print(name,len(t),dict(auc=roc_auc_score(t,p),ap=average_precision_score(t,p),
              accuracy=float(np.mean((p>=.5)==t)),brier=float(np.mean((p-t)**2)),
              ece=float(abs(np.bincount(bins,weights=p-t)).sum()/len(t))))
    thresholds=read(b/"adoption_fusion_v6.json")["opt_in_subgroup_cp_thresholds_fpr20"]
    for k,t in [("single_kitten_le4m",2),("single_puppy_le4m",1)]:
        mask=((df.Type==t)&(df.Age<=4)&(df.Quantity==1)).to_numpy()[test]
        truth=y[test][mask].astype(bool)
        for cut in (.5,thresholds[k]["cp95"]):
            alert=a["p_pl_conf"][mask]>=cut
            print(k,cut,"tp fp recall fpr precision",alert[truth].sum(),alert[~truth].sum(),
                  alert[truth].mean(),alert[~truth].mean(),truth[alert].mean())


def photo():
    s=np.load(d/"v3_splits.npz")
    masks=[s[k] for k in ("tr_mask","va_mask","te_mask")]
    assert np.all(np.sum(masks,axis=0)==1)
    groups=[set(s["groups"][m]) for m in masks]
    assert sum(map(len,groups))==len(set.union(*groups))
    test=masks[-1]
    assert np.all(test[s["res_mask"]])
    ids=s["all_ids"][test]
    y=pd.read_csv(root.parent/"petfinder-pawpularity-score/train.csv").set_index("Id").loc[ids].Pawpularity.to_numpy()
    h=read(b/"paw_ordinal_hurdle_v3.json")
    z=np.load(d/"paw_fresh_test_int8_embeddings.npz")["U_int8_1s"].astype(float)
    z/=np.linalg.norm(z,axis=1,keepdims=True)
    p=100*expit(z@h["linear_1view"]["w"]+h["linear_1view"]["b"])
    old=np.load(prev/"audits/paw_test1466_int8_embeddings.npz")
    match=np.isin(ids,old["ids"])
    print("splits",list(map(np.sum,masks)),"V2 test overlap",match.sum())
    for name,m in [("all",np.ones(len(ids),bool)),("reserved",s["res_mask"][test]),("remaining",~s["res_mask"][test])]:
        print(name,m.sum(),"rmse mae r2 spearman",np.sqrt(np.mean((p[m]-y[m])**2)),
              np.mean(abs(p[m]-y[m])),r2_score(y[m],p[m]),spearmanr(p[m],y[m]).statistic)
    v2=read(prev/"models/paw_ordinal_hurdle_head.json")["linear_1view"]
    u=old["U_int8_1s"].astype(float)
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    p2=pd.Series(100*expit(u@v2["w"]+v2["b"]),index=old["ids"]).loc[ids[match]].to_numpy()
    print("same ids V2 V3 RMSE",*[np.sqrt(np.mean((q-y[match])**2)) for q in [p2,p[match]]])


if __name__=="__main__":
    verify()
    adoption()
    photo()
    from tools.recheck_all123_v2 import check_shelters
    print(check_shelters(b/"shelter_survival_v3_day0_14.json"))
