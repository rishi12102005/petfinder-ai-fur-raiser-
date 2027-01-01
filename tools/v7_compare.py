"""Paired comparison on the pinned cleaned rows, with group-aware uncertainty."""
from tools.v6_train import out,d,base,pd,np,json
from sklearn.metrics import roc_auc_score


def run():
    dest=out.parent/"v7"
    before=np.load(out/"nested_rank_fixed.npz")
    after=np.load(dest/"nested_rank_fixed.npz")
    for k in ("ids","folds"):
        np.testing.assert_array_equal(before[k],after[k])
    ids=after["ids"]
    z=np.load(d/"adoption_v6_private_oof.npz")
    cc=pd.Series(z["cc"],index=z["pet"]).loc[ids].to_numpy()
    speed=pd.read_csv(base/"tables/adoption_train.csv").set_index("PetID").loc[ids].AdoptionSpeed.to_numpy()
    y=speed>=3
    old,new=before["p"],after["p"]
    _,g=np.unique(cc,return_inverse=True)
    n=g.max()+1
    rng=np.random.default_rng(17)
    delta=[]
    for _ in range(1000):
        w=np.bincount(rng.integers(n,size=n),minlength=n)[g]
        delta.append(roc_auc_score(y,new,sample_weight=w)-roc_auc_score(y,old,sample_weight=w))
    err0,err1=(old>=.5)!=y,(new>=.5)!=y
    report=dict(auc_delta95=np.quantile(delta,[.025,.975]).tolist(),fixed=int((err0&~err1).sum()),
                introduced=int((err1&~err0).sum()),old_errors=np.bincount(speed[err0]).tolist(),
                new_errors=np.bincount(speed[err1]).tolist())
    (dest/"paired.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    run()
