"""Tune relative frozen encoder weights without selecting on V6 test outcomes."""
from tools.v6_train import out,d,base,np,pd,json,locked
from sklearn.preprocessing import normalize
from scipy.linalg import solve
from threadpoolctl import threadpool_limits


def fit(sim1,sim2,y,train,test,weight,alpha):
    if (train & test).any():
        raise ValueError("Overlapping splits")
    def kernel(a):
        key=np.ix_(a,train)
        return np.exp(2*(weight*sim1[key].astype(float)+(1-weight)*sim2[key]-1))
    k=kernel(train)
    k.flat[::len(k)+1]+=alpha
    mu=y[train].mean()
    w=solve(k,y[train]-mu,assume_a="pos")
    return (kernel(test)@w+mu).clip(1,100),w,mu


def run():
    selection=pd.read_csv(out/"paw_selection.csv")
    s=np.load(d/"v3_splits.npz")
    ids=selection.id.to_numpy(str)
    np.testing.assert_array_equal(ids,s["all_ids"])
    locked(s["groups"],selection.split.to_numpy())
    a,v,t=[(selection.kept & (selection.split==k)).to_numpy() for k in range(3)]
    old=np.load(out/"paw_kernel.npz")
    np.testing.assert_array_equal(ids[a|v],old["train_ids"])
    np.testing.assert_array_equal(ids[t],old["test_ids"][old["strict"]])
    y=pd.read_csv(base/"tables/pawpularity_train.csv").set_index("Id").loc[ids].Pawpularity.to_numpy()
    sims=[]
    for name in ("siglip2_so400m_384","pecore_l14_336"):
        x=normalize(np.load(d.parent/"paw_gold_push"/(name+"_4tta.npz"))["emb_4tta"].astype("f"))
        sims.append(x@x.T)
    trials=[]
    for weight in (.5,.85,.15):
        for alpha in (1.5,4.,10.):
            p,_,_=fit(*sims,y,a,v,weight,alpha)
            trials.append((float(np.sqrt(np.mean((p-y[v])**2))),weight,alpha))
    _,weight,alpha=min(trials)
    p,w,mu=fit(*sims,y,a|v,t,weight,alpha)
    err=p-y[t]
    ref=old["pred"][old["strict"]]-y[t]
    sums=pd.DataFrame(dict(new=err**2,old=ref**2,n=1)).groupby(s["groups"][t]).sum().to_numpy()
    draws=np.random.default_rng(37).multinomial(len(sums),np.full(len(sums),1/len(sums)),2000)@sums
    ci=np.quantile(np.sqrt(draws[:,0]/draws[:,2])-np.sqrt(draws[:,1]/draws[:,2]),[.025,.975])
    report=dict(selected=min(trials),trials=trials,rmse=np.sqrt(np.mean(err**2)),mae=np.mean(abs(err)),
                baseline=np.sqrt(np.mean(ref**2)),delta_ci=ci.tolist())
    dest=out.parent/"v7"
    dest.mkdir(exist_ok=True)
    np.savez(dest/"paw.npz",train_ids=ids[a|v],test_ids=ids[t],w=w,mu=mu,p=p,weight=weight,alpha=alpha)
    (dest/"paw.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)


if __name__=="__main__":
    with threadpool_limits(3):
        run()
