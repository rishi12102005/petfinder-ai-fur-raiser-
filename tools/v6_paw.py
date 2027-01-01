"""Check the original photo order before fitting a clean, group-disjoint photo model."""
from PIL import Image
from sklearn.preprocessing import normalize
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from tools.v6_train import base,d,out,pd,np,json,locked,quarantine
from tools.v5_challengers import kernel_predict


def run():
    report=json.loads((out/"integrity.json").read_text())
    if report["failed_images"] or report["failed_tables"]:
        raise ValueError("source integrity")
    gold=d.parent/"paw_gold_push"
    s=np.load(d/"v3_splits.npz")
    ids,g=s["all_ids"],s["groups"]
    a,v,t,res=[s[k].astype(bool) for k in ("tr_mask","va_mask","te_mask","res_mask")]
    if not np.all(a.astype(int)+v+t==1) or not t[res].all():
        raise ValueError("split mismatch")
    split=v.astype(int)+2*t
    locked(g,split)
    table=pd.read_csv(base/"tables/pawpularity_train.csv").set_index("Id")
    if not table.index.is_unique or set(ids)!=set(table.index):
        raise ValueError("invalid photo IDs")
    y=table.loc[ids].Pawpularity.to_numpy()
    if not np.all((y>=1)&(y<=100)):
        raise ValueError("invalid target")
    original=np.load(gold/"master_gold_paw_oofs.npz")
    np.testing.assert_array_equal(y,np.r_[original["y_cv"],original["y_te"]])
    images=pd.read_csv(base/"image_manifest.csv",dtype={"record_id":str})
    unsafe=quarantine(images,ids,split,"pawpularity")
    pixels=np.load(gold/"paw_pixels_336_u8.npy",mmap_mode="r")
    mismatches=[]
    for i,pid in enumerate(ids):
        with Image.open(d.parents[1]/"petfinder-pawpularity-score/train"/(pid+".jpg")) as im:
            raw=np.asarray(im.convert("RGB").resize((336,336),Image.Resampling.BILINEAR))
        if not np.array_equal(raw,pixels[i]):
            mismatches.append(pid)
    bad=np.isin(ids,list(unsafe)+mismatches)
    keep=~np.isin(g,g[bad])
    pd.DataFrame(dict(id=ids,split=split,kept=keep,hash_overlap=np.isin(ids,list(unsafe)),pixel_mismatch=np.isin(ids,mismatches))).to_csv(out/"paw_selection.csv",index=False)
    if len(mismatches)>len(ids)*.01:
        raise ValueError(f"Cache alignment failed on {len(mismatches)} photos")
    train,test=(a|v)&keep,t&keep
    x=np.column_stack([normalize(np.load(gold/(name+"_4tta.npz"))["emb_4tta"].astype("f"))
                       for name in ("siglip2_so400m_384","pecore_l14_336")])
    if not np.isfinite(x).all() or len(x)!=len(ids):
        raise ValueError("Invalid photo feature matrix")
    k=(x@x.T).astype(float)
    k-=2
    np.exp(k,out=k)
    alpha=min([.05,.3,1.5],key=lambda h:np.mean((kernel_predict(k,y,a&keep,v&keep,h)[0]-y[v&keep])**2))
    all_test=t&~np.isin(ids,mismatches)
    pred,w,mu=kernel_predict(k,y,train,all_test,alpha)
    baseline=Ridge(1.).fit(x[train],y[train]).predict(x[all_test]).clip(1,100)
    def metrics(p,mask):
        err=p[mask[all_test]]-y[mask]
        return dict(rmse=np.sqrt(np.mean(err**2)),mae=np.mean(abs(err)),
                    macro=np.sqrt(pd.Series(err**2).groupby(g[mask]).mean().mean()),
                    reserved=np.sqrt(np.mean(err[res[mask]]**2)))
    result=dict(overlap=len(unsafe),pixel_mismatches=len(mismatches),excluded=int((~keep).sum()),
                train=int(train.sum()),test=int(test.sum()),alpha=alpha,linear=metrics(baseline,test),kernel=metrics(pred,test),
                original_n=int(all_test.sum()),original_linear=metrics(baseline,all_test),original_kernel=metrics(pred,all_test))
    np.savez(out/"paw_kernel.npz",train_ids=ids[train],test_ids=ids[all_test],strict=test[all_test],w=w,mu=mu,alpha=alpha,pred=pred)
    (out/"paw_metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)


if __name__=="__main__":
    with threadpool_limits(3):
        run()
