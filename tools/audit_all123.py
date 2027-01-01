"""Replay exported ALL123 heads on cached features without touching the app."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, r2_score
from tools.audit_all4 import ROOT, PACK, replay, read
from tools.synthetic_trial import metrics

R = ROOT/"best_model_2026-12-30_all123_apache2"
B = R/"browser_ready_models_all123_apache2_98mb"
D = ROOT/"all123_ethical_push"


def mlp(name,x):
    meta = read(B/f"{name}_mlp_meta.json")
    data = (B/f"{name}_mlp_fp16.bin").read_bytes()
    assert len(data) == meta["total_bytes"]
    m = {k:np.frombuffer(data,"<f2",v["numel"],v["offset_bytes"]).reshape(v["shape"]).astype(float)
         for k,v in meta["layout"].items()}
    assert all(np.isfinite(v).all() for v in m.values()) and min(m["std"])>0
    z = ((x-m["mean"])/m["std"])@m["W1"].T+m["b1"]
    return (z*expit(z))@m["W2"].T+m["b2"], m, meta


def regression(y,p):
    return dict(rmse=np.sqrt(np.mean((y-p)**2)),mae=np.mean(abs(y-p)),
                r2=r2_score(y,p),spearman=spearmanr(y,p).statistic)


def main():
    manifest = read(R/"BEST_MODEL_MANIFEST.json")
    for entry in manifest["files"]:
        path=R/entry["path"]
        assert path.resolve().is_relative_to(R.resolve()) and path.stat().st_size==entry["bytes"]
        with path.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==entry["sha256"]
    config=read(B/"photo_model.json")
    enc=config["encoder"]
    digest=hashlib.sha256()
    for part in enc["parts"]:
        digest.update((B/"encoder"/part).read_bytes())
    with (B/"pe_unified_ns_int8.onnx").open("rb") as f:
        assert digest.hexdigest()==enc["sha256"]==hashlib.file_digest(f,"sha256").hexdigest()
    out=dict(files=len(manifest["files"]),shelter_unchanged=(B/"shelter_survival_day0_14.json").read_bytes()==(PACK/"shelter_survival_day0_14.json").read_bytes())
    ns=np.load(D/"student_ns_caches.npz")
    split=np.load(ROOT/"verified_photo_tips_v2/test_predictions.npz")
    ids=[str(i).removeprefix("paw_") for i in split["sample_id"][split["source"]=="pawpularity"]]
    test=pd.read_csv(ROOT.parent/"petfinder-pawpularity-score/train.csv").set_index("Id").loc[ids]
    n=len(ids)
    y=test.Pawpularity.to_numpy()
    np.testing.assert_array_equal(y,np.load(ROOT/"paw_gold_push/master_gold_paw_oofs.npz")["y_te"])
    u,v=[ns[k][-n:].astype(float) for k in ("U_paw_1s","U_paw_2t")]
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    v/=np.linalg.norm(v,axis=1,keepdims=True)
    h=config["pecore_heads"]
    linear=u@np.array(h["weights"]).T+h["biases"]
    p=100*expit(linear[:,0])
    c=read(B/"paw_distributional_head.json")
    def head(k):
        return expit(v@c[k]["w"]+c[k]["b"])
    q=100*head("linear_2tta")
    z=(np.column_stack([p,q])-c["mean"])/c["std"]
    probs=np.column_stack([expit(z@t["w"]+t["b"]) for t in c["thresholds"]])
    out["one"]=regression(y,p)
    out["two"]=regression(y,q)
    out["cdf"]=regression(y,np.clip(2.5+5*probs.sum(1),1,100))
    out["crossing_rows"]=int((np.diff(probs,axis=1)>0).any(1).sum())
    out["largest_crossing"]=float(np.diff(probs,axis=1).max())
    out["p100_above_p70"]=int((head("hurdle_100")>head("p70_emb_head")).sum())
    out["linear_errors"]={}
    for key,mask in (("low",y<30),("mid",(y>=30)&(y<70)),("high",y>=70)):
        out["linear_errors"][key]=[int(mask.sum()),float((q-y)[mask].mean()),
                                  float(((q-y)[mask]**2).sum()/((q-y)**2).sum())]
    out["tails"]={}
    for cut,k in [(70,"p70_emb_head"),(100,"hurdle_100")]:
        pred=head(k)
        out["tails"][cut]=[int(sum(y>=cut)),roc_auc_score(y>=cut,pred),average_precision_score(y>=cut,pred)]
    out["tail_bias"]=float((q-y)[y>=70].mean())
    out["tail_share"]=float(((q-y)[y>=70]**2).sum()/((q-y)**2).sum())
    groups=split["group_id"][split["source"]=="pawpularity"]
    _,idx=np.unique(groups,return_inverse=True)
    g=idx.max()+1
    rng=np.random.default_rng(30)
    deltas=[]
    for _ in range(2000):
        w=np.bincount(rng.integers(g,size=g),minlength=g)[idx]
        deltas.append(np.sqrt(np.average((q-y)**2,weights=w))-np.sqrt(np.average((p-y)**2,weights=w)))
    out["two_minus_one_95"]=np.percentile(deltas,[2.5,97.5]).tolist()
    po=np.load(ROOT/"all4_breakthrough/lever2_petoptics_quality/petoptics_targets.npz")
    start=int(po["n_tr"]+po["n_va"])
    x=np.column_stack([ns["po_U"][start:],po["opt_f"][start:]])
    out["quality"]=regression(po["yq"][start:],100*expit(mlp("petoptics",x)[0].ravel()))
    nat=np.load(ROOT/"unconstrained_upgrade/paw_native_3x3_features.npz")["X"][-n:]
    raw,m,meta=mlp("coaching",np.column_stack([v,nat]))
    ln=(v-v.mean(1,keepdims=True))/np.sqrt(v.var(1,keepdims=True)+1e-8)
    aux=(ln*m["ns_ln_w"]+m["ns_ln_b"])@m["ns_aux_w"].T+m["ns_aux_b"]
    out["tips"]={}
    for name,tip in meta["tips"].items():
        i=config["outputs"].index(name)-1
        alpha=meta["blend_alpha_ns"][name]
        z=alpha*aux[:,i]+(1-alpha)*raw[:,i]
        if name=="Blur":
            cal=config["blur_calibrator"]
            z=((np.column_stack([z,linear[:,12],nat])-cal["mean"])/cal["std"])@cal["weights"]+cal["intercept"]
        bad=int(name not in ("Face","Eyes","Near"))
        truth=test[name].to_numpy()==bad
        pred=expit(z if bad else -z)
        hit=pred>=tip["threshold"]
        out["tips"][name]=[average_precision_score(truth,pred),truth[hit].mean(),hit[truth].mean()]
    out["tip_means"]=np.mean(list(out["tips"].values()),axis=0).tolist()
    fusion=read(B/"adoption_fusion_browser_v3.json")
    names=fusion["feature_names"]
    _,counts=replay(fusion["trees"],np.zeros((1,len(names))),names)
    out["visual_tree_splits"]={k:v for k,v in counts.items() if "vis" in k}
    speed=np.load(ROOT/"clean_slate_survival/oof.npz")["speed"]
    risk=np.load(D/"all123_browser_adoption_oof.npy")
    out["pchip_export_range"]=[min(fusion["pchip11_knots_y"]),max(fusion["pchip11_knots_y"])]
    out["oof_extremes"]=[int(sum(risk<=.20)),int(sum(risk>=.80))]
    out["adoption"]=metrics((speed>=3).astype(int),risk)
    out["tier"]=dict()
    for t in (.20,.25,.30):
        select=(risk<=t)|(risk>=1-t)
        out["tier"][t]=[int(select.sum()),float(select.mean()),float(((risk[select]>=.5)==(speed[select]>=3)).mean())]
    (D/"audit_replay.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(json.dumps(out))


def check_graph():
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=4
    session=ort.InferenceSession(str(B/"pe_unified_ns_int8.onnx"),options,providers=["CPUExecutionProvider"])
    cache=np.load(ROOT/"unconstrained_upgrade/paw_pixels_224_rgb_u8.npy",mmap_mode="r")
    z=np.load(D/"student_ns_caches.npz")
    indices=np.random.default_rng(30).choice(1466,size=32,replace=False)+8446
    h=read(B/"photo_model.json")["pecore_heads"]
    dual=read(B/"paw_distributional_head.json")["linear_2tta"]
    def normalize(x):
        return x/np.linalg.norm(x,axis=-1,keepdims=True)
    def encode(img):
        return normalize(session.run(None,{"pixels":img[None].astype("f")})[0][0])
    vectors=[]
    for i in indices:
        v=encode(cache[i])
        vectors.append([v,normalize(v+encode(cache[i,:,::-1,:]))])
    results={}
    for i,(key,w,bias) in enumerate([("U_paw_1s",h["weights"][0],h["biases"][0]),
                                     ("U_paw_2t",dual["w"],dual["b"])]):
        delta=100*abs(expit(np.asarray(vectors)[:,i]@w+bias)-expit(normalize(z[key][indices])@w+bias))
        results[key]=dict(mean_absolute_gap=float(delta.mean()),max_absolute_gap=float(delta.max()))
    (D/"graph_check.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    print(results)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--graph",action="store_true")
    if parser.parse_args().graph:
        check_graph()
    else:
        main()
