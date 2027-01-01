"""Local inference with the four saved fold models and cached encoders."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tools.day30_routes import inputs,score,out,np,pd,v9,joblib,json,threadpool_limits
from v9_predict import encode


def predict(row,photos,hazard=False,refit=False,calibrate=False):
    if calibrate and (hazard or not refit):
        raise ValueError("Calibration requires --refit and direct scoring")
    row=dict(row)
    row.setdefault("Name","")
    row.setdefault("Description","")
    unknown="PhotoAmt" not in row and not photos
    row.setdefault("PhotoAmt",len(photos))
    for key in v9.FIELDS:
        row[key]=float(row[key])
        if not np.isfinite(row[key]) or row[key]<0:
            raise ValueError(key)
    if row["Type"] not in (1,2) or row["Quantity"]<1:
        raise ValueError("Invalid species or quantity")
    profile=unknown or row["PhotoAmt"]!=len(photos)
    try:
        emb=encode(row["Description"],[] if profile else photos)
    except OSError:
        if profile:
            raise
        profile=True
        emb=encode(row["Description"],[])
    data=inputs(pd.DataFrame([row]),emb,profile)
    mode="profile" if profile else "gallery"
    files=[out/"refit"/f"{mode}.joblib"] if refit else [out/f"{mode}_{k}.joblib" for k in range(1,5)]
    values=[score(joblib.load(path),data,np.array([0]))[int(hazard)][0] for path in files]
    risk=float(np.mean(values))
    applied=calibrate and not profile
    if applied:
        from scipy.special import expit,logit
        params=json.loads((out/"refit/drift.json").read_text())["platt"]
        risk=float(expit(params["intercept"]+params["weights"][0]*logit(np.clip(risk,1e-6,1-1e-6))))
    return dict(route=mode,method="hazard" if hazard else "direct",calibrated=applied,risk_over_30_days=risk)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("listing",type=Path)
    parser.add_argument("photos",nargs="*",type=Path)
    parser.add_argument("--hazard",action="store_true")
    parser.add_argument("--refit",action="store_true")
    parser.add_argument("--calibrate",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(3):
        print(json.dumps(predict(json.loads(args.listing.read_text(encoding="utf-8-sig")),args.photos,args.hazard,args.refit,args.calibrate)))
