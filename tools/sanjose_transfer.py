"""Download and audit official San Jose shelter records, then run a temporal transfer baseline."""
from pathlib import Path
from datetime import datetime,timezone
import requests,hashlib,json
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss


dest=Path("data/review/sanjose_transfer")
dest.mkdir(exist_ok=True)
FILES={
"fy21_22":"01a2587e-5d1a-735d-8183-2a87281c6347",
"fy22_23":"01a2587e-5d11-7057-838a-79b04a5e93db",
"fy23_24":"01a2587e-5d08-705e-a3d7-3d684cbcb580",
"fy24_25":"01a2587e-5d00-752e-8eb2-5db60bb59807",
"fy25_26":"01a2587e-5cfb-763d-bb1a-1c36d22b88ab",
"fy26_27":"01a2587e-5cf6-7408-88b8-19f6102f6382"}

def download():
    items=[]
    for name,rid in FILES.items():
        url=f"https://data.sanjoseca.gov/api/public/catalog/resources/{rid}/download"
        r=requests.get(url,timeout=45)
        r.raise_for_status()
        if "text/csv" not in r.headers.get("Content-Type",""):
            raise ValueError("not CSV")
        p=dest/(name+".csv");p.write_bytes(r.content)
        z=pd.read_csv(p)
        items.append(dict(file=p.name,url=url,bytes=len(r.content),sha256=hashlib.sha256(r.content).hexdigest(),
                          rows=len(z),columns=list(z.columns)))
    (dest/"source.json").write_text(json.dumps(dict(source="City of San Jose open data",license="CC0",
        downloaded=datetime.now(timezone.utc).isoformat(),files=items),indent=2))
    return items

def train():
    manifest=json.loads((dest/"source.json").read_text())
    frames=[]
    for item in manifest["files"]:
        path=dest/item["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item["sha256"]:
            raise ValueError("Cached source changed")
        frames.append(pd.read_csv(path,low_memory=False))
    if {i["file"] for i in manifest["files"]}!={k+".csv" for k in FILES}:
        raise ValueError("Missing fiscal year")
    df=pd.concat(frames,ignore_index=True)
    audit={"raw":len(df)}
    for col in ("IntakeDate","OutcomeDate","DOB"):
        when=pd.to_datetime(df[col],format="mixed",errors="coerce",utc=True)
        audit[col+"_missing"]=int(when.isna().sum())
        if col!="DOB" and (when.isna() & df[col].notna()).any():
            raise ValueError("Malformed "+col)
        df[col]=when.dt.normalize()
    df=df[df.AnimalType.isin(["DOG","PUPPY","CAT","KITTEN"])].dropna(subset=["AnimalID","IntakeDate"]).copy()
    key=["AnimalID","IntakeDate"]
    audit["duplicate_key_rows"]=int(df.duplicated(key,keep=False).sum())
    df=df.drop_duplicates(key,keep=False).copy()
    end=df.OutcomeDate.max()
    maturity=df.IntakeDate+pd.Timedelta(days=30)
    known=df.OutcomeDate.ge(df.IntakeDate)&df.OutcomeType.notna()
    audit["unknown_or_invalid"]=int((~known).sum())
    df=df[known & (maturity<=end)].copy()
    df["adopt30"]=(df.OutcomeType.eq("ADOPTION") & (df.OutcomeDate<=maturity.loc[df.index])).astype(int)
    df["age_days"]=(df.IntakeDate-df.DOB).dt.days
    df["age_days"]=df.age_days.where(df.age_days.between(0,365*30),-1)
    df["month"]=df.IntakeDate.dt.month
    cats=["AnimalType","PrimaryColor","SecondaryColor","PrimaryBreed","IntakeCondition","IntakeType","IntakeSubtype","IntakeReason","Jurisdiction"]
    df[cats]=df[cats].fillna("Unknown").astype(str)
    features=cats+["age_days","month"]
    results={}
    for year in (2023,2024,2025):
        start=pd.Timestamp(year,1,1,tz="UTC")
        tr=df[df.IntakeDate+pd.Timedelta(days=30)<start]
        te=df[(df.IntakeDate.dt.year==year)&~df.AnimalID.isin(tr.AnimalID)]
        if min(tr.adopt30.nunique(),te.adopt30.nunique())<2:
            raise ValueError(f"Insufficient outcomes in {year}")
        model=CatBoostClassifier(iterations=200,depth=6,learning_rate=.05,verbose=False,
            allow_writing_files=False,thread_count=3,random_seed=19,cat_features=cats)
        model.fit(tr[features],tr.adopt30)
        p=model.predict_proba(te[features])[:,1]
        model.save_model(str(dest/f"adopt30_{year}.cbm"))
        y=te.adopt30.to_numpy()
        results[year]=dict(train=len(tr),test=len(te),rate=y.mean(),auc=roc_auc_score(y,p),
            ap=average_precision_score(y,p),brier=brier_score_loss(y,p),accuracy=np.mean((p>=.5)==y),
            precision=y[p>=.5].mean(),recall=np.mean(p[y==1]>=.5))
    report=dict(target="Recorded adoption within 30 days of intake among resolved stays",audit=audit,
                features=features,periods=results)
    (dest/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    return report


if __name__=="__main__":
    if not (dest/"source.json").exists():
        download()
    print(train())
