"""Build private training views, excluding holdouts, duplicate leakage and audit-only fields."""
import json, hashlib
from pathlib import Path
import pandas as pd
import numpy as np

data=Path("data")
src=data/"processed/clean_v2"
dest=data/"review/real_audit_dec30"


def check(path,expected):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError(str(path))


def run():
    manifest=json.loads((src/"manifest.json").read_text())
    for key,base in [("sources",data),("files",src)]:
        for name,sha in manifest[key].items():
            check(base/name,sha)
    for file in ("animals.csv","metadata.json"):
        check(dest/file,json.loads((dest/(file+".source.json")).read_text())["sha256"])
    external=pd.read_csv(dest/"animals.csv",low_memory=False)
    public=external[["id","intake_date","intake_reason","breed","color","sex"]].copy()
    public["intake_date"]=pd.to_datetime(public.intake_date,errors="raise",format="mixed")
    public=public.drop_duplicates().dropna(subset=["id","intake_date"])
    for col in ["intake_reason","breed","color","sex"]:
        public[col]=public[col].str.normalize("NFC").str.strip().str.upper().replace("",pd.NA)
    public.to_csv(dest/"quarantined_intakes.csv",index=False)
    a=pd.read_csv(src/"adoption_train.csv",dtype={"PetID":str})
    img=pd.read_csv(data/"training_v2/real/image_manifest.csv",dtype={"record_id":str})
    keep=pd.read_csv(data/"review/v6_sources/selection.csv",dtype={"id":str})
    folds=keep[keep.kept].set_index("id").fold
    a=a.set_index("PetID")
    if not a.index.is_unique or not folds.index.is_unique or a.loc[folds.index].locked_holdout.any():
        raise ValueError("Holdout or identity failure")
    own=img.dataset.eq("adoption")&img.split.eq("train")
    fold=img.record_id.map(folds).where(own,-1).fillna(-1)
    shared=fold.groupby(img.sha256).transform("nunique")>1
    rows=a.loc[folds.index].copy()
    rows.index.name="PetID"
    text=a.Description.fillna("").str.casefold().str.replace(r"\s+"," ",regex=True).str.strip()
    mixed=folds.reindex(a.index,fill_value=-1).groupby(text).transform("nunique").gt(1)&text.str.len().ge(40)
    flags=pd.DataFrame(index=rows.index)
    flags["text_overlap"]=mixed.loc[rows.index]
    flags["photo_overlap"]=rows.index.isin(img.loc[own&shared,"record_id"])
    flags["invalid_breed"]=rows.breed_species_mismatch|rows.breed_unknown
    flags["component_split"]=folds.groupby(rows.component).transform("nunique").gt(1)
    flags["excluded"]=flags.any(axis=1)
    flags.to_csv(dest/"adoption_exclusions.csv")
    rows=rows.loc[~flags.excluded].copy()
    rows["fold"]=folds.loc[rows.index]
    for field in ("RescuerID","component"):
        if rows.groupby(field).fold.nunique().max()!=1:
            raise ValueError(field)
    if not rows.AdoptionSpeed.isin(range(5)).all():
        raise ValueError("invalid target")
    rows[["fold","component","RescuerID","AdoptionSpeed"]].to_csv(dest/"adoption_targets.csv")
    cols="Type Age Breed1 Breed2 Gender Color1 Color2 Color3 MaturitySize FurLength Vaccinated Dewormed Sterilized Health Quantity Fee State VideoAmt PhotoAmt name_missing description_missing".split()
    rows[cols].to_csv(dest/"adoption_numeric.csv")
    paw=pd.read_csv(src/"pawpularity_train.csv").set_index("Id")
    split=pd.read_csv(data/"review/v6_sources/paw_selection.csv").set_index("id")
    paw=paw.loc[split.index[split.kept]].copy()
    if paw.shared_with_adoption.any() or not paw.Pawpularity.between(1,100).all():
        raise ValueError("Photo overlap or invalid target")
    paw["split"]=split.loc[paw.index,"split"]
    paw.drop(columns="shared_with_adoption").to_csv(dest/"photo_table.csv")
    report=dict(exclusions=flags.sum().to_dict(),retained=len(rows),folds=rows.fold.value_counts().to_dict(),
                paw=paw.split.value_counts().to_dict(),bloomington=len(public),movement_types=int(external.movement_type.count()),
                input_rows=len(folds),locked=int(a.locked_holdout.sum()))
    report["sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.iterdir() if p.name not in {"audit.json","missing_text_sensitivity.json"}}
    (dest/"audit.json").write_text(json.dumps(report,indent=2))
    print({k:v for k,v in report.items() if k!="sha256"})

if __name__=="__main__":
    run()
