"""Stream private local parity inputs to Node without writing them to the package."""
import subprocess
import json
import hashlib
import shutil
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.special import expit
from sklearn.preprocessing import normalize
from tools.all123_candidate import OUT, MODELS, ROOT, D, development_rows, read, replay
from tools.all4_shelter_ablation import corrected_matrix


def records():
    z=np.load(D/"student_ns_caches.npz")
    fitted=np.load(OUT/"adoption_private.npz")
    rows=development_rows()
    np.testing.assert_array_equal(rows.PetID,fitted["pet"])
    columns=read(MODELS/"adoption_fusion_v4.json")["profile_names"][:19]+["Description","Name"]
    u,v=z["U_ad_p1"],z["U_ad_p13"]
    for i,row in enumerate(rows[columns].fillna("").to_dict("records")):
        item=dict(kind="adoption",row=row,expected=fitted["fitted"][i])
        if row["PhotoAmt"]:
            item.update(first=u[i].tolist(),pool=v[i].tolist(),cosine=float(z["gal_cos_12"][i]))
        yield item
    h=read(MODELS/"paw_distributional_head.json")["linear_2tta"]
    for first,vec in zip(z["U_paw_1s"][-1466:],normalize(z["U_paw_2t"][-1466:].astype(float))):
        yield dict(kind="photo",first=first.tolist(),v=vec.tolist(),expected=100*expit(vec@h["w"]+h["b"]))
    df=pd.read_parquet(ROOT/"track2_loso_shelter/unified_8_shelters.parquet")
    df=df.sample(640,random_state=30).reset_index(drop=True)
    x,names=corrected_matrix(df)
    model=read(MODELS/"shelter_survival_day0_14.json")
    for point in model["landmarks"].values():
        scores,_=replay(point["trees"],x,names)
        for i,p in enumerate(scores):
            row=df.iloc[i][["species","sex_group","intake_type","intake_cond"]].to_dict()
            row.update(zip(names[15:],x[i,15:].tolist()))
            yield dict(kind="shelter",row=dict(row,active=True),day=point["day"],expected=p)


def main():
    with subprocess.Popen(["node","tools/check_all123_runtime.mjs"],stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE,text=True,encoding="utf8") as proc:
        for row in records():
            proc.stdin.write(json.dumps(row,allow_nan=False)+"\n")
        proc.stdin.close()
        result=json.loads(proc.stdout.read())
        assert proc.wait()==0
    print(result)
    assert result["min"]<=.2 and result["max"]>=.8
    for key,n in [("adoption",12760),("photo",1466),("shelter",2560)]:
        assert result[key]["n"]==n and result[key]["max"]<1e-5, key
    (OUT/"parity.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    shutil.copy2(Path(__file__).with_name("all123_runtime.mjs"),MODELS/"all123_runtime.mjs")
    files={}
    for p in sorted(MODELS.rglob("*")):
        if p.is_file():
            with p.open("rb") as stream:
                files[p.relative_to(MODELS).as_posix()]=hashlib.file_digest(stream,"sha256").hexdigest()
    (OUT/"SHA256.json").write_text(json.dumps(files,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
