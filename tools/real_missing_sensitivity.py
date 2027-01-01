import pandas as pd,numpy as np,json
from catboost import CatBoostClassifier
from tools.v6_train import binary
from tools.real_data_gate import dest
from tools.all123_features import corrected_listing_features
from pathlib import Path
rows=pd.read_csv("data/processed/clean_v2/adoption_train.csv").set_index("PetID")
labels=pd.read_csv(dest/"adoption_targets.csv").set_index("PetID")
rows=rows.loc[labels.index]
rng=np.random.default_rng(20261230)
report={}
for frac in (0,.25,.5):
    tmp=rows.copy()
    tmp.loc[rng.random(len(tmp))<frac,["Description","Name"]]=""
    x=corrected_listing_features(tmp)
    p=np.full(len(x),np.nan)
    for f in range(1,5):
        model=CatBoostClassifier().load_model(str(Path("data/review/v7")/f"corrected_{f}.cbm"))
        m=labels.fold==f
        p[m]=model.predict_proba(x.loc[m,model.feature_names_])[:,1]
    report[str(frac)]=binary((labels.AdoptionSpeed>=3).to_numpy(int),p)
print(report)
(dest/"missing_text_sensitivity.json").write_text(json.dumps(report,indent=2))
