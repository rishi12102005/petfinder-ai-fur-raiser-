"""Offline ablation of the archived shelter encoding. Never replace archive files."""
import json
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
from tools.audit_all4 import ROOT, ARCHIVE, read, encode_browser_matrix


def main():
    df = pd.read_parquet(ROOT/"track2_loso_shelter/unified_8_shelters.parquet")
    years = read(ARCHIVE/"offline_teachers/lever1_survival_report.json")["test_years"]
    df = df[df.shelter.isin(years)].reset_index(drop=True)
    boundary = df.shelter.map(years).to_numpy()
    test = df.year.to_numpy() == boundary
    dates = pd.to_datetime(df.intake_date)
    mature = (dates + pd.Timedelta(days=30)).dt.year.to_numpy() < boundary
    x, names = encode_browser_matrix(df)
    assert not x[:, :15].any()
    return run(df, test, mature, x)


def corrected_matrix(df):
    corrected = df.copy()
    corrected["species"] = df.species.str.title()
    corrected["sex_group"] = df.sex_group.map({
        "intact_male":"Male", "neutered_male":"Male", "male_unk":"Male",
        "intact_female":"Female", "spayed_female":"Female", "female_unk":"Female"})
    corrected["intake_type"] = df.intake_type.str.replace("_"," ").str.title()
    corrected["intake_cond"] = df.intake_cond.str.title()
    fixed, cols = encode_browser_matrix(corrected)
    names = list(cols)
    # Preserve distinct combined codes instead of inferring an unobserved subtype.
    for col, raw, value in [("intake_type_Confiscate","intake_type","confiscate_assist"),
                            ("intake_cond_Nursing","intake_cond","neonatal"),
                            ("intake_cond_Feral","intake_cond","behavior_feral")]:
        fixed[:,names.index(col)] = df[raw].eq(value)
        names[names.index(col)] = raw+"_"+value
    assert np.all(fixed[:,:2].sum(1)==1)
    return fixed, names


def run(df, test, mature, x):
    fixed, _ = corrected_matrix(df)
    output = {}
    y = df.not_adopted_30d.to_numpy()
    for day in [0,3,7,14]:
        active = df.days.to_numpy() >= day
        va = active & test
        for label, matrix, train in [("original",x,~test),("corrected",fixed,~test),
                                     ("corrected_mature",fixed,mature)]:
            tr = active & train
            assert not (tr & va).any()
            model = LGBMClassifier(n_estimators=85, learning_rate=.06, num_leaves=15,
                min_child_samples=100, subsample=.8, subsample_freq=1, colsample_bytree=.85,
                random_state=42+day, n_jobs=4, verbose=-1)
            model.fit(matrix[tr], y[tr])
            p = model.predict_proba(matrix[va])[:,1]
            sites = df.shelter.to_numpy()[va]
            by_site = {site: roc_auc_score(y[va][sites==site], p[sites==site]) for site in years}
            result = dict(n=int(va.sum()), train=int(tr.sum()), auc=roc_auc_score(y[va], p),
                          accuracy=float(np.mean((p>=.5)==y[va])), brier=brier_score_loss(y[va],p),
                          by_site=by_site)
            output[f"{day}_{label}"] = result
            print(day, label, *(round(result[k],5) for k in ("auc","accuracy","brier")),
                  round(by_site["Dallas Animal Services (TX)"],5),flush=True)
    (ROOT/"all4_breakthrough/encoding_audit.json").write_text(json.dumps(output,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
