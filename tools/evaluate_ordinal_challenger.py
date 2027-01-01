"""Development-only grouped test of ordinal target models."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss

root = Path(__file__).resolve().parents[1]
nb = json.loads((root / 'notebooks/petfinder_fundraising_model.ipynb').read_text(encoding='utf8'))
exec(''.join(nb['cells'][3]['source']), globals())
a = pd.read_csv(root / 'data/petfinder-adoption-prediction/train/train.csv')
dev, _ = next(GroupShuffleSplit(1, test_size=.15, random_state=20270228).split(a, groups=a.RescuerID))
a = a.iloc[dev].reset_index(drop=True)
y5 = a.AdoptionSpeed.to_numpy()
y = (y5 >= 3).astype(int)
folds = list(GroupKFold(5).split(a, y, a.RescuerID))
params = dict(n_estimators=250, learning_rate=.03, num_leaves=12, min_child_samples=60,
              reg_alpha=2, reg_lambda=5, colsample_bytree=.7, subsample=.8,
              subsample_freq=1, cat_smooth=30, verbose=-1)
for kind in ('multiclass', 'regression'):
    out = np.zeros(len(a))
    for tr, va in folds:
        breeds = common_breeds(a.iloc[tr])
        xtr, _ = build_adoption_features(a.iloc[tr], breeds=breeds, text=False)
        xva, _ = build_adoption_features(a.iloc[va], breeds=breeds, text=False)
        if kind == 'multiclass':
            m = lgb.LGBMClassifier(objective='multiclass', num_class=5, random_state=42, **params)
            m.fit(xtr, y5[tr], categorical_feature=CATEGORICAL_COLS)
            out[va] = m.predict_proba(xva)[:, 3:].sum(1)
        else:
            m = lgb.LGBMRegressor(objective='regression', random_state=42, **params)
            m.fit(xtr, y5[tr], categorical_feature=CATEGORICAL_COLS)
            out[va] = m.predict(xva)
    score = out if kind == 'multiclass' else (out - out.min()) / max(1e-9, out.max() - out.min())
    print(kind, 'AUC', round(roc_auc_score(y, score), 6), 'Brier', round(brier_score_loss(y, score), 6))
