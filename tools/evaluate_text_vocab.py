"""Development-only grouped challenger for larger word/character text vocabularies."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.pipeline import FeatureUnion

root = Path(__file__).resolve().parents[1]
nb = json.loads((root / 'notebooks/petfinder_fundraising_model.ipynb').read_text(encoding='utf-8'))
exec(''.join(nb['cells'][3]['source']), globals())
a_all = pd.read_csv(root / 'data/petfinder-adoption-prediction/train/train.csv')
dev, _ = next(GroupShuffleSplit(1, test_size=.15, random_state=20270228).split(a_all, groups=a_all.RescuerID))
a = a_all.iloc[dev].reset_index(drop=True)
y = (a.AdoptionSpeed >= 3).astype(int).to_numpy()
groups = a.RescuerID.astype(str).to_numpy()
params = dict(n_estimators=250, learning_rate=.03, num_leaves=12, min_child_samples=60,
              reg_alpha=2, reg_lambda=5, colsample_bytree=.7, subsample=.8,
              subsample_freq=1, cat_smooth=30, verbose=-1)
out = np.zeros(len(a))
fold_scores = []
for fold, (tr, va) in enumerate(GroupKFold(5).split(a, y, groups)):
    train, valid = a.iloc[tr], a.iloc[va]
    breeds = common_breeds(train)
    xtr, _ = build_adoption_features(train, breeds=breeds, text=False)
    xva, _ = build_adoption_features(valid, breeds=breeds, text=False)
    tree = lgb.LGBMClassifier(random_state=42 + fold, **params)
    tree.fit(xtr, y[tr], categorical_feature=CATEGORICAL_COLS)
    tree_logit_va = tree.predict(xva, raw_score=True)
    text = FeatureUnion([
        ('w', TfidfVectorizer(max_features=2500, ngram_range=(1, 2), sublinear_tf=True, token_pattern=TOKEN_PATTERN)),
        ('c', TfidfVectorizer(max_features=2500, analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True)),
    ])
    train_text = train.Description.fillna('').astype(str).map(normalize_text)
    valid_text = valid.Description.fillna('').astype(str).map(normalize_text)
    text_tr = text.fit_transform(train_text)
    text_va = text.transform(valid_text)
    head = LogisticRegression(C=.5, max_iter=1000).fit(text_tr, y[tr])
    out[va] = expit(tree_logit_va + .275 * head.decision_function(text_va))
    fold_scores.append((roc_auc_score(y[va], out[va]), brier_score_loss(y[va], out[va]), text_tr.shape[1]))
    print('fold', fold, 'auc', round(fold_scores[-1][0], 6), 'brier', round(fold_scores[-1][1], 6), 'features', fold_scores[-1][2])
print('all auc', round(roc_auc_score(y, out), 6), 'brier', round(brier_score_loss(y, out), 6))
print('fold mean auc', round(float(np.mean([x[0] for x in fold_scores])), 6), 'sd', round(float(np.std([x[0] for x in fold_scores])), 6))
print('fold mean brier', round(float(np.mean([x[1] for x in fold_scores])), 6))
