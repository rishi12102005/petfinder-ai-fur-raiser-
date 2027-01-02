"""Test only: does blending three model families improve the profile-and-text risk? Rules fixed before running.

  The shipped recipe (LightGBM), CatBoost and a small neural network (2 x 128, 5 seeds averaged) are fitted on the
  same features and rescuer folds, each with the same 0.275 x text logit, and their logits averaged with equal
  weight. No tuning or early stopping. Worth taking further only if ROC-AUC rises by at least 0.005 over the
  shipped recipe and the 95% rescuer interval of the rise is above zero. Nothing in app/ is read or written.

Usage: python tools/blend_risk.py
"""
import json

import lightgbm as lgb
import numpy as np
import torch
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion
from torch import nn

from photo_preprocess import shared_features
from verify_run import DATA, development_rows

F = shared_features()
RUN = DATA / 'review/blend_risk'
LGB = dict(n_estimators=250, learning_rate=0.03, num_leaves=12, min_child_samples=60, reg_alpha=2.0,
           reg_lambda=5.0, colsample_bytree=0.7, subsample=0.8, subsample_freq=1, cat_smooth=30, verbose=-1)
CATS = F['CATEGORICAL_COLS']
ONE_HOT = ['Type', 'Breed1', 'Breed2', 'State', 'Gender', 'Color1', 'Color2', 'Color3',
           'Vaccinated', 'Dewormed', 'Sterilized', 'Health']


def expit(z):
    return 1 / (1 + np.exp(-z))


def text_logit(tr, va, y):
    vec = FeatureUnion([
        ('w', TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True, token_pattern=F['TOKEN_PATTERN'])),
        ('c', TfidfVectorizer(max_features=2000, analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True)),
    ])
    words = lambda t: t.Description.fillna('').astype(str).map(F['normalize_text'])
    head = LogisticRegression(C=0.5, max_iter=1000).fit(vec.fit_transform(words(tr)), y)
    return head.decision_function(vec.transform(words(va)))


def network(A, y, B, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(A.shape[1], 128), nn.ReLU(), nn.Dropout(0.3),
                        nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1)).cuda()
    A, y, B = (torch.tensor(v, dtype=torch.float32).cuda() for v in (A, y, B))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    for _ in range(20):
        for batch in torch.randperm(len(A)).split(256):
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(net(A[batch])[:, 0], y[batch]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return net(B)[:, 0].cpu().numpy()


def fold_logits(tr, va, y, seed):
    breeds = F['common_breeds'](tr)
    A, B = (F['build_adoption_features'](t, breeds=breeds, text=False)[0] for t in (tr, va))
    trees = lgb.LGBMClassifier(random_state=seed, **LGB).fit(A, y, categorical_feature=CATS)
    out = {'LightGBM (shipped recipe)': trees.predict(B, raw_score=True)}

    Ac, Bc = (t.astype({c: int for c in CATS}) for t in (A, B))
    cat = CatBoostClassifier(iterations=1200, learning_rate=0.02, depth=6, l2_leaf_reg=5, random_seed=seed,
                             cat_features=CATS, verbose=False, thread_count=6).fit(Ac, y)
    out['CatBoost'] = cat.predict(Bc, prediction_type='RawFormulaVal')

    numbers = [c for c in A.columns if c not in ONE_HOT]
    mean, sd = A[numbers].mean(), A[numbers].std() + 1e-6
    levels = {c: np.unique(A[c]) for c in ONE_HOT}
    dense = lambda t: np.column_stack([((t[numbers] - mean) / sd).to_numpy()]
                                      + [(t[c].to_numpy()[:, None] == levels[c]).astype(float) for c in ONE_HOT])
    DA, DB = dense(A), dense(B)
    out['Neural network'] = np.mean([network(DA, y, DB, seed * 10 + k) for k in range(5)], axis=0)

    text = 0.275 * text_logit(tr, va, y)
    return {name: z + text for name, z in out.items()}


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    groups = rows.RescuerID.astype(str).to_numpy()
    results, saved = {}, {}
    for split in (42, 2026, 2027):
        folds = (GroupKFold(5) if split == 42 else GroupKFold(5, shuffle=True, random_state=split)).split(rows, y, groups)
        logits = {}
        for fold, (tr, va) in enumerate(folds):
            for name, z in fold_logits(rows.iloc[tr], rows.iloc[va], y[tr], split + fold).items():
                logits.setdefault(name, np.zeros(len(y)))[va] = z
            print(f'split {split} fold {fold} done', flush=True)
        logits['Blend of three'] = np.mean(list(logits.values()), axis=0)
        results[split] = {n: {'auc': float(roc_auc_score(y, expit(z))), 'brier': float(brier_score_loss(y, expit(z)))}
                          for n, z in logits.items()}
        saved[split] = logits
        print(json.dumps(results[split]), flush=True)

    _, g = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(42)
    base, blend = saved[42]['LightGBM (shipped recipe)'], saved[42]['Blend of three']
    gain = []
    for _ in range(1000):
        w = np.bincount(rng.integers(g.max() + 1, size=g.max() + 1), minlength=g.max() + 1)[g]
        gain.append(roc_auc_score(y, blend, sample_weight=w) - roc_auc_score(y, base, sample_weight=w))
    mean_gain = float(np.mean([r['Blend of three']['auc'] - r['LightGBM (shipped recipe)']['auc'] for r in results.values()]))
    interval = [float(v) for v in np.percentile(gain, [2.5, 97.5])]
    out = dict(splits=results, mean_gain=mean_gain, gain_95_split42=interval,
               worth_taking_further=bool(mean_gain >= 0.005 and interval[0] > 0))
    (RUN / 'result.json').write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ('mean_gain', 'gain_95_split42', 'worth_taking_further')}))


if __name__ == '__main__':
    main()
