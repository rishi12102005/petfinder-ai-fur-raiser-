"""Label audit and one combined cleaning arm for the profile risk model. Development rows only.

Rules, fixed before any score was computed:
  1. Training rows with the same profile, description and photo bytes share one unit of weight.
     Different outcomes among them are kept: littermates can be adopted at different times.
  2. An age above 240 months and an unknown first breed (0) are treated as missing.
  3. Folds keep together rescuers who share a photo, or a description of 200 characters or more.
No row is dropped or relabelled, and every development row is scored. The control is retrained on the same
folds. The cleaned arm passes only if ROC-AUC rises by at least 0.005 and the 97.5% interval (1,000
bootstraps over linked rescuer groups) is above zero. Writes data/review/label_audit/.

Usage: python tools/screen_cleaning.py
"""
import hashlib
import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion

from evaluate_risk_ensemble import (CATEGORICAL_COLS, LGB_PARAMS, TEXT_ALPHA, TOKEN_PATTERN, build_base_features,
                                    common_breeds, expit)
from verify_run import DATA, development_rows

OUT = DATA / 'review/label_audit'
PHOTOS = DATA / 'petfinder-adoption-prediction/train_images'


def photo_hashes(rows):
    return [tuple(sorted(hashlib.md5((PHOTOS / f'{pet}-{k}.jpg').read_bytes()).hexdigest()
                         for k in range(1, int(n) + 1))) for pet, n in zip(rows.PetID, rows.PhotoAmt)]


def linked_groups(rescuers, keys_per_row):
    """Union rescuers that share any key."""
    parent = {r: r for r in rescuers}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first = {}
    for rescuer, keys in zip(rescuers, keys_per_row):
        for key in keys:
            parent[find(rescuer)] = find(first.setdefault(key, rescuer))
    return np.unique([find(r) for r in rescuers], return_inverse=True)[1]


def fit_predict(train, valid, y, weight, seed):
    breeds = common_breeds(train)
    model = LGBMClassifier(**LGB_PARAMS, n_jobs=4, random_state=seed)
    model.fit(build_base_features(train, breeds), y, sample_weight=weight, categorical_feature=CATEGORICAL_COLS)
    vectors = FeatureUnion([
        ('w', TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True, token_pattern=TOKEN_PATTERN)),
        ('c', TfidfVectorizer(max_features=2000, analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True)),
    ])
    stories = [r.Description.fillna('').str.replace('\r\n', '\n', regex=False) for r in (train, valid)]
    head = LogisticRegression(C=0.5, max_iter=1000).fit(vectors.fit_transform(stories[0]), y, sample_weight=weight)
    raw = model.predict(build_base_features(valid, breeds), raw_score=True)
    return expit(raw + TEXT_ALPHA * head.decision_function(vectors.transform(stories[1])))


def main():
    OUT.mkdir(exist_ok=True)
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    story = rows.Description.fillna('').str.lower().str.split().str.join(' ')
    hashes = photo_hashes(rows)
    profile = rows.drop(columns=['PetID', 'RescuerID', 'AdoptionSpeed', 'Description']).apply(lambda r: '|'.join(map(str, r)), axis=1)
    same = pd.Series(list(zip(profile, story, hashes)))
    weight = 1 / same.map(same.value_counts()).to_numpy()
    keys = [[*h, *([s] if len(s) >= 200 else [])] for h, s in zip(hashes, story)]
    groups = linked_groups(rows.RescuerID.tolist(), keys)

    repeated = rows.assign(story=story)[story.ne('') & story.duplicated(keep=False)].groupby('story')
    audit = dict(rows=len(rows), rescuers=int(rows.RescuerID.nunique()), linked_groups=int(groups.max() + 1),
                 largest_group_rows=int(np.bincount(groups).max()), repeated_descriptions=repeated.ngroups,
                 rows_with_repeated_description=int(sum(len(g) for _, g in repeated)),
                 descriptions_across_rescuers=int(sum(g.RescuerID.nunique() > 1 for _, g in repeated)),
                 descriptions_with_mixed_outcomes=int(sum(g.AdoptionSpeed.nunique() > 1 for _, g in repeated)),
                 fully_identical_rows=int((weight < 1).sum()), age_over_240=int((rows.Age > 240).sum()),
                 unknown_first_breed=int((rows.Breed1 == 0).sum()), no_photo=int((rows.PhotoAmt == 0).sum()))
    print(json.dumps(audit, indent=2), flush=True)

    cleaned = rows.copy()
    cleaned[['Age', 'Breed1']] = cleaned[['Age', 'Breed1']].astype(float)
    cleaned.loc[cleaned.Age > 240, 'Age'] = np.nan
    cleaned.loc[cleaned.Breed1 == 0, 'Breed1'] = np.nan
    scores = {name: np.zeros(len(y)) for name in ('control', 'cleaned')}
    for fold, (tr, va) in enumerate(GroupKFold(5).split(rows, y, groups)):
        for name, table, w in (('control', rows, np.ones(len(y))), ('cleaned', cleaned, weight)):
            scores[name][va] = fit_predict(table.iloc[tr], table.iloc[va], y[tr], w[tr], 42 + fold)

    rng = np.random.default_rng(1224)
    draws = []
    for _ in range(1000):
        w = np.bincount(rng.integers(groups.max() + 1, size=groups.max() + 1), minlength=groups.max() + 1)[groups]
        draws.append(roc_auc_score(y, scores['cleaned'], sample_weight=w) - roc_auc_score(y, scores['control'], sample_weight=w))
    result = dict(audit=audit, **{k: dict(auc=roc_auc_score(y, p), brier=brier_score_loss(y, p)) for k, p in scores.items()},
                  gain=roc_auc_score(y, scores['cleaned']) - roc_auc_score(y, scores['control']),
                  interval_975=np.quantile(draws, [0.0125, 0.9875]).tolist())
    result['passes'] = bool(result['gain'] >= 0.005 and result['interval_975'][0] > 0)
    (OUT / 'metrics.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'audit'}, indent=2))


if __name__ == '__main__':
    main()
