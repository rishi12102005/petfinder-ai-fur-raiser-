"""Precheck before distilling: can the large encoders beat the shipped photo term from the first photo alone?

A logistic head on the DINOv2 and SigLIP2 vectors is cross-fitted on rescuer folds, then joined to the profile
prediction as the notebook joins its photo term. Diagnostic only; nothing ships from this.

Usage: python tools/check_first_photo.py
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from ceiling_test import IMAGE_C, OUT, linear
from verify_run import DATA, development_rows

rows = development_rows()
y = (rows.AdoptionSpeed >= 3).to_numpy(int)
folds = list(GroupKFold(5).split(rows, y, rows.RescuerID))
with np.load(DATA / 'review/student_run/photo_risk.npz') as saved:
    profile, shipped = saved['profile'], saved['with_photo']
odds = np.log(profile / (1 - profile))
rng = np.random.default_rng(1224)
owners, groups = np.unique(rows.RescuerID, return_inverse=True)
weights = [np.bincount(rng.integers(len(owners), size=len(owners)), minlength=len(owners))[groups] for _ in range(1000)]
report = {'shipped': roc_auc_score(y, shipped)}
for name, file in (('first_photo', 'image_features_first.npz'), ('all_photos', 'image_features.npz')):
    f = np.load(OUT / file)
    assert (f['pet'] == rows.PetID.to_numpy(str)).all()
    x = np.hstack([f['dino'], f['siglip']])
    term, joined = np.zeros(len(y)), np.zeros(len(y))
    for tr, va in folds:
        term[va] = linear(x, y, tr, va, IMAGE_C)
    for tr, va in folds:
        stack = np.column_stack([odds, term])
        joined[va] = LogisticRegression(C=1e6).fit(stack[tr], y[tr]).predict_proba(stack[va])[:, 1]
    draws = [roc_auc_score(y, joined, sample_weight=w) - roc_auc_score(y, shipped, sample_weight=w) for w in weights]
    report[name] = dict(auc=roc_auc_score(y, joined), gain=roc_auc_score(y, joined) - report['shipped'],
                        interval_975=np.quantile(draws, [0.0125, 0.9875]).tolist())
print(json.dumps(report, indent=2))
