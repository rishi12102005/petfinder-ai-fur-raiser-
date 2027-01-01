"""One ceiling test for the long-wait model, ignoring browser size (research only). Run once.

Fixed before the run:
  Inputs: the shipped profile recipe; multilingual-e5-base text vectors; mean DINOv2 and SigLIP2 vectors of
  every listing photo (tools/ceiling_embed.py). No sentiment or image-metadata files, no rescuer counts.
  Folds: 5 outer rescuer folds; 4 inner folds give the predictions that fit the blend weights.
  Arm "text": profile recipe + text head, compared with the shipped profile predictions.
  Arm "all": profile recipe + text head + image head + LightGBM on profile and 64 principal components of
  each vector, compared with the shipped profile + photo predictions.
  An arm passes only if ROC-AUC rises by at least 0.005 and the 97.5% interval (1,000 rescuer bootstraps)
  is above zero. If neither passes, accuracy tuning stops.

Development rows only. Writes data/review/ceiling/metrics.json.

Usage: python tools/ceiling_test.py
"""
import json

import numpy as np
import torch
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

from evaluate_risk_ensemble import (CATEGORICAL_COLS, LGB_PARAMS, TEXT_ALPHA, build_base_features, common_breeds,
                                    expit, fit_text_logit)
from verify_run import DATA, development_rows

OUT = DATA / 'review/ceiling'
TEXT_MODEL = 'intfloat/multilingual-e5-base'
REVISION = 'd128750597153bb5987e10b1c3493a34e5a4502a'
TEXT_C, IMAGE_C = 0.001, 0.0003


def text_vectors(rows):
    path = OUT / 'text_features.npz'
    if not path.exists():
        tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=REVISION)
        model = AutoModel.from_pretrained(TEXT_MODEL, revision=REVISION, use_safetensors=True).half().cuda().eval()
        texts = ('query: ' + rows.Description.fillna('').astype(str)).tolist()
        vectors = []
        with torch.inference_mode():
            for i in range(0, len(texts), 32):
                batch = tokenizer(texts[i:i + 32], padding=True, truncation=True, max_length=512,
                                  return_tensors='pt').to('cuda')
                hidden = model(**batch).last_hidden_state.float()
                mask = batch['attention_mask'].unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1)
                vectors.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
        np.savez(path, pet=rows.PetID.to_numpy(str), text=np.concatenate(vectors))
    saved = np.load(path)
    assert (saved['pet'] == rows.PetID.to_numpy(str)).all()
    return saved['text']


def linear(x, y, tr, va, c):
    scale = StandardScaler().fit(x[tr])
    head = LogisticRegression(C=c, max_iter=3000).fit(scale.transform(x[tr]), y[tr])
    return head.decision_function(scale.transform(x[va]))


def base_scores(rows, y, vectors, tr, va):
    """Four logit columns for rows va, fitted on rows tr only."""
    train, valid = rows.iloc[tr], rows.iloc[va]
    breeds = common_breeds(train)
    a, b = build_base_features(train, breeds), build_base_features(valid, breeds)
    model = LGBMClassifier(**LGB_PARAMS, n_jobs=4, random_state=42).fit(a, y[tr], categorical_feature=CATEGORICAL_COLS)
    profile = model.predict(b, raw_score=True) + TEXT_ALPHA * fit_text_logit(train, valid, y[tr])[1]
    text = linear(vectors['text'], y, tr, va, TEXT_C)
    image = linear(np.hstack([vectors['dino'], vectors['siglip']]), y, tr, va, IMAGE_C)
    a, b = a.copy(), b.copy()
    for name, x in vectors.items():
        pca = PCA(64, random_state=42).fit(x[tr])
        for k, (left, right) in enumerate(zip(pca.transform(x[tr]).T, pca.transform(x[va]).T)):
            a[f'{name}{k}'], b[f'{name}{k}'] = left, right
    wide = LGBMClassifier(**LGB_PARAMS, n_jobs=4, random_state=42).fit(a, y[tr], categorical_feature=CATEGORICAL_COLS)
    return np.column_stack([profile, text, image, wide.predict(b, raw_score=True)])


def main():
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    images = np.load(OUT / 'image_features.npz')
    assert (images['pet'] == rows.PetID.to_numpy(str)).all()
    vectors = {'text': text_vectors(rows), 'dino': images['dino'], 'siglip': images['siglip']}
    owners, groups = np.unique(rows.RescuerID, return_inverse=True)
    arms = {'text': [0, 1], 'all': [0, 1, 2, 3]}
    scores = {name: np.zeros(len(y)) for name in arms}
    alone = np.zeros((len(y), 4))

    for fold, (tr, va) in enumerate(GroupKFold(5).split(rows, y, groups)):
        inner = np.zeros((len(tr), 4))
        for itr, iva in GroupKFold(4).split(tr, y[tr], groups[tr]):
            inner[iva] = base_scores(rows, y, vectors, tr[itr], tr[iva])
        outer = base_scores(rows, y, vectors, tr, va)
        alone[va] = outer
        for name, columns in arms.items():
            blend = LogisticRegression(C=1.0, max_iter=1000).fit(inner[:, columns], y[tr])
            scores[name][va] = blend.predict_proba(outer[:, columns])[:, 1]
        print('fold', fold, 'done', flush=True)

    with np.load(DATA / 'review/student_run/risk_oof.npz') as saved:
        profile = saved['LightGBM + Text Blend']
    with np.load(DATA / 'review/student_run/photo_risk.npz') as saved:
        with_photo = saved['with_photo']
    baselines = {'text': profile, 'all': with_photo}
    rng = np.random.default_rng(1224)
    weights = [np.bincount(rng.integers(len(owners), size=len(owners)), minlength=len(owners))[groups]
               for _ in range(1000)]
    report = {'base_auc_alone': dict(zip(['profile', 'text', 'image', 'lgb_with_vectors'],
                                         (roc_auc_score(y, alone[:, k]) for k in range(4))))}
    dog = (rows.Type == 1).to_numpy(int)
    tr, va = next(GroupKFold(5).split(rows, dog, groups))
    report['sanity_dog_vs_cat_auc'] = {name: roc_auc_score(dog[va], linear(x, dog, tr, va, 0.01))
                                       for name, x in vectors.items()}
    for name, p in scores.items():
        base = baselines[name]
        draws = [roc_auc_score(y, p, sample_weight=w) - roc_auc_score(y, base, sample_weight=w) for w in weights]
        gain = roc_auc_score(y, p) - roc_auc_score(y, base)
        interval = np.quantile(draws, [0.0125, 0.9875]).tolist()
        report[name] = dict(auc=roc_auc_score(y, p), brier=brier_score_loss(y, p), baseline_auc=roc_auc_score(y, base),
                            gain=gain, interval_975=interval, passes=bool(gain >= 0.005 and interval[0] > 0))
    (OUT / 'metrics.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
