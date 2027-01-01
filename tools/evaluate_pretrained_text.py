"""Grouped development screen of a licensed frozen multilingual text encoder.

This is research only. No held-out rescuer labels or deployment files are used.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
REVISION = 'e62509716f15c5fd03a6fd3156a4bc5e43f83f26'


def main():
    source = pd.read_csv(ROOT / 'data/petfinder-adoption-prediction/train/train.csv')
    dev, _ = next(GroupShuffleSplit(1, test_size=.15, random_state=20270228).split(source, groups=source.RescuerID))
    data = source.iloc[dev].reset_index(drop=True)
    y = (data.AdoptionSpeed >= 3).astype(int).to_numpy()
    groups = data.RescuerID.astype(str).to_numpy()
    reference = np.load(ROOT / 'data/review/full2/risk_oof.npz')['LightGBM + Text Blend']
    assert len(reference) == len(data)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    encoder = AutoModel.from_pretrained(MODEL, revision=REVISION).to(device).eval()
    features = []
    texts = data.Description.fillna('').astype(str).tolist()
    with torch.inference_mode():
        for start in range(0, len(texts), 64):
            batch = tokenizer(texts[start:start + 64], padding=True, truncation=True,
                              max_length=128, return_tensors='pt').to(device)
            with torch.autocast(device, enabled=device == 'cuda'):
                hidden = encoder(**batch).last_hidden_state.float()
            mask = batch['attention_mask'].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            features.append(pooled.cpu().numpy())
    X = np.concatenate(features)
    oof = np.empty(len(y))
    folds = list(GroupKFold(5).split(X, y, groups))
    for train, valid in folds:
        model = LogisticRegression(C=.1, max_iter=2000)
        model.fit(X[train], y[train])
        oof[valid] = model.predict_proba(X[valid])[:, 1]
    blend = expit(.8 * logit(np.clip(reference, 1e-5, 1 - 1e-5)) +
                  .2 * logit(np.clip(oof, 1e-5, 1 - 1e-5)))
    rng = np.random.default_rng(20261218)
    owners = np.unique(groups)
    draws = []
    for _ in range(1000):
        sampled = rng.choice(owners, len(owners), replace=True)
        counts = pd.Series(sampled).value_counts()
        weights = pd.Series(groups).map(counts).fillna(0).to_numpy()
        draws.append(roc_auc_score(y, blend, sample_weight=weights) -
                     roc_auc_score(y, reference, sample_weight=weights))
    result = {
        'model': MODEL, 'revision': REVISION, 'device': device,
        'reference_auc': roc_auc_score(y, reference), 'text_auc': roc_auc_score(y, oof),
        'blend_auc': roc_auc_score(y, blend),
        'blend_brier': brier_score_loss(y, blend),
        'auc_gain_interval_95': np.percentile(draws, [2.5, 97.5]).tolist(),
        'fold_auc_gains': [roc_auc_score(y[v], blend[v]) - roc_auc_score(y[v], reference[v]) for _, v in folds],
    }
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
