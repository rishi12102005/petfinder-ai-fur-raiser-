"""A new profile model: a small neural net on the listing fields and character n-grams. Rules fixed first.

  Fields as the shipped model builds them (categoricals one-hot, numbers standardised) plus 128 components of
  TF-IDF character 2-5 grams of name and description, all fitted on training rescuers only. Two hidden layers
  (256, 64) with dropout 0.3, targets "over 30 days" and, at half weight, the five adoption classes; 15
  epochs, no early stopping; the mean of 5 seeds. Five rescuer folds.
  It replaces LightGBM only if ROC-AUC is at least 0.005 above the shipped profile predictions on all 12,760
  development rows with the 97.5% interval (1,000 rescuer bootstraps) above zero.

Usage: python tools/screen_profile_net.py
"""
import json

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from evaluate_risk_ensemble import CATEGORICAL_COLS, build_base_features, common_breeds
from screen_encoders import OUT
from verify_run import DATA, development_rows

EPOCHS, SEEDS = 15, 5


def matrices(rows, tr, va):
    train, valid = rows.iloc[tr], rows.iloc[va]
    breeds = common_breeds(train)
    a, b = build_base_features(train, breeds), build_base_features(valid, breeds)
    numbers = [c for c in a.columns if c not in CATEGORICAL_COLS]
    hot = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(a[CATEGORICAL_COLS])
    scale = StandardScaler().fit(a[numbers])
    text = (rows.Name.fillna('') + ' | ' + rows.Description.fillna('')).to_numpy()
    grams = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=3, max_features=60000, sublinear_tf=True)
    sparse = grams.fit_transform(text[tr])
    svd = TruncatedSVD(128, random_state=0).fit(sparse)
    words = StandardScaler().fit(svd.transform(sparse))
    join = lambda frame, t: np.hstack([hot.transform(frame[CATEGORICAL_COLS]), scale.transform(frame[numbers]),
                                       words.transform(svd.transform(t))]).astype('float32')
    return join(a, sparse), join(b, grams.transform(text[va]))


def fit(x, long_wait, speed, valid, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1], 256), nn.GELU(), nn.Dropout(0.3),
                        nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.3), nn.Linear(64, 6)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    steps = len(x) // 128
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps * EPOCHS)
    x, long_wait, speed = torch.from_numpy(x).cuda(), torch.from_numpy(long_wait).cuda(), torch.from_numpy(speed).cuda()
    for _ in range(EPOCHS):
        order = torch.randperm(len(x), device='cuda')
        for k in range(steps):
            i = order[k * 128:(k + 1) * 128]
            out = net(x[i])
            loss = (nn.functional.binary_cross_entropy_with_logits(out[:, 0], long_wait[i])
                    + 0.5 * nn.functional.cross_entropy(out[:, 1:], speed[i]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.from_numpy(valid).cuda())[:, 0]).cpu().numpy()


def main():
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    speed = rows.AdoptionSpeed.to_numpy().astype('int64')
    new = np.zeros(len(y))
    for tr, va in GroupKFold(5).split(rows, y, rows.RescuerID):
        a, b = matrices(rows, tr, va)
        new[va] = np.mean([fit(a, y[tr].astype('float32'), speed[tr], b, s) for s in range(SEEDS)], axis=0)
    with np.load(DATA / 'review/student_run/photo_risk.npz') as saved:
        shipped = saved['profile']
    owners, groups = np.unique(rows.RescuerID, return_inverse=True)
    rng = np.random.default_rng(1224)
    draws = []
    for _ in range(1000):
        w = np.bincount(rng.integers(len(owners), size=len(owners)), minlength=len(owners))[groups]
        draws.append(roc_auc_score(y, new, sample_weight=w) - roc_auc_score(y, shipped, sample_weight=w))
    result = dict(shipped=roc_auc_score(y, shipped), auc=roc_auc_score(y, new),
                  interval_975=np.quantile(draws, [0.0125, 0.9875]).tolist())
    result['gain'] = result['auc'] - result['shipped']
    result['passes'] = bool(result['gain'] >= 0.005 and result['interval_975'][0] > 0)
    (OUT / 'profile_net.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
