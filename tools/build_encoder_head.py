"""Write the app's optional larger photo check: the gated network in parts, its risk head and its notices.

The network file is copied byte for byte from data/review/encoders/pe.onnx (the one tools/gate_encoder.py
scored). The linear head is fitted on all development first photos, as in tools/screen_encoders.py; the two-input
head is fitted on out-of-fold photo terms. Also saves those predictions for tools/verify_run.py.

Usage: python tools/build_encoder_head.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import timm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from ceiling_test import linear
from screen_encoders import CS, OUT
from verify_run import APP, DATA, development_rows

GATED_SHA256 = '7c5212141ebab4f38f053938a0fa8655d507fe23dbc29f37c6885ce9ecba52ec'
TARGET = APP / 'models/encoder'
PART = 24 * 1024 * 1024  # the host's limit is 25 MiB a file


def choose_c(x, y, rescuers, index):
    score = {}
    for c in CS:
        oof = np.zeros(len(index))
        for a, b in GroupKFold(4).split(index, y[index], rescuers.iloc[index]):
            oof[b] = linear(x, y, index[a], index[b], c)
        score[c] = roc_auc_score(y[index], oof)
    return max(score, key=score.get)


def main():
    raise SystemExit('Replaced: the notebook now writes app/models/encoder itself.')
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    x = np.load(OUT / 'pe_browser.npy')
    has = rows.PhotoAmt.to_numpy() > 0
    term = np.zeros(len(y))
    folds = list(GroupKFold(5).split(rows, y, rows.RescuerID))
    for tr, va in folds:
        tr = tr[has[tr]]
        c = choose_c(x, y, rows.RescuerID, tr)
        both = linear(x, y, tr, np.concatenate([va[has[va]], tr]), c)
        term[va[has[va]]] = both[:has[va].sum()] - both[has[va].sum():].mean()
    low, high = np.percentile(term[term != 0], [1, 99])
    with np.load(DATA / 'review/student_run/photo_risk.npz') as saved:
        profile = saved['profile']
    stack = np.column_stack([np.log(profile / (1 - profile)), np.clip(term, low, high)])
    joined = np.zeros(len(y))
    for tr, va in folds:
        joined[va] = LogisticRegression(C=1e6).fit(stack[tr], y[tr]).predict_proba(stack[va])[:, 1]
    joined[~has] = profile[~has]
    final = LogisticRegression(C=1e6).fit(stack, y)

    index = np.flatnonzero(has)
    scale = StandardScaler().fit(x[index])
    head = LogisticRegression(C=choose_c(x, y, rows.RescuerID, index), max_iter=3000)
    head.fit(scale.transform(x[index]), y[index])
    weights = head.coef_[0] / scale.scale_
    bias = head.intercept_[0] - float(weights @ scale.mean_)
    bias -= float((x[index] @ weights + bias).mean())  # centre on the training photos

    data = (OUT / 'pe.onnx').read_bytes()
    assert hashlib.sha256(data).hexdigest() == GATED_SHA256, 'not the file that passed the gate'
    TARGET.mkdir(parents=True, exist_ok=True)
    parts = []
    for i in range(0, len(data), PART):
        parts.append(f'pe-{i // PART}.bin')
        (TARGET / parts[-1]).write_bytes(data[i:i + PART])
    meta = dict(parts=parts, bytes=len(data), sha256=GATED_SHA256, size=224, preprocess=json.loads(
        (APP / 'models/photo_model.json').read_text(encoding='utf-8'))['preprocess'],
        weights=[float(f'{w:.8g}') for w in weights], bias=bias, low=low, high=high,
        risk_head=dict(intercept=final.intercept_[0], coef_profile=final.coef_[0][0], coef_photo=final.coef_[0][1]))
    (TARGET / 'head.json').write_text(json.dumps(meta, default=float), encoding='utf-8', newline='\n')
    licence = next(Path(timm.__file__).parents[1].glob('timm-*.dist-info/**/LICENSE')).read_text(encoding='utf-8')
    assert 'Apache License' in licence
    (TARGET / 'LICENSE.txt').write_text(licence, encoding='utf-8', newline='\n')
    (TARGET / 'NOTICE.txt').write_text(
        'The files pe-*.bin hold PE-Core-B16-224 by Meta (Perception Encoder), Apache License 2.0, from\n'
        'https://huggingface.co/timm/PE-Core-B-16 revision 0038414f37721c5eafc1a5e0da802d291c909de3.\n'
        'Changes: image side only, converted to ONNX, weights stored in 8 and 16 bits, split into parts.\n'
        'head.json was fitted by this project on PetFinder.my competition data.\n', encoding='utf-8', newline='\n')
    np.savez(OUT / 'photo_risk.npz', profile=profile, with_photo=joined)
    print(json.dumps(dict(parts=len(parts), auc=roc_auc_score(y, joined), low=low, high=high,
                          brier=float(np.mean((joined - y) ** 2))), default=float))


if __name__ == '__main__':
    main()
