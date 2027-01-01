"""Does the clean copy change the shipped profile model? Same recipe, listings and folds; only the table differs.

Usage: python tools/compare_clean.py
"""
import contextlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / 'data/processed/clean_v2/adoption_train.csv'


def recipe():
    """The notebook's feature code and fit_blend, without running any training cell."""
    book = json.loads((ROOT / 'notebooks/petfinder_fundraising_model.ipynb').read_text(encoding='utf-8'))
    cells = [''.join(c['source']) for c in book['cells'] if c['cell_type'] == 'code']
    space = {}
    os.chdir(ROOT / 'notebooks')
    with contextlib.redirect_stdout(io.StringIO()):
        for text in ('KAGGLE_INPUT = ', 'def build_adoption_features'):
            exec(next(s for s in cells if text in s), space)
        blend = next(s for s in cells if 'def fit_blend(' in s)
        exec(blend[blend.index('LGB_PARAMS = '):blend.index("names = ['Constant'")], space)
    return space


def main():
    space = recipe()
    clean = pd.read_csv(CLEAN)
    clean = clean[clean.fold >= 0].reset_index(drop=True)
    raw = pd.read_csv(ROOT / 'data/petfinder-adoption-prediction/train/train.csv').set_index('PetID').loc[clean.PetID].reset_index()
    y = (raw.AdoptionSpeed >= 3).to_numpy(int)
    report = {}
    for split, folds in (('rescuer folds', list(GroupKFold(5).split(raw, y, raw.RescuerID))),
                         ('rescuer, photo and text folds', [(np.flatnonzero(clean.fold != k), np.flatnonzero(clean.fold == k)) for k in range(5)])):
        for name, table in (('raw', raw), ('clean', clean)):
            p = np.zeros(len(y))
            for k, (tr, va) in enumerate(folds):
                p[va] = space['expit'](space['fit_blend'](table.iloc[tr], y[tr], space['SEED'] + k)(table.iloc[va]))
            report[f'{split} | {name}'] = dict(auc=roc_auc_score(y, p), accuracy=float(((p >= .5) == y).mean()),
                                              brier=brier_score_loss(y, p), correct=int(((p >= .5) == y).sum()))
    print(pd.DataFrame(report).T.to_string())
    (ROOT / 'data/review/clean_v2_compare.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
