"""Count exact cross-fold image reuse in the photo-risk development evaluation."""
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
import json

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]


def main():
    all_rows = pd.read_csv(ROOT / 'data/petfinder-adoption-prediction/train/train.csv')
    dev, _ = next(GroupShuffleSplit(1, test_size=.15, random_state=20270228)
                  .split(all_rows, groups=all_rows.RescuerID))
    rows = all_rows.iloc[dev].reset_index(drop=True)
    pet_row = dict(zip(rows.PetID, range(len(rows))))
    images = ROOT / 'data/petfinder-adoption-prediction/train_images'
    digest_rows = defaultdict(set)
    first = {}
    for path in images.glob('*.jpg'):
        pet, number = path.stem.rsplit('-', 1)
        if pet not in pet_row:
            continue
        with path.open('rb') as stream:
            digest = file_digest(stream, 'sha256').digest()
        row = pet_row[pet]
        digest_rows[digest].add(row)
        if number == '1':
            first[row] = digest
    y = (rows.AdoptionSpeed >= 3).astype(int)
    output = []
    excluded = set()
    for fold, (tr, va) in enumerate(GroupKFold(5).split(rows, y, rows.RescuerID)):
        train = set(tr)
        affected = [row for row in va if row in first and digest_rows[first[row]] & train]
        excluded.update(affected)
        output.append({'fold': fold, 'validation_first_photos': sum(row in first for row in va),
                       'first_photos_exactly_seen_in_other_rescuers_training': len(affected)})
    scores = np.load(ROOT / 'data/review/full2/photo_risk.npz')
    kept = np.array([row not in excluded for row in range(len(rows))])
    print(json.dumps({'folds': output, 'affected_total': len(excluded),
                      'photo_auc_gain_all': roc_auc_score(y, scores['with_photo']) - roc_auc_score(y, scores['profile']),
                      'photo_auc_gain_without_exact_cross_rescuer_copies':
                          roc_auc_score(y[kept], scores['with_photo'][kept]) - roc_auc_score(y[kept], scores['profile'][kept])}, indent=2))


if __name__ == '__main__':
    main()
