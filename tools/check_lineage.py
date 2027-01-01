"""Do the derived tables used by V6/V7 (and cleaned_v1) match the raw Kaggle tables and their recorded hashes?

Usage: python tools/check_lineage.py    (reads only)
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / 'data'
RAW = {'adoption_train': ('petfinder-adoption-prediction/train/train.csv', 'PetID'),
       'adoption_test': ('petfinder-adoption-prediction/test/test.csv', 'PetID'),
       'pawpularity_train': ('petfinder-pawpularity-score/train.csv', 'Id'),
       'pawpularity_test': ('petfinder-pawpularity-score/test.csv', 'Id')}
FOLDERS = ('processed/cleaned_v1', 'training_v2/real/tables')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((DATA / 'training_v2/real/source_manifest.json').read_text(encoding='utf-8'))
    report = {'recorded_hashes': {}, 'tables': {}}
    for name, want in manifest['sha256_clean_csvs'].items():
        report['recorded_hashes'][name] = {f: digest(DATA / f / name) == want for f in FOLDERS}
    for folder in FOLDERS:
        for name, (source, key) in RAW.items():
            raw = pd.read_csv(DATA / source).set_index(key)
            new = pd.read_csv(DATA / folder / f'{name}.csv').set_index(key)
            entry = dict(rows=[len(raw), len(new)], same_ids=set(raw.index) == set(new.index) and new.index.is_unique,
                         added_columns=sorted(set(new.columns) - set(raw.columns)),
                         dropped_columns=sorted(set(raw.columns) - set(new.columns)), changed={})
            if entry['same_ids']:
                new = new.loc[raw.index]
                for c in raw.columns.intersection(new.columns):
                    a, b = raw[c], new[c]
                    if not pd.api.types.is_numeric_dtype(a):
                        a, b = a.fillna('').astype(str), b.fillna('').astype(str)
                    differ = int((~((a == b) | (a.isna() & b.isna()))).sum())
                    if differ:
                        entry['changed'][c] = differ
            report['tables'][f'{folder}/{name}'] = entry
    print(json.dumps(report))
    (DATA / 'review/lineage_check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
