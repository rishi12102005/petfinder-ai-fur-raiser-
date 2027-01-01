"""Build the versioned clean copy of the competition tables. Raw files are only read.

Usage: python tools/build_clean_v2.py
Writes data/processed/clean_v2/ (private): adoption_train.csv, pawpularity_train.csv, changes.csv,
quarantine.csv and manifest.json. Labels are never changed and no row is dropped. The locked rescuer
holdout is marked, gets fold -1, and its outcomes are not used for any flag.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import unicodedata

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_slate_survival import build_connected_components
from verify_run import DATA, development_rows

ADOPTION = DATA / 'petfinder-adoption-prediction'
PAW = DATA / 'petfinder-pawpularity-score'
DEST = DATA / 'processed/clean_v2'
MIN_TEXT = 40


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean_text(value):
    """NFC text with every run of white space made one space. Missing becomes an empty string."""
    return '' if pd.isna(value) else ' '.join(unicodedata.normalize('NFC', str(value)).split())


def clean_adoption(raw, breed_type):
    """Return the cleaned table and one change record per altered or flagged value."""
    df, changes = raw.copy(), []

    def note(mask, column, action, reason):
        for pet in raw.PetID[mask]:
            changes.append((pet, column, action, reason))

    repeated = (raw.Breed2 == raw.Breed1) & (raw.Breed1 > 0)
    df.loc[repeated, 'Breed2'] = 0
    note(repeated, 'Breed2', 'set to 0', 'second breed repeats the first')
    for column in ('Name', 'Description'):
        df[f'{column.lower()}_missing'] = raw[column].isna()
        note(raw[column].isna(), column, 'empty string', 'missing')
        df[column] = raw[column].map(clean_text)
    df['breed_unknown'] = raw.Breed1 == 0
    note(df.breed_unknown, 'Breed1', 'flag', 'no first breed')
    species = [raw[c].map(breed_type) for c in ('Breed1', 'Breed2')]
    df['breed_species_mismatch'] = False
    for column, kind in zip(('Breed1', 'Breed2'), species):
        wrong = kind.notna() & (kind != raw.Type)
        df['breed_species_mismatch'] |= wrong
        note(wrong, column, 'flag', 'breed belongs to the other species')
    return df, changes


def conflicting_text(df):
    """Mark development listings whose long description also appears with the other 30-day outcome."""
    text = df.Description.str.casefold()
    use = (text.str.len() >= MIN_TEXT) & ~df.locked_holdout
    outcomes = (df.AdoptionSpeed[use] >= 3).groupby(text[use]).transform('nunique')
    return (outcomes > 1).reindex(df.index, fill_value=False)


def image_hashes(folder):
    paths = sorted(folder.glob('*.jpg'))
    with ThreadPoolExecutor(8) as pool:
        return dict(zip((p.stem for p in paths), pool.map(file_hash, paths)))


def main():
    raw = pd.read_csv(ADOPTION / 'train/train.csv')
    paw = pd.read_csv(PAW / 'train.csv')
    labels = pd.read_csv(ADOPTION / 'PetFinder-BreedLabels.csv')
    df, changes = clean_adoption(raw, dict(zip(labels.BreedID, labels.Type)))

    dev = development_rows()
    df['locked_holdout'] = ~df.PetID.isin(dev.PetID)
    df['text_outcome_conflict'] = conflicting_text(df)
    changes += [(p, 'AdoptionSpeed', 'flag', 'same long text, other 30-day outcome') for p in df.PetID[df.text_outcome_conflict]]

    component, folds, stats = build_connected_components(dev)
    df['component'] = df.PetID.map(dict(zip(dev.PetID, component))).fillna(-1).astype(int)
    df['fold'] = df.PetID.map(dict(zip(dev.PetID, folds))).fillna(-1).astype(int)

    groups = {name: image_hashes(folder) for name, folder in (
        ('adoption_train', ADOPTION / 'train_images'), ('adoption_test', ADOPTION / 'test_images'),
        ('pawpularity_train', PAW / 'train'), ('pawpularity_test', PAW / 'test'))}
    where = defaultdict(list)
    for name, items in groups.items():
        for stem, h in items.items():
            where[h].append((name, stem))
    quarantine = [(name, stem, h, ' '.join(sorted({n for n, _ in found} - {name})))
                  for h, found in where.items() if len({n.split('_')[0] for n, _ in found}) > 1 for name, stem in found]
    quarantine = pd.DataFrame(quarantine, columns=['dataset', 'image', 'sha256', 'also_in'])
    paw['shared_with_adoption'] = paw.Id.isin(quarantine.image[quarantine.dataset == 'pawpularity_train'])
    shared = quarantine.image[quarantine.dataset == 'adoption_train'].str.rsplit('-', n=1).str[0]
    df['photo_in_pawpularity'] = df.PetID.isin(shared)
    dev_ids = set(dev.PetID)
    dev_images = {h for s, h in groups['adoption_train'].items() if s.rsplit('-', 1)[0] in dev_ids}
    locked_ids = set(df.PetID[df.locked_holdout])
    crossing = sorted({s.rsplit('-', 1)[0] for s, h in groups['adoption_train'].items()
                       if s.rsplit('-', 1)[0] in locked_ids and h in dev_images})

    # Labels, identity and row order must survive.
    for column in ('PetID', 'RescuerID', 'AdoptionSpeed'):
        assert df[column].equals(raw[column]), column
    assert (df[df.fold >= 0].groupby('component').fold.nunique() == 1).all()

    DEST.mkdir(parents=True, exist_ok=True)
    df.to_csv(DEST / 'adoption_train.csv', index=False)
    paw.to_csv(DEST / 'pawpularity_train.csv', index=False)
    changes = pd.DataFrame(changes, columns=['PetID', 'column', 'action', 'reason'])
    changes.to_csv(DEST / 'changes.csv', index=False)
    quarantine.to_csv(DEST / 'quarantine.csv', index=False)
    manifest = dict(
        version='clean_v2', rows=len(df), development=len(dev), locked=int(df.locked_holdout.sum()),
        changes={' | '.join(k): int(v) for k, v in changes.groupby(['column', 'action', 'reason']).size().items()},
        conflicting_text_groups=int(df.Description[df.text_outcome_conflict].str.casefold().nunique()),
        shared_images=int(quarantine.sha256.nunique()),
        shared_by_dataset=quarantine.dataset.value_counts().to_dict(),
        locked_listings_sharing_a_photo_with_development=len(crossing), components=stats,
        sources={p.relative_to(DATA).as_posix(): file_hash(p) for p in (
            ADOPTION / 'train/train.csv', PAW / 'train.csv', ADOPTION / 'PetFinder-BreedLabels.csv')},
        files={p.name: file_hash(p) for p in sorted(DEST.glob('*.csv'))})
    (DEST / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
