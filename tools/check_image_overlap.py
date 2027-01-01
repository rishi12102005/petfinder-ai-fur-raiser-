"""Count exact image overlaps without printing pet IDs or source filenames."""
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'data'
SETS = {
    'adoption_train': ROOT / 'petfinder-adoption-prediction/train_images',
    'adoption_test': ROOT / 'petfinder-adoption-prediction/test_images',
    'paw_train': ROOT / 'petfinder-pawpularity-score/train',
    'paw_test': ROOT / 'petfinder-pawpularity-score/test',
}


def main():
    owners = defaultdict(Counter)
    totals = Counter()
    for name, folder in SETS.items():
        for path in folder.glob('*.jpg'):
            with path.open('rb') as stream:
                digest = file_digest(stream, 'sha256').digest()
            owners[digest][name] += 1
            totals[name] += 1
    duplicates = {name: sum(max(0, c[name] - 1) for c in owners.values()) for name in SETS}
    overlaps = {f'{a}:{b}': sum(a in c and b in c for c in owners.values())
                for i, a in enumerate(SETS) for b in list(SETS)[i + 1:]}
    adopt = pd.read_csv(ROOT / 'petfinder-adoption-prediction/train/train.csv', usecols=['PetID', 'RescuerID'])
    rescuer_of = dict(zip(adopt.PetID, adopt.RescuerID))
    image_rescuers = defaultdict(set)
    for path in SETS['adoption_train'].glob('*.jpg'):
        pet = path.stem.rsplit('-', 1)[0]
        with path.open('rb') as stream:
            image_rescuers[file_digest(stream, 'sha256').digest()].add(rescuer_of.get(pet))
    cross_rescuer_images = sum(len(v) > 1 for v in image_rescuers.values())
    print(json.dumps({'files': totals, 'duplicate_copies_within_set': duplicates,
                      'unique_images_shared_between_sets': overlaps,
                      'adoption_train_unique_images_across_rescuers': cross_rescuer_images}, indent=2))


if __name__ == '__main__':
    main()
