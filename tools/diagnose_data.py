"""Aggregate, local-only diagnostics for the two competition training tables."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def summarize():
    adopt = pd.read_csv(ROOT / 'data/petfinder-adoption-prediction/train/train.csv')
    paw = pd.read_csv(ROOT / 'data/petfinder-pawpularity-score/train.csv')
    risk = (adopt.AdoptionSpeed >= 3).astype(int)
    rescuer = adopt.groupby('RescuerID').AdoptionSpeed.agg(['size', lambda s: float((s >= 3).mean())])
    rescuer.columns = ['size', 'risk_rate']
    cols = ['Name', 'Description', 'PhotoAmt', 'VideoAmt', 'Fee', 'Quantity', 'Health', 'Vaccinated']
    return {
        'adoption': {
            'rows': len(adopt), 'rescuers': adopt.RescuerID.nunique(),
            'duplicate_pet_ids': int(adopt.PetID.duplicated().sum()),
            'speed_counts': {str(k): int(v) for k, v in adopt.AdoptionSpeed.value_counts().sort_index().items()},
            'long_stay_rate': float(risk.mean()),
            'missing_or_empty': {c: int((adopt[c].fillna('').astype(str).str.strip() == '').sum()) for c in cols},
            'rescuers_one_listing': int((rescuer['size'] == 1).sum()),
            'rescuers_10_plus_listings': int((rescuer['size'] >= 10).sum()),
            'rescuers_all_one_class': int(rescuer.risk_rate.isin([0, 1]).sum()),
            'risk_by_photo_count': {str(k): {'n': int(v.size), 'risk': float(v.mean())}
                                    for k, v in risk.groupby(adopt.PhotoAmt.clip(upper=5))},
        },
        'pawpularity': {
            'rows': len(paw), 'duplicate_ids': int(paw.Id.duplicated().sum()),
            'mean': float(paw.Pawpularity.mean()), 'std': float(paw.Pawpularity.std()),
            'quantiles': {str(k): float(v) for k, v in paw.Pawpularity.quantile([0, .01, .1, .5, .9, .99, 1]).items()},
            'annotation_positive_rates': {c: float(paw[c].mean()) for c in paw.columns if c not in ('Id', 'Pawpularity')},
        },
    }


if __name__ == '__main__':
    print(json.dumps(summarize(), indent=2))
