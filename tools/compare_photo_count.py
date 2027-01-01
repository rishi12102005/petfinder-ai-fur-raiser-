"""Compare matched V2 out-of-fold predictions, resampling whole rescuers."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from verify_run import development_rows


def main():
    root = Path(__file__).resolve().parents[1] / "data/review"
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    owners, group = np.unique(rows.RescuerID, return_inverse=True)
    scores = []
    profiles = []
    for run in ("v2_student", "v2_student_first_only"):
        with np.load(root / run / "oof.npz") as data:
            np.testing.assert_array_equal(data["pet"], rows.PetID.to_numpy(str))
            scores.append(data["joint"])
            profiles.append(data["profile"])
    np.testing.assert_allclose(*profiles, rtol=0, atol=1e-7)

    def gain(weights):
        multi, first = (roc_auc_score(y, p, sample_weight=weights) for p in scores)
        return multi - first

    rng = np.random.default_rng(1224)
    draws = []
    for _ in range(1000):
        sample = rng.integers(len(owners), size=len(owners))
        draws.append(gain(np.bincount(sample, minlength=len(owners))[group]))
    report = dict(multi_minus_first_auc=gain(None),
                  paired_rescuer_interval_99=np.quantile(draws, [.005, .995]).tolist())
    young = (rows.Age < 4) & (rows.Quantity == 1)
    for name, p in zip(("multi", "first"), scores):
        selected = np.argsort(-p, kind="stable")[:round(len(y) * .2)]
        report[name + "_top20_hits"] = {
            key: int(y[selected][mask.to_numpy()[selected]].sum())
            for key, mask in {"all": rows.Age.notna(), "puppies": young & (rows.Type == 1),
                              "kittens": young & (rows.Type == 2)}.items()}
    for label, mask in {"single_photo": rows.PhotoAmt == 1,
                        "multiple_photos": rows.PhotoAmt > 1,
                        "boundary": rows.AdoptionSpeed.isin([2, 3])}.items():
        report[label] = dict(n=int(mask.sum()), **{
            name: roc_auc_score(y[mask], p[mask])
            for name, p in zip(("multi", "first"), scores)})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
