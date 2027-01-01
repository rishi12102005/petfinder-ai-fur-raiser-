"""Rebuild the photo ID order and verify the offline Gold prediction archive."""
import csv
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
REVIEW = DATA / "review"


def main():
    with (DATA / "petfinder-pawpularity-score/train.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    labels = {r["Id"]: int(r["Pawpularity"]) for r in rows}
    if len(labels) != len(rows):
        raise ValueError("Duplicate Pawpularity ID")
    parts = []
    for name in ("val", "test"):
        with np.load(REVIEW / "verified_photo_tips_v2" / f"{name}_predictions.npz") as z:
            parts.append([str(x).removeprefix("paw_") for x in z["sample_id"][z["source"] == "pawpularity"]])
    val, test = parts
    excluded = set(val + test)
    if len(excluded) != len(val) + len(test) or not excluded.issubset(labels):
        raise ValueError("Split contains repeated or unknown IDs")
    cv = [k for k in labels if k not in excluded] + val
    gold = REVIEW / "paw_gold_push"
    report = {}
    with np.load(gold / "master_gold_paw_oofs.npz") as z:
        np.testing.assert_array_equal(z["folds"], np.load(gold / "folds_5_8446.npy"))
        for split, ids, prefix in [("cv", cv, "oof"), ("te", test, "te")]:
            y = np.array([labels[k] for k in ids])
            np.testing.assert_array_equal(z["y_" + split], y)
            p = z[prefix + "_meta_ridge"]
            if p.shape != y.shape or not np.all((p >= 1) & (p <= 100)):
                raise ValueError("Invalid score array")
            error = p - y
            report[split] = dict(n=len(y), rmse=float(np.sqrt(np.mean(error**2))),
                                 mae=float(np.abs(error).mean()), bias=float(error.mean()),
                                 within_one=float(np.mean(np.abs(error) <= 1)))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
