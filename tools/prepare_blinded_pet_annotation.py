"""Create separate blinded rater CSVs for the licensed Oxford external test split."""
from __future__ import annotations

import csv
import itertools
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "external" / "oxford_iiit_pet_v1"
SOURCE = DATA / "fresh_test_label_template.csv"
GROUPS = DATA / "fresh_test_near_duplicate_groups.csv"
FIELDS = ["image_id", "image_relpath", "species_code", "breed_index",
          "blur", "occlusion", "info", "collage", "confidence", "uncertain", "notes"]


def main() -> None:
    with SOURCE.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Source split is empty or has duplicate image IDs")
    group_rows = {r["image_id"]: r["external_near_duplicate_group"]
                  for r in csv.DictReader(GROUPS.open(newline="", encoding="utf-8"))}
    if set(group_rows) != {r["image_id"] for r in rows}:
        raise ValueError("Near-duplicate groups do not match the held-out image IDs")
    # Keep one image per near-duplicate group in the annotation pack; full groups remain available
    # in the manifest for cluster-aware evaluation and traceability.
    rows.sort(key=lambda r: (group_rows[r["image_id"]], r["image_id"]))
    rows = [next(group) for _, group in itertools.groupby(rows, key=lambda r: group_rows[r["image_id"]])]
    for number in (1, 2):
        path = DATA / f"rater{number}_blind_unique_template.csv"
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
        shuffled = rows.copy()
        random.Random(20261220 + number).shuffle(shuffled)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            for row in shuffled:
                writer.writerow({key: row[key] for key in FIELDS[:4]})
    print(f"Created two blinded rating templates for {len(rows)} unique reserved test groups.")


if __name__ == "__main__":
    main()
