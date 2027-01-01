"""Check the Kaggle tabular mirror against the private review cohort."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


def main():
    root = Path("data/review/shared_error_review")
    sample = pd.read_csv(root / "review_template.csv", dtype=str).PetID
    original = pd.read_csv("data/petfinder-adoption-prediction/train/train.csv").set_index("PetID")
    archive = root / "kaggle_tables.zip"
    with ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("Archive failed CRC validation")
        mirror = pd.read_csv(z.open("train.csv")).set_index("PetID")
        processed = pd.read_csv(z.open("petfinder_tab_processed.csv"), nrows=0)
    if not all(i.is_unique and not i.hasnans for i in (original.index, mirror.index, pd.Index(sample))):
        raise ValueError("Missing or duplicate identifier")
    common = original.index.intersection(mirror.index)
    reviewed = common.intersection(sample)
    diff = original.loc[common, "AdoptionSpeed"].ne(mirror.loc[common, "AdoptionSpeed"])
    report = dict(source="https://www.kaggle.com/datasets/datuman/petfinder-adoption-tabular-only-tables",
                  sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  rows=len(mirror), overlap=len(common), sample_matches=len(reviewed),
                  different_labels=int(diff.sum()), sample_differences=int(diff.loc[reviewed].sum()),
                  identical_table=original.sort_index().equals(mirror.sort_index()),
                  new_fields=mirror.columns.difference(original.columns).tolist(),
                  processed_columns=processed.columns.tolist())
    payload = json.dumps(report, indent=2)
    (root / "mirror_check.json").write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
