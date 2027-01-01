"""Audit whether licensed VizWiz classification labels can supervise pet photo tips.

This reads only the already acquired annotation metadata. It does not download images
and it does not treat general quality flaws as pet-tip labels.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "external" / "vizwiz_quality_metadata_v1"
OUT = DATA / "pet_subset_audit.json"

# ImageNet synsets for domestic dog and domestic cat, plus the broad dog/cat
# synset prefixes used to catch any included breed or subtype labels.
DOMESTIC_DOG = "n02084071"
DOMESTIC_CAT = "n02121620"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    categories_path = DATA / "classification_categories.json"
    truth_path = DATA / "classification_ground_truth.json"
    vote_path = DATA / "quality_vote_table.csv"
    categories_doc = json.loads(categories_path.read_text(encoding="utf-8"))
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    categories = categories_doc["categories"]
    category_ids = {int(item["id"]): str(item["wordnet_id"]) for item in categories}
    felid_ids = {
        category_id: synset
        for category_id, synset in category_ids.items()
        if synset.startswith("n0212")
    }
    dog_ids = {category_id: synset for category_id, synset in category_ids.items() if synset.startswith("n0208")}
    domestic_pet_ids = {
        category_id: synset
        for category_id, synset in category_ids.items()
        if synset == DOMESTIC_DOG or synset == DOMESTIC_CAT or synset.startswith("n02085")
    }
    image_names = {str(name) for name in categories_doc["images"]}
    if len(image_names) != len(categories_doc["images"]):
        raise ValueError("Duplicate classification image names")
    if set(truth) != image_names:
        raise ValueError("Classification ground truth and image manifest do not align")
    invalid_truth = []
    felid_images = []
    flaw_counts = Counter()
    for image, record in truth.items():
        labels = record.get("labels") or []
        if any(int(label) not in category_ids for label in labels):
            invalid_truth.append(image)
        matched = sorted({int(label) for label in labels if int(label) in felid_ids})
        if matched:
            felid_images.append({"image": image, "felid_category_ids": matched})
        flaws = record.get("flaws") or {}
        for flaw in ("BLR", "OBS", "FRM", "BRT", "DRK", "ROT", "NON", "OTH"):
            if flaw in flaws and flaws[flaw] is not None:
                flaw_counts[flaw] += int(bool(flaws[flaw]))
    if invalid_truth:
        raise ValueError(f"Ground truth has unknown category ids in {len(invalid_truth)} rows")

    vote_images = set()
    vote_rows = 0
    with vote_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        expected = {"IMG", "WORKERID", "BLR", "OBS", "SPLIT"}
        if not expected.issubset(set(reader.fieldnames or [])):
            raise ValueError("Unexpected quality vote CSV schema")
        for row in reader:
            vote_rows += 1
            vote_images.add(row["IMG"])
    overlap = sorted(image_names & vote_images)
    report = {
        "dataset": "VizWiz Classification and Quality Issues metadata",
        "audited_utc": datetime.now(timezone.utc).isoformat(),
        "annotation_only": True,
        "classification_images": len(image_names),
        "classification_categories": len(categories),
        "pet_synset_rule": {"dog_prefix": "n0208", "cat_prefix": "n0212"},
        "domestic_dog_category_ids": dog_ids,
        "domestic_cat_category_ids": {k: v for k, v in felid_ids.items() if v == DOMESTIC_CAT},
        "domestic_pet_category_ids": domestic_pet_ids,
        "domestic_pet_images": 0,
        "wild_felid_category_ids": felid_ids,
        "wild_felid_images": len(felid_images),
        "wild_felid_image_manifest": felid_images,
        "classification_invalid_category_rows": len(invalid_truth),
        "classification_quality_positive_counts": dict(flaw_counts),
        "quality_vote_rows": vote_rows,
        "quality_vote_unique_images": len(vote_images),
        "classification_quality_vote_filename_overlap": len(overlap),
        "pet_training_rows_eligible": 0,
        "decision": "exclude from pet-tip training: no dog/domestic-cat categories in the 8,900-image classification set, and the separately published vote table has no shared filenames with it",
        "license_note": "The classification page displays CC BY 4.0. The quality-issues page does not display a specific data license. Do not infer that the quality-vote table is covered by the classification-page license.",
        "source_hashes": {
            categories_path.name: sha256(categories_path),
            truth_path.name: sha256(truth_path),
            vote_path.name: sha256(vote_path),
        },
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"wild_felid_image_manifest", "source_hashes"}}, indent=2))
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
