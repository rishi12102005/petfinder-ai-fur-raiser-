"""Fail-closed integrity verifier for the real and synthetic v2 training datasets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "training_v2"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    real = DATASET / "real"
    synthetic = DATASET / "synthetic_quality_v1"
    src = json.loads((real / "source_manifest.json").read_text(encoding="utf-8"))
    for name, expected in src["sha256_clean_csvs"].items():
        if sha256(real / "tables" / name) != expected:
            raise ValueError(f"Real table hash mismatch: {name}")
    if sha256(real / "image_manifest.csv") != src["image_manifest_sha256"]:
        raise ValueError("Real image manifest hash mismatch")
    group_path = real / "near_duplicate_groups.csv"
    if sha256(group_path) != src["near_duplicate_group_manifest_sha256"]:
        raise ValueError("Near-duplicate group manifest hash mismatch")
    groups = pd.read_csv(group_path, dtype={"Id": str, "near_duplicate_group": str})
    paw = pd.read_csv(real / "tables" / "pawpularity_train.csv", dtype={"Id": str})
    if groups.Id.duplicated().any() or set(groups.Id) != set(paw.Id):
        raise ValueError("Near-duplicate group IDs do not exactly cover Pawpularity train IDs")
    manifest = pd.read_csv(synthetic / "manifest.csv", keep_default_na=False, low_memory=False)
    if len(manifest) != 10240 or manifest.sample_id.duplicated().any():
        raise ValueError("Unexpected synthetic row count or duplicate sample ID")
    expected_conditions = {"clean", "blur", "occlusion", "info_overlay", "collage"}
    if set(manifest.condition) != expected_conditions or not (manifest.condition.value_counts() == 2048).all():
        raise ValueError("Synthetic class counts differ from the dataset contract")
    group_of = dict(zip(groups.Id, groups.near_duplicate_group))
    if any(group_of.get(str(sid)) != str(group) for sid, group in zip(manifest.source_id, manifest.source_group)):
        raise ValueError("Synthetic source-to-near-duplicate group mapping mismatch")
    if manifest.groupby("source_group").partition.nunique().max() != 1:
        raise ValueError("Near-duplicate group crosses synthetic train/validation")
    if manifest.output_sha256.duplicated().any():
        raise ValueError("Exact duplicate synthetic output files")
    image_root = synthetic / "images"
    files = {p.relative_to(synthetic).as_posix(): p for p in image_root.glob("*.jpg")}
    if len(files) != len(manifest) or set(files) != set(manifest.image_path):
        raise ValueError("Synthetic image inventory does not match manifest")
    for i, row in enumerate(manifest.itertuples(index=False), 1):
        path = files[row.image_path]
        if sha256(path) != row.output_sha256:
            raise ValueError(f"Synthetic image hash mismatch: {row.image_path}")
        with Image.open(path) as image:
            if image.format != "JPEG" or image.size != (224, 224):
                raise ValueError(f"Synthetic image format/size mismatch: {row.image_path}")
            image.load()
        if i % 2500 == 0:
            print(f"verified {i}/{len(manifest)} synthetic images", flush=True)
    report = json.loads((synthetic / "integrity_report.json").read_text(encoding="utf-8"))
    if report.get("invalid_images") != 0 or report.get("source_groups_crossing_partitions") != 0:
        raise ValueError("Synthetic integrity report contains a failure")
    print(json.dumps({"real_csv_hashes": len(src["sha256_clean_csvs"]),
        "near_duplicate_group_rows": len(groups), "synthetic_rows": len(manifest),
        "synthetic_images_hash_and_decode_verified": len(files),
        "source_groups_crossing_partitions": 0, "status": "PASS"}, indent=2))


if __name__ == "__main__":
    main()
