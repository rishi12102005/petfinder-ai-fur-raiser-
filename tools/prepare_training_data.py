"""Validate, scrub, and materialize local competition training inputs.

Raw Kaggle downloads are read-only. Clean tables, rejection logs, image manifests,
hashes, and a machine-readable report are written to data/processed/cleaned_v1/.
The image bytes stay in their original folders; the manifests point back to them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DEFAULT_OUT = DATA / "processed" / "cleaned_v1"
ImageFile.LOAD_TRUNCATED_IMAGES = False

ADOPT_NUMERIC = {
    "Type": (1, 2), "Age": (0, None), "Breed1": (0, 307), "Breed2": (0, 307),
    "Gender": (1, 3), "Color1": (0, 7), "Color2": (0, 7), "Color3": (0, 7),
    "MaturitySize": (1, 4), "FurLength": (1, 3), "Vaccinated": (1, 3),
    "Dewormed": (1, 3), "Sterilized": (1, 3), "Health": (1, 3),
    "Quantity": (1, None), "Fee": (0, None), "State": (1, None),
    "VideoAmt": (0, None), "PhotoAmt": (0, None),
}
ADOPT_TRAIN_COLS = ["Type", "Name", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
    "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee",
    "State", "RescuerID", "VideoAmt", "Description", "PetID", "PhotoAmt", "AdoptionSpeed"]
ADOPT_TEST_COLS = ADOPT_TRAIN_COLS[:-1]
PAW_FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage", "Human",
             "Occlusion", "Info", "Blur"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def require_columns(df: pd.DataFrame, expected: list[str], label: str) -> None:
    missing = sorted(set(expected) - set(df.columns))
    if missing:
        raise ValueError(f"{label}: missing required columns {missing}")
    if len(df.columns) != len(set(df.columns)):
        raise ValueError(f"{label}: duplicate column names")


def clean_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.replace("\r\n", "\n", regex=False).str.replace("\r", "\n", regex=False).str.strip()


def scrub_adoption(path: Path, training: bool, label: str, out: Path) -> dict:
    expected = ADOPT_TRAIN_COLS if training else ADOPT_TEST_COLS
    df = pd.read_csv(path, keep_default_na=True, low_memory=False)
    require_columns(df, expected, label)
    df = df[expected].copy()
    reasons: list[list[str]] = [[] for _ in range(len(df))]
    numeric = list(ADOPT_NUMERIC) + (["AdoptionSpeed"] if training else [])
    for col in numeric:
        values = pd.to_numeric(df[col], errors="coerce")
        bad = values.isna() | ~np.isfinite(values)
        if col in ADOPT_NUMERIC:
            lo, hi = ADOPT_NUMERIC[col]
            bad |= values < lo
            if hi is not None:
                bad |= values > hi
        elif col == "AdoptionSpeed":
            bad |= (values < 0) | (values > 4) | (values % 1 != 0)
        if col != "PhotoAmt":
            bad |= values.notna() & (values % 1 != 0)
        for i in np.flatnonzero(bad.to_numpy()):
            reasons[i].append(f"invalid_{col}")
        df[col] = values
    for col in ("Name", "Description"):
        df[col] = clean_text(df[col])
    for col in ("PetID", "RescuerID"):
        ids = df[col].fillna("").astype(str).str.strip()
        empty = ids.eq("")
        for i in np.flatnonzero(empty.to_numpy()):
            reasons[i].append(f"missing_{col}")
        duplicated = ids.ne("") & ids.duplicated(keep="first")
        for i in np.flatnonzero(duplicated.to_numpy()):
            reasons[i].append(f"duplicate_{col}")
        df[col] = ids
    # Rescue IDs may repeat across listings, but must never be empty. Pet IDs must be unique.
    # Undo only the duplicate RescuerID rejection: it is a grouping key, not a listing key.
    if "RescuerID" in expected:
        for reason_list in reasons:
            if "duplicate_RescuerID" in reason_list:
                reason_list.remove("duplicate_RescuerID")
    duplicate_rows = df.duplicated(keep="first")
    for i in np.flatnonzero(duplicate_rows.to_numpy()):
        reasons[i].append("duplicate_row")
    reason_text = [";".join(dict.fromkeys(r)) for r in reasons]
    reject = np.array([bool(x) for x in reason_text])
    clean = df.loc[~reject].copy()
    for col in numeric:
        clean[col] = clean[col].astype("int64" if col != "PhotoAmt" else "float64")
    clean.to_csv(out / f"{label}.csv", index=False, encoding="utf-8")
    rejected = df.loc[reject].copy()
    if len(rejected):
        rejected["_reject_reasons"] = np.asarray(reason_text, dtype=object)[reject]
        rejected.to_csv(out / "quarantine" / f"{label}.csv", index=False, encoding="utf-8")
    return {"source": str(path.relative_to(ROOT)), "rows_input": len(df), "rows_clean": len(clean),
            "rows_rejected": int(reject.sum()), "rejection_reasons": dict(Counter(
                reason for rs in reasons for reason in rs)), "missing_text_filled": {
                col: int(pd.read_csv(path, usecols=[col])[col].isna().sum()) for col in ("Name", "Description")}}


def scrub_paw(path: Path, training: bool, label: str, out: Path) -> dict:
    expected = ["Id", *PAW_FLAGS] + (["Pawpularity"] if training else [])
    df = pd.read_csv(path, keep_default_na=True, low_memory=False)
    require_columns(df, expected, label)
    df = df[expected].copy()
    reasons: list[list[str]] = [[] for _ in range(len(df))]
    ids = df["Id"].fillna("").astype(str).str.strip()
    for i in np.flatnonzero(ids.eq("").to_numpy()):
        reasons[i].append("missing_Id")
    for i in np.flatnonzero(ids.ne("") & ids.duplicated(keep="first")):
        reasons[i].append("duplicate_Id")
    df["Id"] = ids
    for col in [*PAW_FLAGS, *( ["Pawpularity"] if training else [])]:
        values = pd.to_numeric(df[col], errors="coerce")
        if col == "Pawpularity":
            bad = values.isna() | ~np.isfinite(values) | (values < 1) | (values > 100) | (values % 1 != 0)
        else:
            bad = values.isna() | ~values.isin([0, 1])
        for i in np.flatnonzero(bad.to_numpy()):
            reasons[i].append(f"invalid_{col.replace(' ', '_')}")
        df[col] = values
    reason_text = [";".join(dict.fromkeys(r)) for r in reasons]
    reject = np.array([bool(x) for x in reason_text])
    clean = df.loc[~reject].copy()
    for col in [*PAW_FLAGS, *( ["Pawpularity"] if training else [])]:
        clean[col] = clean[col].astype("int64")
    clean.to_csv(out / f"{label}.csv", index=False, encoding="utf-8")
    rejected = df.loc[reject].copy()
    if len(rejected):
        rejected["_reject_reasons"] = np.asarray(reason_text, dtype=object)[reject]
        rejected.to_csv(out / "quarantine" / f"{label}.csv", index=False, encoding="utf-8")
    return {"source": str(path.relative_to(ROOT)), "rows_input": len(df), "rows_clean": len(clean),
            "rows_rejected": int(reject.sum()), "rejection_reasons": dict(Counter(
                reason for rs in reasons for reason in rs))}


def image_manifest(image_root: Path, split: str, dataset: str, known_ids: set[str] | None = None) -> tuple[list[dict], dict]:
    files = sorted(p for p in image_root.rglob("*") if p.is_file())
    records, hashes = [], defaultdict(list)
    errors = Counter()
    for p in files:
        if p.suffix.lower() not in {".jpg", ".jpeg"}:
            errors["unexpected_file_type"] += 1
            records.append({"dataset": dataset, "split": split, "path": p.relative_to(ROOT).as_posix(),
                            "status": "excluded", "reason": "unexpected_file_type"})
            continue
        stem = p.stem
        match = re.fullmatch(r"(.+)-(\d+)", stem) if dataset == "adoption" else None
        record_id = match.group(1) if match else stem
        photo_index = int(match.group(2)) if match else None
        try:
            with Image.open(p) as im:
                image_format = im.format
                width, height = im.size
                im.verify()
            with Image.open(p) as im:
                im.load()
                image_format = im.format
                width, height = im.size
            if image_format != "JPEG" or width < 1 or height < 1:
                raise ValueError("invalid_format_or_dimensions")
            digest = sha256_file(p)
            entry = {"dataset": dataset, "split": split, "record_id": record_id,
                     "photo_index": photo_index, "path": p.relative_to(ROOT).as_posix(),
                     "width": width, "height": height, "sha256": digest, "status": "ok"}
            hashes[digest].append(len(records))
        except Exception as exc:  # include bad images in the report; do not silently use them
            errors[type(exc).__name__ + ":" + str(exc)[:100]] += 1
            entry = {"dataset": dataset, "split": split, "record_id": record_id,
                     "photo_index": photo_index, "path": p.relative_to(ROOT).as_posix(),
                     "status": "excluded", "reason": type(exc).__name__ + ":" + str(exc)[:200]}
        records.append(entry)
    for indices in hashes.values():
        if len(indices) > 1:
            for index in indices:
                records[index]["exact_duplicate_count"] = len(indices)
    if known_ids is not None:
        for entry in records:
            if entry.get("status") == "ok":
                entry["has_matching_table_row"] = entry["record_id"] in known_ids
    return records, {"files_seen": len(files), "valid_images": sum(r["status"] == "ok" for r in records),
                     "excluded_images": sum(r["status"] != "ok" for r in records),
                     "exact_duplicate_hash_groups": sum(len(v) > 1 for v in hashes.values()),
                     "errors": dict(errors)}


def reconcile_existing(output: Path) -> None:
    """Add derived checks from the completed clean tables and photo manifest."""
    if not output.is_dir() or output.is_symlink() or output.resolve().parent != (DATA / "processed").resolve():
        raise ValueError(f"Not a valid cleaned-data output folder: {output}")
    report_path = output / "integrity_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest = pd.read_csv(output / "image_manifest.csv", keep_default_na=False, low_memory=False)
    images = manifest[manifest.status == "ok"]
    table_reproduction = {}
    for name, stats in report["tables"].items():
        source = ROOT / stats["source"]
        raw = pd.read_csv(source, keep_default_na=True, low_memory=False)
        clean = pd.read_csv(output / f"{name}.csv", keep_default_na=False, low_memory=False)
        if list(raw.columns) != list(clean.columns):
            raise ValueError(f"Clean table schema differs from source for {name}")
        for column in ("Name", "Description"):
            if column in raw:
                raw[column] = clean_text(raw[column])
        try:
            pd.testing.assert_frame_equal(raw, clean, check_dtype=False, check_exact=False,
                                          rtol=0, atol=0, check_names=True)
        except AssertionError as exc:
            raise ValueError(f"Clean table changed a valid source value for {name}: {exc}") from exc
        table_reproduction[name] = {"source_rows": len(raw), "clean_rows": len(clean),
                                    "values_match_after_documented_text_normalization": True}
    adoption = DATA / "petfinder-adoption-prediction"
    tables = {
        ("adoption", "train"): pd.read_csv(output / "adoption_train.csv"),
        ("adoption", "test"): pd.read_csv(output / "adoption_test.csv"),
        ("pawpularity", "train"): pd.read_csv(output / "pawpularity_train.csv"),
        ("pawpularity", "test"): pd.read_csv(output / "pawpularity_test.csv"),
    }
    sample_alignment = {}
    for dataset, key in (("adoption", "PetID"), ("pawpularity", "Id")):
        test_ids = set(tables[(dataset, "test")][key].astype(str))
        sample = pd.read_csv(output / f"{dataset}_sample_submission.csv")
        sample_ids = set(sample[key].astype(str))
        sample_alignment[dataset] = {"test_rows": len(test_ids), "sample_rows": len(sample_ids),
                                     "missing_from_sample": len(test_ids - sample_ids),
                                     "extra_in_sample": len(sample_ids - test_ids)}
        if test_ids != sample_ids:
            raise ValueError(f"Sample-submission IDs do not exactly match the {dataset} test set")
    image_checks = {}
    for (dataset, split), frame in tables.items():
        subset = images[(images.dataset == dataset) & (images.split == split)]
        counts = subset.record_id.value_counts()
        ids = frame.PetID.astype(str) if dataset == "adoption" else frame.Id.astype(str)
        actual = ids.map(counts).fillna(0).astype(int).to_numpy()
        row = {"rows": len(frame), "rows_with_zero_images": int((actual == 0).sum()),
               "rows_with_any_image": int((actual > 0).sum())}
        if dataset == "adoption":
            expected = frame.PhotoAmt.to_numpy(dtype=float)
            row.update({"photoamt_mismatch_rows": int((actual != expected).sum()),
                        "photoamt_positive_but_no_image": int(((expected > 0) & (actual == 0)).sum()),
                        "photoamt_zero_but_image_exists": int(((expected == 0) & (actual > 0)).sum()),
                        "actual_image_count_below_photoamt": int((actual < expected).sum()),
                        "actual_image_count_above_photoamt": int((actual > expected).sum())})
        image_checks[f"{dataset}_{split}"] = row
    # Exact copies crossing task/split boundaries can inflate image-model evaluation.
    duplicate_hashes = images.groupby("sha256", dropna=False)
    cross_split_groups = 0
    adoption_train_test_groups = 0
    paw_adoption_groups = 0
    for _, group in duplicate_hashes:
        members = set(zip(group.dataset, group.split))
        if len(members) > 1:
            cross_split_groups += 1
        if {("adoption", "train"), ("adoption", "test")} <= members:
            adoption_train_test_groups += 1
        if any(d == "pawpularity" for d, _ in members) and any(d == "adoption" for d, _ in members):
            paw_adoption_groups += 1
    report["cross_checks"]["image_file_presence_and_photoamt"] = image_checks
    report["cross_checks"]["table_source_reproduction"] = table_reproduction
    report["cross_checks"]["sample_submission_alignment"] = sample_alignment
    report["cross_checks"]["exact_duplicate_hash_groups_crossing_dataset_or_split"] = {
        "any_boundary": cross_split_groups,
        "adoption_train_vs_test": adoption_train_test_groups,
        "pawpularity_vs_adoption": paw_adoption_groups,
    }
    bad_tables = [name for name, stats in report["tables"].items()
                  if stats["rows_rejected"] or stats["rows_clean"] != stats["rows_input"]]
    bad_images = [name for name, stats in report["images"].items()
                  if stats["excluded_images"] or stats["valid_images"] != stats["files_seen"]]
    if bad_tables or bad_images:
        raise ValueError(f"Clean-data verification failed: tables={bad_tables}, images={bad_images}")
    write_json(report_path, report)
    print(json.dumps({"image_file_presence_and_photoamt": image_checks,
                      "sample_submission_alignment": sample_alignment,
                      "exact_duplicate_hash_groups_crossing_dataset_or_split":
                          report["cross_checks"]["exact_duplicate_hash_groups_crossing_dataset_or_split"]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true", help="replace only the specified output folder")
    parser.add_argument("--reconcile-existing", action="store_true",
                        help="recompute table/image consistency checks from an existing manifest")
    args = parser.parse_args()
    output = args.output.resolve()
    allowed_parent = (DATA / "processed").resolve()
    if output.parent != allowed_parent:
        raise ValueError(f"Output must be directly under {allowed_parent}; got {output}")
    if args.reconcile_existing:
        reconcile_existing(output)
        return
    if output.exists() and not args.force:
        raise FileExistsError(f"Output exists: {output}; inspect it or rerun with --force")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".cleaned_v1_", dir=output.parent))
    (stage / "quarantine").mkdir()
    try:
        adoption = DATA / "petfinder-adoption-prediction"
        paw = DATA / "petfinder-pawpularity-score"
        report: dict = {"format_version": 1, "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                        "source_policy": "raw inputs were read-only; no imputation for labels or required predictors",
                        "tables": {}, "images": {}, "cross_checks": {}}
        ap = {
            "adoption_train": (adoption / "train" / "train.csv", True),
            "adoption_test": (adoption / "test" / "test.csv", False),
            "pawpularity_train": (paw / "train.csv", True),
            "pawpularity_test": (paw / "test.csv", False),
        }
        for label, (path, training) in ap.items():
            if not path.exists():
                raise FileNotFoundError(path)
            report["tables"][label] = (scrub_adoption(path, training, label, stage) if label.startswith("adoption")
                                        else scrub_paw(path, training, label, stage))
        # Copy and validate small label lookup tables without modifying their source versions.
        label_sources = {
            "breed_labels.csv": adoption / "BreedLabels.csv",
            "color_labels.csv": adoption / "ColorLabels.csv",
            "state_labels.csv": adoption / "StateLabels.csv",
        }
        for target_name, src in label_sources.items():
            if not src.exists():
                raise FileNotFoundError(src)
            labels = pd.read_csv(src)
            if labels.empty or labels.columns.duplicated().any():
                raise ValueError(f"Invalid label lookup: {src}")
            key = labels.columns[0]
            if labels[key].isna().any() or labels[key].duplicated().any():
                raise ValueError(f"Invalid or duplicate keys in {src}")
            labels.to_csv(stage / target_name, index=False, encoding="utf-8")
        # Validate standard sample-submission schemas and retain a clean, ordered copy.
        samples = [(adoption / "test" / "sample_submission.csv", ["PetID", "AdoptionSpeed"], "adoption_sample_submission.csv"),
                   (paw / "sample_submission.csv", ["Id", "Pawpularity"], "pawpularity_sample_submission.csv")]
        for src, cols, name in samples:
            frame = pd.read_csv(src)
            require_columns(frame, cols, str(src))
            if frame[cols[0]].isna().any() or frame[cols[0]].duplicated().any():
                raise ValueError(f"Sample submission has missing or duplicate IDs: {src}")
            frame[cols].to_csv(stage / name, index=False, encoding="utf-8")
        clean_adopt = pd.read_csv(stage / "adoption_train.csv")
        clean_test = pd.read_csv(stage / "adoption_test.csv")
        clean_paw = pd.read_csv(stage / "pawpularity_train.csv")
        clean_paw_test = pd.read_csv(stage / "pawpularity_test.csv")
        if set(clean_adopt.PetID) & set(clean_test.PetID):
            raise ValueError("Adoption train/test PetID overlap")
        if set(clean_paw.Id) & set(clean_paw_test.Id):
            raise ValueError("Pawpularity train/test Id overlap")
        report["cross_checks"] = {
            "adoption_train_test_id_overlap": 0, "pawpularity_train_test_id_overlap": 0,
            "adoption_long_stay_labels": dict((str(int(k)), int(v)) for k, v in clean_adopt.AdoptionSpeed.value_counts().sort_index().items()),
            "pawpularity_score_range": [int(clean_paw.Pawpularity.min()), int(clean_paw.Pawpularity.max())],
            "pawpularity_flag_values": {c: sorted(int(v) for v in clean_paw[c].unique()) for c in PAW_FLAGS},
            "adoption_missing_name_after_cleaning": int(clean_adopt.Name.isna().sum()),
            "adoption_missing_description_after_cleaning": int(clean_adopt.Description.isna().sum()),
        }
        image_sets = [
            (adoption / "train_images", "train", "adoption", set(clean_adopt.PetID)),
            (adoption / "test_images", "test", "adoption", set(clean_test.PetID)),
            (paw / "train", "train", "pawpularity", set(clean_paw.Id)),
            (paw / "test", "test", "pawpularity", set(clean_paw_test.Id)),
        ]
        all_records = []
        for folder, split, dataset, ids in image_sets:
            if not folder.is_dir():
                raise FileNotFoundError(folder)
            entries, stats = image_manifest(folder, split, dataset, ids)
            all_records.extend(entries)
            report["images"][f"{dataset}_{split}"] = stats
        pd.DataFrame(all_records).to_csv(stage / "image_manifest.csv", index=False, encoding="utf-8")
        bad_images = [r for r in all_records if r["status"] != "ok"]
        if bad_images:
            pd.DataFrame(bad_images).to_csv(stage / "quarantine" / "images.csv", index=False, encoding="utf-8")
        for key, dataset, train_table, test_table in [
            ("adoption", "adoption", "adoption_train", "adoption_test"),
            ("pawpularity", "pawpularity", "pawpularity_train", "pawpularity_test"),
        ]:
            for split, table_key in (("train", train_table), ("test", test_table)):
                entries = [r for r in all_records if r["dataset"] == dataset and r["split"] == split and r["status"] == "ok"]
                image_ids = {r["record_id"] for r in entries}
                table = clean_adopt if table_key == "adoption_train" else clean_test if table_key == "adoption_test" else clean_paw if table_key == "pawpularity_train" else clean_paw_test
                ids = set(table.PetID if dataset == "adoption" else table.Id)
                report["cross_checks"][f"{key}_{split}_rows_without_image"] = len(ids - image_ids)
                report["cross_checks"][f"{key}_{split}_unmatched_image_ids"] = len(image_ids - ids)
        write_json(stage / "integrity_report.json", report)
        readme = """# Cleaned training data (local)

Generated by `tools/prepare_training_data.py`. Raw Kaggle downloads remain unchanged.

CSV files are schema-checked, numeric domains are enforced, IDs are checked, optional
Name/Description blanks are normalized to empty strings, and rejected rows are recorded
under `quarantine/` with reasons. Valid images are not copied or altered; `image_manifest.csv`
contains their paths relative to the project root, dimensions, SHA-256 hashes, and exact-copy
counts. See `integrity_report.json` for row counts, label balance, and image joins.

This is a local derived dataset. Check the competition terms before redistributing any source
data. Do not treat test labels as available: adoption test has no AdoptionSpeed and Pawpularity
test has no Pawpularity. Use rescuer-grouped validation for adoption and photo-grouped validation
for photo tasks. To train the notebook from these cleaned tables locally, set
`PETFINDER_CLEAN_TABLES=data/processed/cleaned_v1` before launching Jupyter; image bytes still
come from the original local `data/` folders and are verified by the manifest.
"""
        (stage / "README.md").write_text(readme, encoding="utf-8")
        if output.exists():
            if output.is_symlink() or output.resolve().parent != allowed_parent:
                raise ValueError("Refusing to replace an unexpected output path")
            shutil.rmtree(output)
        os.replace(stage, output)
        print(json.dumps(report, indent=2))
        print(f"Clean dataset written: {output}")
    except Exception:
        if stage.exists() and stage.parent.resolve() == output.parent.resolve():
            shutil.rmtree(stage, ignore_errors=True)
        raise


if __name__ == "__main__":
    main()
