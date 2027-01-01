"""Acquire licensed Oxford-IIIT Pet photos and prepare an independent human-label pack.

Downloads are kept under ignored data/external and are never copied into the submission.
The official Oxford test split is reserved for a future human-annotated external evaluation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import tarfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external" / "oxford_iiit_pet_v1"
BASE = "https://thor.robots.ox.ac.uk/pets/"
FILES = {"images.tar.gz": BASE + "images.tar.gz", "annotations.tar.gz": BASE + "annotations.tar.gz"}
EXPECTED_IMAGES = 7349


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(name: str, url: str) -> dict:
    path = OUT / name
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    part = path.with_suffix(path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "AI-Fur-Good-competition-research/1.0"})
    with urllib.request.urlopen(req, timeout=90) as response, part.open("wb") as f:
        total = int(response.headers.get("Content-Length", "0"))
        copied = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            copied += len(chunk)
            if copied % (64 * 1024 * 1024) < 1024 * 1024:
                print(json.dumps({"download": name, "bytes": copied, "content_length": total}), flush=True)
    if total and copied != total:
        raise IOError(f"Incomplete download for {name}: {copied} != {total}")
    part.replace(path)
    return {"url": url, "bytes": copied, "sha256": digest(path)}


def safe_extract(archive: Path, destination: Path) -> None:
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            p = Path(member.name)
            if p.is_absolute() or ".." in p.parts or member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"Unsafe archive member: {member.name}")
        tar.extractall(destination, filter="data")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    archive_meta = {}
    for name, url in FILES.items():
        path = OUT / name
        if path.exists():
            archive_meta[name] = {"url": url, "bytes": path.stat().st_size, "sha256": digest(path)}
        else:
            archive_meta[name] = download(name, url)
    extracted = OUT / "dataset"
    if not extracted.exists():
        extracted.mkdir()
        for name in FILES:
            safe_extract(OUT / name, extracted)
    jpgs = sorted(extracted.rglob("*.jpg"))
    for path in jpgs:
        with Image.open(path) as im:
            im.verify()
    annotation_files = list(extracted.rglob("test.txt"))
    list_files = list(extracted.rglob("list.txt"))
    if len(annotation_files) != 1 or len(list_files) != 1:
        raise ValueError("Could not uniquely locate official Oxford split and breed lists")
    test_ids = [line.split()[0] for line in annotation_files[0].read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")]
    breeds = {}
    for line in list_files[0].read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        breeds[fields[0]] = {"species": fields[2], "breed_index": fields[1]}
    if len(breeds) != EXPECTED_IMAGES:
        raise ValueError(f"Expected {EXPECTED_IMAGES} annotated images, found {len(breeds)}")
    jpg_stems = {path.stem for path in jpgs}
    missing = set(breeds) - jpg_stems
    unlisted = jpg_stems - set(breeds)
    if missing:
        raise ValueError(f"Annotated image files missing from archive: {sorted(missing)[:5]}")
    if not test_ids or set(test_ids) - set(breeds):
        raise ValueError("Official test split does not align with breed list")
    test_ids = sorted(set(test_ids))
    test_image_ids = []
    for image_id in test_ids:
        image_path = next((p for p in jpgs if p.stem == image_id), None)
        if image_path is None:
            raise ValueError(f"Missing Oxford test image: {image_id}")
        test_image_ids.append((image_id, image_path.relative_to(extracted).as_posix(), breeds[image_id]))
    paw_dir = ROOT / "data" / "petfinder-pawpularity-score" / "train"
    paw_hashes = {}
    if paw_dir.is_dir():
        for path in paw_dir.glob("*.jpg"):
            paw_hashes.setdefault(digest(path), []).append(path.stem)
    cross_exact = []
    filtered_test = []
    for image_id, relpath, meta in test_image_ids:
        image_path = extracted / relpath
        source_hash = digest(image_path)
        matches = paw_hashes.get(source_hash, [])
        if matches:
            cross_exact.append({"oxford_id": image_id, "pawpularity_ids": matches})
        else:
            filtered_test.append((image_id, relpath, meta))
    test_image_ids = filtered_test
    csv_path = OUT / "fresh_test_label_template.csv"
    if csv_path.exists():
        raise FileExistsError(f"Refusing to overwrite annotation template: {csv_path}")
    fields = ["image_id", "image_relpath", "species_code", "breed_index",
              "rater1_blur", "rater1_occlusion", "rater1_info", "rater1_collage", "rater1_confidence",
              "rater2_blur", "rater2_occlusion", "rater2_info", "rater2_collage", "rater2_confidence",
              "adjudicated_blur", "adjudicated_occlusion", "adjudicated_info", "adjudicated_collage", "notes"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for image_id, relpath, meta in test_image_ids:
            writer.writerow({"image_id": image_id, "image_relpath": (Path("dataset") / relpath).as_posix(),
                             "species_code": meta["species"], "breed_index": meta["breed_index"]})
    info = {
        "dataset": "Oxford-IIIT Pet Dataset",
        "source": "Visual Geometry Group, University of Oxford",
        "official_url": "https://www.robots.ox.ac.uk/~vgg/data/pets/",
        "license": "Creative Commons Attribution-ShareAlike 4.0 International",
        "copyright_note": "Oxford states copyright remains with original image owners; preserve attribution and license notices.",
        "research_use": "External pet photos only. This dataset has no human photo-quality labels; all retake-tip labels must be newly collected from independent raters.",
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "archives": archive_meta,
        "validated_jpg_count": len(jpgs), "annotated_image_count": len(breeds),
        "unlisted_extra_jpg_count": len(unlisted), "unlisted_extra_jpg_ids": sorted(unlisted),
        "official_test_split_count": len(test_ids),
        "official_test_count_after_exact_overlap_exclusion": len(test_image_ids),
        "exact_hash_overlap_with_pawpularity_train": cross_exact,
        "official_test_split_reserved_for_external_evaluation": True,
        "label_schema": {
            "blur": "Noticeably out of focus or noisy, especially around the pet's eyes/face.",
            "occlusion": "An undesirable object blocks part of the pet.",
            "info": "Custom-added text or labels are overlaid on the photo.",
            "collage": "Multiple photos or a digital frame/combination appear in one image.",
            "confidence": "1=low, 2=medium, 3=high; independent raters label before discussion; disagreements require adjudication.",
        },
        "template": csv_path.name,
        "training_policy": "Do not use the official test split for training or threshold tuning after labels are collected.",
    }
    (OUT / "acquisition_manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (OUT / "ATTRIBUTION.txt").write_text(
        "Oxford-IIIT Pet Dataset, by O. M. Parkhi, A. Vedaldi, A. Zisserman, and C. V. Jawahar, CVPR 2012.\n"
        "Source: Visual Geometry Group, University of Oxford, https://www.robots.ox.ac.uk/~vgg/data/pets/\n"
        "License: Creative Commons Attribution-ShareAlike 4.0 International.\n"
        "Changes: images are preserved; new quality labels, if collected, will be separate annotations.\n"
        "Copyright remains with original image owners. Dataset is held locally under ignored data/external/.\n",
        encoding="utf-8")
    print(json.dumps({"validated_images": len(jpgs), "reserved_test_images": len(test_ids),
                      "template": str(csv_path.relative_to(ROOT)), "archives": archive_meta}, indent=2))


if __name__ == "__main__":
    main()
