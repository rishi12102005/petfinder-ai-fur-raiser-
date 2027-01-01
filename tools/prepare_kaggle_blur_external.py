"""Scrub and manifest the CC0 Kaggle Blur Dataset without rewriting source images."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "external" / "kwentar_blur_v1"
OUT = SOURCE / "processed_v1"
EXPECTED = {"sharp": 0, "defocused_blurred": 1, "motion_blurred": 1}
PATTERN = re.compile(r"^(?P<scene>\d+)_(?P<device>.+)_(?P<variant>[SFM])\.(?P<ext>jpe?g)$", re.I)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    groups: dict[str, list[dict]] = defaultdict(list)
    errors = []
    for condition, label in EXPECTED.items():
        folder = SOURCE / condition
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue
            match = PATTERN.match(path.name)
            if not match:
                errors.append({"path": path.relative_to(ROOT).as_posix(), "error": "filename_schema"})
                continue
            if (condition == "sharp" and match["variant"].upper() != "S") or (
                condition == "defocused_blurred" and match["variant"].upper() != "F"
            ) or (condition == "motion_blurred" and match["variant"].upper() != "M"):
                errors.append({"path": path.relative_to(ROOT).as_posix(), "error": "folder_variant_mismatch"})
                continue
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    oriented = ImageOps.exif_transpose(image)
                    width, height = oriented.size
                    if width < 32 or height < 32:
                        raise ValueError(f"implausibly_small:{width}x{height}")
                    if oriented.mode not in {"RGB", "RGBA", "L", "P", "CMYK"}:
                        raise ValueError(f"unsupported_mode:{oriented.mode}")
            except Exception as exc:
                errors.append({"path": path.relative_to(ROOT).as_posix(), "error": f"decode:{exc}"})
                continue
            groups[match["scene"]].append({
                "scene_id": match["scene"], "device": match["device"],
                "condition": condition, "blur_target": label,
                "image_path": path.relative_to(ROOT).as_posix(),
                "sha256": digest(path), "bytes": path.stat().st_size,
                "width": width, "height": height,
                "preprocess": "EXIF transpose; RGB; resize 224x224 with BOX; float [0,1]",
            })
    expected_ids = {str(i) for i in range(350)}
    seen_ids = set(groups)
    invalid_groups = {scene: [x["condition"] for x in rows] for scene, rows in groups.items()
                      if len(rows) != len(EXPECTED)
                      or set(x["condition"] for x in rows) != set(EXPECTED)}
    hashes = [row["sha256"] for rows in groups.values() for row in rows]
    duplicate_hashes = {value: n for value, n in Counter(hashes).items() if n > 1}
    if errors or seen_ids != expected_ids or invalid_groups or duplicate_hashes:
        raise ValueError(json.dumps({
            "errors": errors[:10], "missing_scene_ids": sorted(expected_ids - seen_ids),
            "unexpected_scene_ids": sorted(seen_ids - expected_ids),
            "invalid_triplets": invalid_groups, "duplicate_hashes": duplicate_hashes,
        }, indent=2))
    rows = sorted((row for values in groups.values() for row in values),
                  key=lambda row: (int(row["scene_id"]), row["condition"]))
    # Entire triplets are kept together in a deterministic 80/20 scene split.
    heldout = {scene for scene in expected_ids
               if int(hashlib.sha256(f"kaggle-blur-v1:{scene}".encode()).hexdigest()[:8], 16) % 5 == 0}
    for row in rows:
        row["split"] = "test" if row["scene_id"] in heldout else "train"
    if not heldout or len(heldout) == len(expected_ids):
        raise ValueError("Degenerate scene split")

    OUT.mkdir(parents=True)
    csv_path = OUT / "manifest.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "source": "Kaggle kwentar/blur-dataset",
        "source_url": "https://www.kaggle.com/datasets/kwentar/blur-dataset",
        "license": "CC0-1.0 (Kaggle metadata; source repository agrees)",
        "scrubbed_utc": datetime.now(timezone.utc).isoformat(),
        "source_image_rows": len(rows),
        "source_scene_triplets": len(groups),
        "verified_decodes": len(rows),
        "invalid_files": len(errors),
        "invalid_triplets": len(invalid_groups),
        "duplicate_exact_hashes": len(duplicate_hashes),
        "condition_counts": dict(Counter(row["condition"] for row in rows)),
        "label_counts": {str(label): sum(row["blur_target"] == label for row in rows)
                         for label in (0, 1)},
        "split_by_scene": {
            name: {"scene_triplets": len({row["scene_id"] for row in rows if row["split"] == name}),
                   "images": sum(row["split"] == name for row in rows)}
            for name in ("train", "test")
        },
        "preprocessing": "EXIF orientation, RGB, 224x224 BOX resize, float [0,1]; applied at load time; source files preserved.",
        "excluded_duplicate_upload": "blur_dataset_scaled/ contains a second 1,050-file rendition; excluded to prevent duplicate scene/image copies in this experiment.",
        "task_limit": "Generic capture-blur classification only; not Pawpularity pet-face Blur ground truth and no labels for Occlusion/Info/Collage.",
        "manifest": csv_path.name,
    }
    (OUT / "scrub_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
