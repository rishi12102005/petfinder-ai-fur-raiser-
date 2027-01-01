"""Build versioned real and synthetic image-quality datasets without touching raw inputs."""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REAL_SOURCE = DATA / "processed" / "cleaned_v1"
OUTPUT = DATA / "training_v2"
SEED = 20261220
SOURCE_COUNT = 2048
CONDITIONS = ("clean", "blur", "occlusion", "info_overlay", "collage")
IMAGE_SIZE = 224


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_image(image: Image.Image, path: Path) -> str:
    image.convert("RGB").save(path, format="JPEG", quality=94, optimize=True, progressive=False)
    with Image.open(path) as check:
        if check.format != "JPEG" or check.size != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"Generated image failed contract: {path.name}")
        check.load()
    return sha256(path)


def base_image(path: Path) -> Image.Image:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
    return image


def make_variant(base: Image.Image, condition: str, rng: random.Random) -> tuple[Image.Image, dict]:
    if condition == "clean":
        return base.copy(), {"transform": "none"}
    if condition == "blur":
        radius = round(rng.uniform(2.5, 6.0), 2)
        return base.filter(ImageFilter.GaussianBlur(radius=radius)), {"radius": radius}
    if condition == "occlusion":
        image = base.copy()
        overlay = Image.new("RGB", image.size, (0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        width = rng.randint(55, 105)
        height = rng.randint(45, 100)
        x = rng.randint(4, IMAGE_SIZE - width - 4)
        y = rng.randint(4, IMAGE_SIZE - height - 4)
        color = tuple(rng.randint(25, 225) for _ in range(3))
        draw.rounded_rectangle((x, y, x + width, y + height), radius=8, fill=color)
        image.paste(overlay.crop((x, y, x + width, y + height)), (x, y))
        return image, {"shape": "opaque_rounded_rectangle", "box": [x, y, width, height], "rgb": color}
    if condition == "info_overlay":
        image = base.copy().convert("RGBA")
        x0, y0 = rng.randint(3, 35), rng.choice([8, 152, 175])
        width, height = rng.randint(145, 215), rng.randint(30, 50)
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        draw.rounded_rectangle((x0, y0, min(IMAGE_SIZE - 2, x0 + width),
                                min(IMAGE_SIZE - 2, y0 + height)), radius=5,
                               fill=(15, 15, 15, 210))
        font = ImageFont.load_default()
        draw.text((x0 + 8, y0 + 8), rng.choice(["ADOPT ME", "CALL 012-3456789", "URGENT HOME"]),
                  font=font, fill=(255, 255, 255, 255))
        image = Image.alpha_composite(image, overlay).convert("RGB")
        return image, {"overlay": "high_contrast_text_banner", "box": [x0, y0, width, height]}
    if condition == "collage":
        small = base.resize((IMAGE_SIZE // 2, IMAGE_SIZE // 2), Image.Resampling.LANCZOS)
        tiles = [small, ImageOps.mirror(small), ImageOps.flip(small), ImageOps.mirror(ImageOps.flip(small))]
        rng.shuffle(tiles)
        image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (255, 255, 255))
        for index, tile in enumerate(tiles):
            image.paste(tile, ((index % 2) * (IMAGE_SIZE // 2), (index // 2) * (IMAGE_SIZE // 2)))
        draw = ImageDraw.Draw(image)
        draw.line((IMAGE_SIZE // 2, 0, IMAGE_SIZE // 2, IMAGE_SIZE), fill=(245, 245, 245), width=2)
        draw.line((0, IMAGE_SIZE // 2, IMAGE_SIZE, IMAGE_SIZE // 2), fill=(245, 245, 245), width=2)
        return image, {"layout": "2x2_same_source_flip_views"}
    raise ValueError(f"Unknown synthetic condition {condition}")


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {OUTPUT}")
    if not (REAL_SOURCE / "integrity_report.json").is_file():
        raise FileNotFoundError(f"Build and verify {REAL_SOURCE} first")
    source_report = json.loads((REAL_SOURCE / "integrity_report.json").read_text(encoding="utf-8"))
    if any(v["rows_rejected"] for v in source_report["tables"].values()):
        raise ValueError("Real source clean tables contain rejected rows")
    if any(v["excluded_images"] for v in source_report["images"].values()):
        raise ValueError("Real source image inventory contains excluded images")
    paw = pd.read_csv(REAL_SOURCE / "pawpularity_train.csv")
    source_dir = DATA / "petfinder-pawpularity-score" / "train"
    paths = {p.stem: p for p in source_dir.glob("*.jpg")}
    if set(paw.Id) != set(paths):
        raise ValueError("Pawpularity real training image IDs do not exactly match table IDs")

    # Stable random ordering makes the source subset reproducible on later runs.
    ids = sorted(paw.Id.astype(str), key=lambda x: hashlib.sha256(f"{SEED}:{x}".encode()).hexdigest())
    chosen = ids[:SOURCE_COUNT]
    if len(chosen) != SOURCE_COUNT:
        raise ValueError(f"Need {SOURCE_COUNT} source photos, found {len(chosen)}")
    held_out = {pet_id for pet_id in chosen
                if int(hashlib.sha256(f"holdout:{SEED}:{pet_id}".encode()).hexdigest()[:8], 16) % 5 == 0}
    if len(held_out) < SOURCE_COUNT // 6 or len(held_out) > SOURCE_COUNT // 4:
        raise ValueError("Deterministic source split is unexpectedly imbalanced")

    staging = Path(tempfile.mkdtemp(prefix=".training_v2_", dir=DATA))
    try:
        real_dir = staging / "real"
        synthetic_dir = staging / "synthetic_quality_v1"
        (real_dir / "tables").mkdir(parents=True)
        (synthetic_dir / "images").mkdir(parents=True)
        for filename in sorted(p.name for p in REAL_SOURCE.glob("*.csv")):
            shutil.copy2(REAL_SOURCE / filename, real_dir / "tables" / filename)
        shutil.copy2(REAL_SOURCE / "integrity_report.json", real_dir / "source_integrity_report.json")
        shutil.copy2(REAL_SOURCE / "image_manifest.csv", real_dir / "image_manifest.csv")
        real_hashes = {p.name: sha256(p) for p in (real_dir / "tables").glob("*.csv")}
        (real_dir / "source_manifest.json").write_text(json.dumps({
            "dataset_version": "real_v2", "source_dataset": "PetFinder adoption prediction + Pawpularity competition data",
            "source_policy": "competition starter data; no live website scraping; original images remain in data/",
            "source_clean_folder": str(REAL_SOURCE.relative_to(ROOT)),
            "sha256_clean_csvs": real_hashes,
            "image_manifest_sha256": sha256(real_dir / "image_manifest.csv"),
            "targets": {"adoption": "AdoptionSpeed integer 0..4; long_stay = AdoptionSpeed >= 3",
                        "pawpularity": "Pawpularity integer 1..100; twelve source image flags are 0/1"},
        }, indent=2) + "\n", encoding="utf-8")
        (real_dir / "README.md").write_text(
            "# Real training data v2\n\nThis folder contains verified clean copies of the local competition tables, their source integrity report, and the real-image manifest. Photo files remain at their original relative paths under `data/`; the manifest records dimensions, hashes, and duplicate groups. The dataset is local competition data and must not be redistributed.\n",
            encoding="utf-8")

        rng = random.Random(SEED)
        records = []
        labels_by_id = paw.set_index("Id")
        for order, pet_id in enumerate(chosen):
            src = paths[pet_id]
            source_hash = sha256(src)
            split = "validation" if pet_id in held_out else "train"
            base = base_image(src)
            base_labels = {c: int(labels_by_id.loc[pet_id, c]) for c in
                           ("Blur", "Occlusion", "Info", "Collage")}
            for condition in CONDITIONS:
                local_rng = random.Random(f"{SEED}:{pet_id}:{condition}")
                generated, params = make_variant(base, condition, local_rng)
                name = f"{pet_id}__{condition}.jpg"
                out_path = synthetic_dir / "images" / name
                output_hash = save_image(generated, out_path)
                targets = dict(base_labels)
                forced_target = {"blur": "Blur", "occlusion": "Occlusion",
                                 "info_overlay": "Info", "collage": "Collage"}.get(condition)
                if forced_target:
                    targets[forced_target] = 1
                records.append({"sample_id": name[:-4], "image_path": f"images/{name}",
                    "source_id": pet_id, "source_path": src.relative_to(ROOT).as_posix(),
                    "source_sha256": source_hash, "output_sha256": output_hash,
                    "source_group": pet_id, "partition": split, "condition": condition,
                    "synthetic_class_target": condition, "blur_target": targets["Blur"],
                    "occlusion_target": targets["Occlusion"], "info_target": targets["Info"],
                    "collage_target": targets["Collage"], "rng_seed": SEED,
                    "transform": json.dumps(params, sort_keys=True),
                    "width": IMAGE_SIZE, "height": IMAGE_SIZE, "source_order": order})
        manifest = pd.DataFrame(records)
        if len(manifest) != SOURCE_COUNT * len(CONDITIONS):
            raise ValueError("Unexpected synthetic sample count")
        if manifest.groupby("source_group").partition.nunique().max() != 1:
            raise ValueError("A source image crossed the train/validation boundary")
        if manifest.output_sha256.duplicated().any():
            raise ValueError("Synthetic outputs contain exact duplicate image bytes")
        manifest.to_csv(synthetic_dir / "manifest.csv", index=False, encoding="utf-8")
        split_counts = manifest.groupby(["partition", "condition"]).size().unstack(fill_value=0).to_dict(orient="index")
        audit = {"dataset_version": "synthetic_quality_v1", "seed": SEED,
            "source_dataset": "Pawpularity real training photos only",
            "source_count": SOURCE_COUNT, "source_holdout_count": len(held_out),
            "source_train_count": SOURCE_COUNT - len(held_out), "samples": len(manifest),
            "images_written": len(manifest), "invalid_images": 0,
            "condition_counts": manifest.condition.value_counts().sort_index().to_dict(),
            "partition_condition_counts": split_counts,
            "source_groups_crossing_partitions": 0,
            "synthetic_target_note": "targets describe controlled image condition; they are not adoption or Pawpularity labels",
            "manifest_sha256": sha256(synthetic_dir / "manifest.csv"),
            "source_files": int(manifest.source_path.nunique()),
            "all_output_hashes_unique": True}
        (synthetic_dir / "integrity_report.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        (synthetic_dir / "README.md").write_text(
            "# Synthetic photo-quality training data v1\n\nGenerated from real Pawpularity training photos only. Each source has one clean view and controlled blur, occlusion, information-overlay, and collage variants. The split is assigned to the source before generation, so all five variants remain together. The four labels describe the applied transformation and are not human-validated ratings. Do not use these labels as Pawpularity or adoption-speed targets. `manifest.csv` records parent and output SHA-256, transformation parameters, target, and partition.\n",
            encoding="utf-8")
        os.replace(staging, OUTPUT)
        print(json.dumps({"real_dataset": str(OUTPUT / "real"), "synthetic_dataset": str(OUTPUT / "synthetic_quality_v1"),
                          "synthetic_audit": audit}, indent=2))
    except Exception:
        if staging.exists() and staging.parent.resolve() == DATA.resolve():
            shutil.rmtree(staging, ignore_errors=True)
        raise


if __name__ == "__main__":
    main()
