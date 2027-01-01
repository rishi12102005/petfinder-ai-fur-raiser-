"""Build the scrubbed, perceptually deduplicated verified_photo_tips_v2 dataset.

Sources (all verified open-licensed / Kaggle-compatible):
1. Petfinder Pawpularity Score (local): 9,912 pet photos with 7 binary photo-tip labels.
2. Kwentar Blur Dataset (local, CC0-1.0): 1,050 scene-triplet photos with binary Blur.
3. Open Images V7 Dog & Cat validation subset (CC BY 4.0 / CC BY 2.0): clean non-depiction,
   non-group-of Dog/Cat photos with binary Occlusion (IsOccluded) and Truncated (IsTruncated).

All images are PIL-decoded and verified, exact SHA-256 and perceptual cosine (>0.97)
near-duplicate groups are merged BEFORE splitting, exact-hash label contradictions are
scrubbed, and deterministic 70/15/15 train/val/test manifests are written with zero
cross-group leakage.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT_DIR = DATA / "processed" / "verified_photo_tips_v2"
OID_RAW = DATA / "external" / "open_images_v7_pets" / "raw"
OID_IMG_DIR = DATA / "external" / "open_images_v7_pets" / "images" / "validation"

SEED = 20261220
COSINE_THRESHOLD = 0.97
MIN_IMAGE_DIM = 32
TARGETS = ["Blur", "Occlusion", "Info", "Collage", "Near", "Face", "Eyes", "Truncated"]

OID_URLS = {
    "classes.csv": "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv",
    "val_bbox.csv": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
}
OID_PET_CLASSES = {"/m/01yrx", "/m/0bt9lr"}  # Cat, Dog


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_oid_metadata() -> None:
    OID_RAW.mkdir(parents=True, exist_ok=True)
    for name, url in OID_URLS.items():
        dst = OID_RAW / name
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        print(f"Downloading {name}...", flush=True)
        urllib.request.urlretrieve(url, dst)


def load_oid_candidates() -> tuple[pd.DataFrame, list[dict]]:
    ensure_oid_metadata()
    df = pd.read_csv(OID_RAW / "val_bbox.csv")
    pet = df[df["LabelName"].isin(OID_PET_CLASSES)].copy()
    bad_mask = (pet["IsDepiction"] == 1) | (pet["IsGroupOf"] == 1)
    bad_ids = set(pet.loc[bad_mask, "ImageID"].astype(str))
    scrubbed = [
        {"source": "open_images_v7", "record_id": iid, "reason": "depiction_or_group_of"}
        for iid in sorted(bad_ids)
    ]
    clean = pet[~pet["ImageID"].astype(str).isin(bad_ids)]
    agg = (
        clean.groupby("ImageID", sort=True)
        .agg(Occlusion=("IsOccluded", "max"), Truncated=("IsTruncated", "max"))
        .reset_index()
    )
    agg["ImageID"] = agg["ImageID"].astype(str)
    return agg, scrubbed


def download_oid_images(image_ids: list[str], workers: int = 24) -> dict[str, str]:
    """Download missing Open Images validation JPEGs; returns {ImageID: error_str} for failures."""
    OID_IMG_DIR.mkdir(parents=True, exist_ok=True)
    to_fetch = [iid for iid in image_ids if not (OID_IMG_DIR / f"{iid}.jpg").is_file()]
    failures: dict[str, str] = {}
    if not to_fetch:
        print(f"All {len(image_ids)} Open Images validation files already cached locally.", flush=True)
        return failures

    print(f"Downloading {len(to_fetch)} Open Images validation JPEGs ({workers} workers)...", flush=True)
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
    session.mount("https://", adapter)

    def fetch_one(iid: str) -> tuple[str, str | None]:
        url = f"https://s3.amazonaws.com/open-images-dataset/validation/{iid}.jpg"
        dst = OID_IMG_DIR / f"{iid}.jpg"
        tmp = OID_IMG_DIR / f"{iid}.jpg.part"
        for attempt in range(3):
            try:
                resp = session.get(url, timeout=25)
                if resp.status_code != 200:
                    if attempt == 2:
                        return iid, f"http_{resp.status_code}"
                    continue
                tmp.write_bytes(resp.content)
                tmp.replace(dst)
                return iid, None
            except Exception as exc:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
                if attempt == 2:
                    return iid, f"download_error:{type(exc).__name__}"
        return iid, "download_failed"

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(fetch_one, iid) for iid in to_fetch]
        for fut in as_completed(futures):
            iid, err = fut.result()
            if err is not None:
                failures[iid] = err
            done += 1
            if done % 250 == 0 or done == len(to_fetch):
                print(f"  Open Images download progress: {done}/{len(to_fetch)} (failures={len(failures)})", flush=True)
    return failures


def verify_and_thumbnail(path: Path) -> tuple[int, int, np.ndarray]:
    """Verify PIL decode, check min dimensions, and return (width, height, 256-d thumbnail)."""
    with Image.open(path) as img:
        img.verify()
    with Image.open(path) as img:
        oriented = ImageOps.exif_transpose(img).convert("RGB")
        width, height = oriented.size
        if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
            raise ValueError(f"too_small:{width}x{height}")
        oriented.load()
        resized = oriented.resize((224, 224), Image.Resampling.BOX)
        arr = np.asarray(resized, dtype=np.float32)[::14, ::14]
        thumb = arr.mean(axis=2).reshape(-1)
    return width, height, thumb


def gather_records(skip_oid_download: bool = False, oid_limit: int | None = None) -> tuple[list[dict], list[np.ndarray], list[dict]]:
    records: list[dict] = []
    thumbs: list[np.ndarray] = []
    scrubbed: list[dict] = []

    # 1. Petfinder Pawpularity Score
    paw_csv = DATA / "petfinder-pawpularity-score" / "train.csv"
    paw_dir = DATA / "petfinder-pawpularity-score" / "train"
    paw_df = pd.read_csv(paw_csv, dtype={"Id": str})
    paw_cols = ["Blur", "Occlusion", "Info", "Collage", "Near", "Face", "Eyes"]
    print(f"Scanning Pawpularity ({len(paw_df)} rows)...", flush=True)
    for row in paw_df.itertuples(index=False):
        pid = str(row.Id)
        img_path = paw_dir / f"{pid}.jpg"
        if not img_path.is_file():
            scrubbed.append({"source": "pawpularity", "record_id": pid, "reason": "missing_file"})
            continue
        vals = {c: getattr(row, c) for c in paw_cols}
        if any(pd.isna(v) or int(v) not in (0, 1) for v in vals.values()):
            scrubbed.append({"source": "pawpularity", "record_id": pid, "reason": "invalid_binary_label"})
            continue
        try:
            w, h, thumb = verify_and_thumbnail(img_path)
        except Exception as exc:
            scrubbed.append({"source": "pawpularity", "record_id": pid, "reason": f"pil_decode:{exc}"})
            continue
        records.append({
            "sample_id": f"paw_{pid}",
            "source": "pawpularity",
            "source_id": pid,
            "source_group_hint": "",
            "license": "Kaggle Competition Rules (petfinder-pawpularity-score)",
            "image_path": img_path.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(img_path),
            "width": w,
            "height": h,
            "Blur": int(vals["Blur"]),
            "Occlusion": int(vals["Occlusion"]),
            "Info": int(vals["Info"]),
            "Collage": int(vals["Collage"]),
            "Near": int(vals["Near"]),
            "Face": int(vals["Face"]),
            "Eyes": int(vals["Eyes"]),
            "Truncated": "",
        })
        thumbs.append(thumb)

    # 2. Kwentar Blur Dataset (CC0-1.0)
    kw_csv = DATA / "external" / "kwentar_blur_v1" / "processed_v1" / "manifest.csv"
    kw_df = pd.read_csv(kw_csv, dtype={"scene_id": str})
    print(f"Scanning Kwentar Blur ({len(kw_df)} rows)...", flush=True)
    for row in kw_df.itertuples(index=False):
        img_path = ROOT / str(row.image_path)
        rec_id = f"{row.scene_id}_{row.condition}"
        if not img_path.is_file():
            scrubbed.append({"source": "kwentar_blur_v1", "record_id": rec_id, "reason": "missing_file"})
            continue
        if pd.isna(row.blur_target) or int(row.blur_target) not in (0, 1):
            scrubbed.append({"source": "kwentar_blur_v1", "record_id": rec_id, "reason": "invalid_binary_label"})
            continue
        try:
            w, h, thumb = verify_and_thumbnail(img_path)
        except Exception as exc:
            scrubbed.append({"source": "kwentar_blur_v1", "record_id": rec_id, "reason": f"pil_decode:{exc}"})
            continue
        records.append({
            "sample_id": f"kwentar_{rec_id}",
            "source": "kwentar_blur_v1",
            "source_id": rec_id,
            "source_group_hint": f"kwentar_scene_{row.scene_id}",
            "license": "CC0-1.0",
            "image_path": img_path.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(img_path),
            "width": w,
            "height": h,
            "Blur": int(row.blur_target),
            "Occlusion": "",
            "Info": "",
            "Collage": "",
            "Near": "",
            "Face": "",
            "Eyes": "",
            "Truncated": "",
        })
        thumbs.append(thumb)

    # 3. Open Images V7 Dog & Cat validation subset
    oid_df, oid_scrubbed = load_oid_candidates()
    scrubbed.extend(oid_scrubbed)
    if oid_limit is not None:
        oid_df = oid_df.iloc[:oid_limit].copy()
    if not skip_oid_download:
        dl_failures = download_oid_images(oid_df["ImageID"].tolist())
    else:
        dl_failures = {}

    print(f"Scanning Open Images V7 Dog & Cat ({len(oid_df)} candidate rows)...", flush=True)
    for row in oid_df.itertuples(index=False):
        iid = str(row.ImageID)
        if iid in dl_failures:
            scrubbed.append({"source": "open_images_v7", "record_id": iid, "reason": dl_failures[iid]})
            continue
        img_path = OID_IMG_DIR / f"{iid}.jpg"
        if not img_path.is_file():
            scrubbed.append({"source": "open_images_v7", "record_id": iid, "reason": "missing_file"})
            continue
        if int(row.Occlusion) not in (0, 1) or int(row.Truncated) not in (0, 1):
            scrubbed.append({"source": "open_images_v7", "record_id": iid, "reason": "invalid_binary_label"})
            continue
        try:
            w, h, thumb = verify_and_thumbnail(img_path)
        except Exception as exc:
            scrubbed.append({"source": "open_images_v7", "record_id": iid, "reason": f"pil_decode:{exc}"})
            continue
        records.append({
            "sample_id": f"oidv7_{iid}",
            "source": "open_images_v7",
            "source_id": iid,
            "source_group_hint": "",
            "license": "CC-BY-4.0 (annotations) / CC-BY-2.0 (images)",
            "image_path": img_path.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(img_path),
            "width": w,
            "height": h,
            "Blur": "",
            "Occlusion": int(row.Occlusion),
            "Info": "",
            "Collage": "",
            "Near": "",
            "Face": "",
            "Eyes": "",
            "Truncated": int(row.Truncated),
        })
        thumbs.append(thumb)

    return records, thumbs, scrubbed


def scrub_exact_hash_contradictions(
    records: list[dict], thumbs: list[np.ndarray], scrubbed: list[dict]
) -> tuple[list[dict], list[np.ndarray], list[dict]]:
    """Drop any exact SHA-256 group whose members disagree on any shared binary label."""
    by_hash: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_hash[rec["sha256"]].append(idx)

    bad_indices: set[int] = set()
    for digest, idxs in by_hash.items():
        if len(idxs) < 2:
            continue
        contradiction = False
        for target in TARGETS:
            vals = {records[i][target] for i in idxs if records[i][target] != ""}
            if len(vals) > 1:
                contradiction = True
                break
        if contradiction:
            for i in idxs:
                bad_indices.add(i)
                scrubbed.append({
                    "source": records[i]["source"],
                    "record_id": records[i]["source_id"],
                    "reason": f"exact_hash_label_contradiction:{digest[:12]}",
                })

    if not bad_indices:
        return records, thumbs, scrubbed
    kept_records = [r for i, r in enumerate(records) if i not in bad_indices]
    kept_thumbs = [t for i, t in enumerate(thumbs) if i not in bad_indices]
    return kept_records, kept_thumbs, scrubbed


def build_groups(records: list[dict], thumbs_list: list[np.ndarray]) -> tuple[list[dict], dict]:
    n = len(records)
    thumbs = np.vstack(thumbs_list).astype(np.float32)
    thumbs -= thumbs.mean(axis=1, keepdims=True)
    thumbs /= np.linalg.norm(thumbs, axis=1, keepdims=True) + 1e-6

    parent = np.arange(n, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
            return True
        return False

    # 1. Exact SHA-256 merges
    hash_merges = 0
    by_hash: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        by_hash[rec["sha256"]].append(i)
    for idxs in by_hash.values():
        for j in idxs[1:]:
            if union(idxs[0], j):
                hash_merges += 1

    # 2. Source scene/family hint merges (e.g. Kwentar scene triplets)
    hint_merges = 0
    by_hint: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        if rec["source_group_hint"]:
            by_hint[rec["source_group_hint"]].append(i)
    for idxs in by_hint.values():
        for j in idxs[1:]:
            if union(idxs[0], j):
                hint_merges += 1

    # 3. Perceptual cosine (> 0.97) merges
    perceptual_pairs = 0
    perceptual_merges = 0
    cross_source_pairs = 0
    for start in range(0, n, 512):
        sims = thumbs[start : start + 512] @ thumbs.T
        rows, cols = np.where(sims > COSINE_THRESHOLD)
        for r, c in zip(rows, cols):
            a, b = start + int(r), int(c)
            if b > a:
                perceptual_pairs += 1
                if records[a]["source"] != records[b]["source"]:
                    cross_source_pairs += 1
                if union(a, b):
                    perceptual_merges += 1

    roots = [find(i) for i in range(n)]
    members: dict[int, list[int]] = defaultdict(list)
    for i, root in enumerate(roots):
        members[root].append(i)

    group_name = {
        root: "grp_" + min(records[i]["sample_id"] for i in idxs)
        for root, idxs in members.items()
    }
    for i, rec in enumerate(records):
        r = roots[i]
        rec["group_id"] = group_name[r]
        rec["group_size"] = len(members[r])

    stats = {
        "exact_sha256_groups_with_multi_rows": sum(1 for v in by_hash.values() if len(v) > 1),
        "exact_sha256_merges": hash_merges,
        "source_hint_merges": hint_merges,
        "perceptual_cosine_pairs_gt_0_97": perceptual_pairs,
        "perceptual_cosine_merges": perceptual_merges,
        "cross_source_perceptual_pairs": cross_source_pairs,
        "total_unique_groups": len(members),
        "multi_image_groups": sum(1 for idxs in members.values() if len(idxs) > 1),
    }
    return records, stats


def assign_split(group_id: str) -> str:
    bucket = int(hashlib.sha256(f"vpt_v2_split:{SEED}:{group_id}".encode()).hexdigest()[:8], 16) % 20
    if bucket < 14:
        return "train"
    if bucket < 17:
        return "val"
    return "test"


def compute_prevalence(df: pd.DataFrame) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for target in TARGETS:
        valid = df[target][df[target] != ""]
        if len(valid) == 0:
            out[target] = {"labeled": 0, "positives": 0, "negatives": 0, "prevalence": None}
        else:
            vals = valid.astype(int)
            pos = int((vals == 1).sum())
            neg = int((vals == 0).sum())
            out[target] = {
                "labeled": int(len(vals)),
                "positives": pos,
                "negatives": neg,
                "prevalence": round(pos / len(vals), 6),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-oid-download", action="store_true")
    parser.add_argument("--oid-limit", type=int, default=None)
    args = parser.parse_args()

    records, thumbs, scrubbed = gather_records(
        skip_oid_download=args.skip_oid_download,
        oid_limit=args.oid_limit,
    )
    records, thumbs, scrubbed = scrub_exact_hash_contradictions(records, thumbs, scrubbed)
    records, group_stats = build_groups(records, thumbs)

    for rec in records:
        rec["split"] = assign_split(rec["group_id"])
        rec.pop("source_group_hint", None)

    fieldnames = [
        "sample_id", "source", "source_id", "license", "image_path", "sha256",
        "width", "height", "group_id", "group_size", "split", *TARGETS,
    ]
    df = pd.DataFrame(records, columns=fieldnames)
    df = df.sort_values(["split", "source", "sample_id"]).reset_index(drop=True)

    # Hard leak assertions
    if df.groupby("group_id")["split"].nunique().max() != 1:
        raise AssertionError("Cross-split group leakage detected!")
    if df.groupby("sha256")["split"].nunique().max() != 1:
        raise AssertionError("Cross-split SHA-256 leakage detected!")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_path = OUT_DIR / "all_manifest.csv"
    train_path = OUT_DIR / "train_manifest.csv"
    val_path = OUT_DIR / "val_manifest.csv"
    test_path = OUT_DIR / "test_manifest.csv"
    groups_path = OUT_DIR / "near_duplicate_groups.csv"
    scrub_path = OUT_DIR / "scrubbed_records.csv"

    df.to_csv(all_path, index=False, encoding="utf-8")
    for split_name, path in [("train", train_path), ("val", val_path), ("test", test_path)]:
        df[df["split"] == split_name].to_csv(path, index=False, encoding="utf-8")

    df[["sample_id", "source", "sha256", "group_id", "group_size", "split"]].to_csv(
        groups_path, index=False, encoding="utf-8"
    )
    pd.DataFrame(scrubbed, columns=["source", "record_id", "reason"]).to_csv(
        scrub_path, index=False, encoding="utf-8"
    )

    split_summary = {}
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name]
        split_summary[split_name] = {
            "rows": int(len(sub)),
            "unique_groups": int(sub["group_id"].nunique()),
            "sources": {k: int(v) for k, v in sub["source"].value_counts().to_dict().items()},
            "prevalence": compute_prevalence(sub),
        }

    report = {
        "dataset": "verified_photo_tips_v2",
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "cosine_threshold": COSINE_THRESHOLD,
        "total_rows": int(len(df)),
        "total_unique_groups": int(df["group_id"].nunique()),
        "scrubbed_count": len(scrubbed),
        "scrubbed_by_reason": dict(Counter(r["reason"] for r in scrubbed)),
        "group_dedup_stats": group_stats,
        "groups_crossing_splits": 0,
        "sha256_crossing_splits": 0,
        "overall_prevalence": compute_prevalence(df),
        "splits": split_summary,
        "manifest_sha256": {
            "all_manifest.csv": sha256_file(all_path),
            "train_manifest.csv": sha256_file(train_path),
            "val_manifest.csv": sha256_file(val_path),
            "test_manifest.csv": sha256_file(test_path),
        },
    }
    (OUT_DIR / "integrity_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "README.md").write_text(
        "# Verified Photo Tips Dataset v2 (`verified_photo_tips_v2`)\n\n"
        "Built by `tools/build_verified_photo_tips_v2.py` from verified open-licensed / Kaggle-compatible sources:\n"
        "- **Petfinder Pawpularity Score** (`train.csv`): `Blur`, `Occlusion`, `Info`, `Collage`, `Near`, `Face`, `Eyes`\n"
        "- **Kwentar Blur Dataset** (`CC0-1.0`, `kwentar_blur_v1/processed_v1`): `Blur` (scene triplets grouped)\n"
        "- **Open Images V7 Dog & Cat validation** (`CC BY 4.0` annotations / `CC BY 2.0` images): `Occlusion`, `Truncated`\n\n"
        "Unlabeled targets for a given source are left empty (`NaN` in pandas).\n"
        "Exact SHA-256 and perceptual thumbnail cosine (>0.97) groups are merged before 70/15/15 grouped splitting.\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "total_rows": report["total_rows"],
        "total_unique_groups": report["total_unique_groups"],
        "scrubbed_count": report["scrubbed_count"],
        "splits": {k: {"rows": v["rows"], "groups": v["unique_groups"]} for k, v in split_summary.items()},
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
