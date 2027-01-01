"""Build the same thumbnail-cosine near-duplicate groups used by the Pawpularity notebook."""
from __future__ import annotations

import hashlib
import json
import ast
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "training_v2" / "real" / "near_duplicate_groups.csv"
SEEDS = (20261220, 20261221)
THRESHOLD = 0.97


def split(group_id: str, seed: int) -> str:
    value = int(hashlib.sha256(f"holdout:{seed}:{group_id}".encode()).hexdigest()[:8], 16) % 5
    return "validation" if value == 0 else "train"


def main():
    table = pd.read_csv(DATA / "processed" / "cleaned_v1" / "pawpularity_train.csv")
    image_root = DATA / "petfinder-pawpularity-score" / "train"
    paths = {p.stem: p for p in image_root.glob("*.jpg")}
    if len(table) != len(paths) or set(table.Id) != set(paths):
        raise ValueError("Pawpularity IDs do not match the real training image set")
    ordered_ids = table.Id.astype(str).tolist()
    thumbs = np.empty((len(ordered_ids), 16 * 16), dtype=np.float32)
    for i, pet_id in enumerate(ordered_ids):
        with Image.open(paths[pet_id]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB").resize((224, 224), Image.Resampling.BOX)
            x = np.asarray(image, dtype=np.float32)[::14, ::14]
        # Match the notebook: channel-averaged, sampled RGB thumbnail.
        thumb = x.mean(axis=2).reshape(-1)
        thumbs[i] = thumb
        if i and i % 2000 == 0:
            print(f"prepared {i} / {len(ordered_ids)} thumbnails", flush=True)
    thumbs -= thumbs.mean(axis=1, keepdims=True)
    thumbs /= np.linalg.norm(thumbs, axis=1, keepdims=True) + 1e-6
    parent = np.arange(len(ordered_ids), dtype=np.int32)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union(a, b):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    pair_count = 0
    for start in range(0, len(ordered_ids), 256):
        sims = thumbs[start:start + 256] @ thumbs.T
        rows, cols = np.where(sims > THRESHOLD)
        for r, c in zip(rows, cols):
            a, b = start + int(r), int(c)
            if b > a:
                union(a, b)
                pair_count += 1
    roots = [find(i) for i in range(len(ordered_ids))]
    group_members = {}
    for i, root in enumerate(roots):
        group_members.setdefault(root, []).append(i)
    group_id = {root: min(ordered_ids[i] for i in members) for root, members in group_members.items()}
    frame = pd.DataFrame({"Id": ordered_ids, "near_duplicate_group": [group_id[r] for r in roots],
                          "group_size": [len(group_members[r]) for r in roots]})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, index=False)
    source_manifest_path = OUT.parent / "source_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    source_manifest["near_duplicate_group_manifest_sha256"] = hashlib.sha256(OUT.read_bytes()).hexdigest()
    source_manifest_path.write_text(json.dumps(source_manifest, indent=2) + "\n", encoding="utf-8")
    OUT.parent.joinpath("README.md").write_text(
        "# Real training data v2\n\nThis folder contains verified clean copies of the local competition tables, the source integrity report, and the real-image manifest. Photo files remain at their original project-relative paths. `near_duplicate_groups.csv` applies the project notebook's sampled-thumbnail cosine threshold (0.97) to Pawpularity photos and records source-level fold groups. These local competition data are not for redistribution.\n",
        encoding="utf-8")
    split_summary = {}
    for seed in SEEDS:
        assignment = frame.near_duplicate_group.map(lambda g: split(str(g), seed))
        groups_split = pd.DataFrame({"group": frame.near_duplicate_group, "partition": assignment}).drop_duplicates()
        cross = int(groups_split.groupby("group").partition.nunique().gt(1).sum())
        id_assignment = frame.Id.map(lambda pet_id: split(str(pet_id), seed))
        id_split = pd.DataFrame({"group": frame.near_duplicate_group, "partition": id_assignment}).drop_duplicates()
        source_groups_crossing_id_split = int(id_split.groupby("group").partition.nunique().gt(1).sum())
        split_summary[str(seed)] = {"train_rows": int((assignment == "train").sum()),
            "validation_rows": int((assignment == "validation").sum()),
            "multi_image_groups": int((frame.group_size > 1).groupby(frame.near_duplicate_group).any().sum()),
            "near_duplicate_pairs": pair_count, "groups_crossing_partitions": cross,
            "groups_that_crossed_prior_id_split": source_groups_crossing_id_split}
    synthetic_manifest_path = DATA / "training_v2" / "synthetic_quality_v1" / "manifest.csv"
    if synthetic_manifest_path.is_file():
        synthetic = pd.read_csv(synthetic_manifest_path, keep_default_na=False, low_memory=False)
        synthetic["transform"] = synthetic["transform"].map(lambda value: json.dumps(ast.literal_eval(value), sort_keys=True)
            if value else value)
        map_group = dict(zip(frame.Id, frame.near_duplicate_group))
        synthetic["source_group"] = synthetic.source_id.astype(str).map(map_group)
        if synthetic.source_group.isna().any():
            raise ValueError("Synthetic source is missing from the near-duplicate group manifest")
        synthetic["partition"] = synthetic.source_group.map(lambda g: split(str(g), SEEDS[0]))
        if synthetic.groupby("source_group").partition.nunique().max() != 1:
            raise ValueError("Synthetic near-duplicate group crossed the grouped partition")
        synthetic.to_csv(synthetic_manifest_path, index=False, encoding="utf-8")
        synthetic_report_path = synthetic_manifest_path.parent / "integrity_report.json"
        synthetic_report = json.loads(synthetic_report_path.read_text(encoding="utf-8"))
        synthetic_report["near_duplicate_group_manifest"] = str(OUT.relative_to(ROOT))
        synthetic_report["near_duplicate_pairs"] = pair_count
        synthetic_report["near_duplicate_groups"] = int(frame.near_duplicate_group.nunique())
        synthetic_report["source_groups_crossing_partitions"] = 0
        synthetic_report["partition_condition_counts"] = synthetic.groupby(
            ["partition", "condition"]).size().unstack(fill_value=0).to_dict(orient="index")
        synthetic_report["manifest_sha256"] = hashlib.sha256(synthetic_manifest_path.read_bytes()).hexdigest()
        synthetic_report_path.write_text(json.dumps(synthetic_report, indent=2) + "\n", encoding="utf-8")
        synthetic_manifest_path.parent.joinpath("README.md").write_text(
            "# Synthetic photo-quality training data v1\n\nGenerated from real Pawpularity training photos only. Each source has one clean view and controlled blur, occlusion, information-overlay, and collage variants. The source group uses the same thumbnail-cosine threshold (0.97) as the project notebook; every source and near-duplicate family stays in one train/validation partition. The four labels describe the applied transformation and are not human-validated ratings. Do not use these labels as Pawpularity or adoption-speed targets. `manifest.csv` records parent and output SHA-256, transformation parameters, targets, source group, and partition.\n",
            encoding="utf-8")
    report = {"rows": len(frame), "cosine_threshold": THRESHOLD,
              "near_duplicate_pairs": pair_count, "groups": int(frame.near_duplicate_group.nunique()),
              "multi_image_groups": int((frame.group_size > 1).groupby(frame.near_duplicate_group).any().sum()),
              "split_checks": split_summary, "manifest": str(OUT.relative_to(ROOT))}
    (OUT.parent / "near_duplicate_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
