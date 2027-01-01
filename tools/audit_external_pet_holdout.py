"""Check the reserved Oxford pet test split against Pawpularity for near-duplicate leakage."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PACK = DATA / "external" / "oxford_iiit_pet_v1"
THRESHOLD = 0.97


def thumbnail(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB").resize((224, 224), Image.Resampling.BOX)
        x = np.asarray(image, dtype=np.float32)[::14, ::14].mean(axis=2).reshape(-1)
    x -= x.mean()
    x /= np.linalg.norm(x) + 1e-6
    return x


def main() -> None:
    template = pd.read_csv(PACK / "fresh_test_label_template.csv", dtype={"image_id": str})
    paw_root = DATA / "petfinder-pawpularity-score" / "train"
    paw_paths = sorted(paw_root.glob("*.jpg"))
    ox_paths = [PACK / row.image_relpath for row in template.itertuples()]
    paw_ids = [path.stem for path in paw_paths]
    ox_ids = template.image_id.tolist()
    paw = np.stack([thumbnail(p) for p in paw_paths])
    ox = np.stack([thumbnail(p) for p in ox_paths])
    parent = np.arange(len(ox), dtype=np.int32)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    cross_pairs, internal_pairs = [], []
    for start in range(0, len(ox), 128):
        sims = ox[start:start + 128] @ paw.T
        rr, cc = np.where(sims > THRESHOLD)
        for r, c in zip(rr, cc):
            cross_pairs.append({"oxford_id": ox_ids[start + int(r)], "paw_train_id": paw_ids[int(c)],
                                "cosine": float(sims[r, c])})
        same = ox[start:start + 128] @ ox.T
        rr, cc = np.where(same > THRESHOLD)
        for r, c in zip(rr, cc):
            a, b = start + int(r), int(c)
            if b > a:
                union(a, b)
                internal_pairs.append({"id_a": ox_ids[a], "id_b": ox_ids[b], "cosine": float(same[r, c])})
    roots = [find(i) for i in range(len(ox))]
    root_name = {root: min(ox_ids[i] for i, value in enumerate(roots) if value == root) for root in set(roots)}
    groups = [root_name[value] for value in roots]
    group_frame = pd.DataFrame({"image_id": ox_ids, "external_near_duplicate_group": groups})
    group_path = PACK / "fresh_test_near_duplicate_groups.csv"
    group_frame.to_csv(group_path, index=False)
    report = {
        "threshold": THRESHOLD, "comparison": "Oxford official test split vs Pawpularity training photos",
        "oxford_test_images": len(ox_ids), "paw_training_images": len(paw_ids),
        "cross_dataset_near_duplicate_pair_count": len(cross_pairs),
        "cross_dataset_near_duplicate_pairs": cross_pairs,
        "within_oxford_test_near_duplicate_pair_count": len(internal_pairs),
        "within_oxford_test_near_duplicate_pairs": internal_pairs,
        "external_test_group_count": int(group_frame.external_near_duplicate_group.nunique()),
        "group_manifest": group_path.name,
        "promotion_eligibility": "No cross-training near duplicates found" if not cross_pairs else "Exclude matched Oxford images before any held-out evaluation",
    }
    (PACK / "near_duplicate_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["oxford_test_images", "paw_training_images",
        "cross_dataset_near_duplicate_pair_count", "within_oxford_test_near_duplicate_pair_count",
        "external_test_group_count", "promotion_eligibility"]}, indent=2))


if __name__ == "__main__":
    main()
