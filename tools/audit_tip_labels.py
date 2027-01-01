"""Audit real Pawpularity retake-tip label quality without modifying source data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "training_v2" / "real"
OUT = ROOT / "data" / "review" / "synthetic_quality_v2_nested" / "label_audit.json"
TARGETS = ["Blur", "Occlusion", "Info", "Collage"]
RELATED = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Human"]


def main() -> None:
    table = pd.read_csv(REAL / "tables" / "pawpularity_train.csv", dtype={"Id": str})
    groups = pd.read_csv(REAL / "near_duplicate_groups.csv", dtype={"Id": str, "near_duplicate_group": str})
    if table.Id.duplicated().any() or groups.Id.duplicated().any() or set(table.Id) != set(groups.Id):
        raise ValueError("IDs do not form a one-to-one match between labels and group manifest")
    frame = table.merge(groups, on="Id", validate="one_to_one")
    for target in TARGETS:
        if frame[target].isna().any() or not set(frame[target].unique()) <= {0, 1}:
            raise ValueError(f"Invalid binary target: {target}")
    counts = frame[TARGETS].sum().astype(int)
    prevalence = (counts / len(frame)).to_dict()
    cooccurrence = {}
    for target in TARGETS:
        positives = frame[target].eq(1)
        cooccurrence[target] = {
            "positive_count": int(positives.sum()),
            "prevalence": float(prevalence[target]),
            "other_target_rate_given_positive": {
                other: float(frame.loc[positives, other].mean()) for other in TARGETS if other != target
            },
        }
    flags = TARGETS + RELATED
    correlations = frame[flags + ["Pawpularity"]].corr(method="spearman").loc[TARGETS, RELATED + ["Pawpularity"]]
    pairs = []
    group_sizes = frame.groupby("near_duplicate_group").size()
    for group_id in group_sizes[group_sizes > 1].index:
        rows = frame.loc[frame.near_duplicate_group.eq(group_id)].sort_values("Id")
        if len(rows) != 2:
            raise ValueError(f"Expected pairs only for near-duplicate group {group_id}")
        a, b = rows.iloc[0], rows.iloc[1]
        changed = [target for target in TARGETS if int(a[target]) != int(b[target])]
        pairs.append({"group": str(group_id), "ids": [str(a.Id), str(b.Id)], "different_tip_labels": changed,
                      "pawpularity_delta": int(a.Pawpularity) - int(b.Pawpularity)})
    label_combinations = frame.groupby(TARGETS, dropna=False).size().reset_index(name="count")
    report = {
        "rows": int(len(frame)), "unique_groups": int(frame.near_duplicate_group.nunique()),
        "duplicate_groups": int((group_sizes > 1).sum()), "binary_target_validation": "passed",
        "targets": cooccurrence,
        "label_combination_counts": [dict(zip(TARGETS + ["count"], [int(v) for v in row]))
                                     for row in label_combinations.itertuples(index=False, name=None)],
        "spearman_correlations_with_other_tags_and_pawpularity": {
            label: {column: (None if pd.isna(value) else float(value)) for column, value in row.items()}
            for label, row in correlations.iterrows()},
        "near_duplicate_pair_disagreements": {
            "pair_count": len(pairs),
            "pairs_with_any_tip_label_difference": sum(bool(pair["different_tip_labels"]) for pair in pairs),
            "different_pair_counts_by_target": {target: sum(target in pair["different_tip_labels"] for pair in pairs)
                                                for target in TARGETS},
            "pairs": pairs,
        },
        "interpretation_limits": [
            "Near-duplicate disagreement is an audit lead, not proof of annotation error: framing or image edits may change the correct label.",
            "The Pawpularity competition labels do not include annotator identity, adjudication, or confidence, so inter-rater reliability cannot be estimated.",
            "Correlations are descriptive and must not be treated as causal evidence or used to relabel data.",
        ],
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT.relative_to(ROOT)), "rows": len(frame),
                      "prevalence": prevalence,
                      "duplicate_pairs": len(pairs),
                      "pair_tip_disagreements": report["near_duplicate_pair_disagreements"]["different_pair_counts_by_target"]}, indent=2))


if __name__ == "__main__":
    main()
