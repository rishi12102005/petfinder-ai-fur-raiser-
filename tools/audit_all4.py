"""Read-only archive checks plus paired shelter evaluation on the same active stays."""
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score, brier_score_loss
from tools.all4_lever1_browser_survival import encode_browser_matrix

ROOT = Path(__file__).resolve().parents[1]/"data/review"
ARCHIVE = ROOT/"best_model_2026-12-29_all4_apache2"
PACK = ARCHIVE/"browser_ready_models_all4_apache2_98mb"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def replay(trees, x, names):
    uses = Counter()
    def walk(node, ids):
        if not isinstance(node, dict):
            logits[ids] += node
            return
        col = node["f"]
        uses[names[col]] += 1
        # Keep double-precision thresholds between adjacent float32 inputs.
        v = x[ids, col].astype(np.float64, copy=False)
        left = np.where(np.isnan(v), bool(node["d"]), v <= node["t"])
        walk(node["l"], ids[left])
        walk(node["r"], ids[~left])
    logits = np.zeros(len(x))
    for tree in trees:
        walk(tree, np.arange(len(x)))
    return expit(logits), uses


def main():
    manifest = read(ARCHIVE/"BEST_MODEL_MANIFEST.json")
    for entry in manifest["files"]:
        path = ARCHIVE/entry["path"]
        assert path.resolve().is_relative_to(ARCHIVE.resolve())
        assert path.stat().st_size == entry["bytes"]
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == entry["sha256"]
    fusion = read(PACK/"adoption_fusion_browser_v2.json")
    cols = fusion["feature_names"]
    _, uses = replay(fusion["trees"], np.zeros((1, len(cols))), cols)
    report = read(ARCHIVE/"offline_teachers/lever1_survival_report.json")
    model = read(PACK/"shelter_survival_day0_14.json")
    df = pd.read_parquet(ROOT/"track2_loso_shelter/unified_8_shelters.parquet")
    yr = df.shelter.map(report["test_years"])
    later = df.loc[df.year > yr].groupby("shelter", observed=True).size().to_dict()
    df = df.loc[df.year == yr].reset_index(drop=True)
    assert len(df) == report["future_test_n"]
    x, names = encode_browser_matrix(df)
    assert names == model["feature_names"]
    output = dict(later_rows=later, fusion_splits=uses, active={})
    for key, landmark in model["landmarks"].items():
        mask = df.days >= landmark["day"]
        if not landmark["day"]:
            baseline, _ = replay(landmark["trees"], x, names)
        p, _ = replay(landmark["trees"], x[mask], names)
        y = df.loc[mask, "not_adopted_30d"].to_numpy()
        def evaluate(q):
            return dict(auc=roc_auc_score(y, q), brier=brier_score_loss(y, q),
                        accuracy=float(np.mean((q >= .5) == y)))
        sites = df.loc[mask, "shelter"].to_numpy()
        by_site = {}
        for site in np.unique(sites):
            take = sites == site
            if np.unique(y[take]).size == 2:
                by_site[site] = [int(take.sum()), roc_auc_score(y[take], p[take])]
        output["active"][key] = dict(n=len(y), frozen=evaluate(baseline[mask]),
                                    updated=evaluate(p), by_site=by_site)
        print(key, len(y), evaluate(baseline[mask]), evaluate(p))
    print("Later rows", later, "Visual splits", {k:v for k,v in uses.items() if "vis" in k})
    (ROOT/"all4_breakthrough/paired_audit.json").write_text(json.dumps(output, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
