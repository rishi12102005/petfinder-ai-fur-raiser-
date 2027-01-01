"""Offline audit only. Never use outcome-derived flags for training."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def main():
    root = Path("data/review")
    out = root / "shared_error_review"
    out.mkdir(exist_ok=True)
    a = np.load(root / "v9/routes/oof.npz")
    b = np.load(root / "v11/oof.npz")
    for key in ("pet", "folds"):
        np.testing.assert_array_equal(a[key], b[key])
    d = pd.read_csv("data/petfinder-adoption-prediction/train/train.csv").set_index("PetID").loc[a["pet"]]
    assert d.index.is_unique and d.AdoptionSpeed.isin(range(5)).all()
    y = d.AdoptionSpeed.ge(3)
    p, q = a["gallery_gallery"], b["publication"]
    assert np.isfinite([p, q]).all()
    wrong = y.ne(p >= .5)
    shared = wrong & y.ne(q >= .5)
    text = d.Description.fillna("").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    status = text.str.contains(r"\b(?:already adopted|has been adopted|have been adopted|found a home|successfully adopted|sudah diambil|telah diambil)\b")
    groups = y.groupby([d.RescuerID, text])
    conflict = text.str.len().ge(60) & groups.transform("nunique").gt(1)
    flags = {"all": y | ~y, "status_phrase": status, "mixed_same_rescuer_text": conflict,
             "multi_pet": d.Quantity.gt(1), "near_cutoff": abs(p-.5) <= .1,
             "high_confidence": abs(p-.5) >= .3, "either_text_flag": status | conflict}
    flags.update({f"speed_{i}": d.AdoptionSpeed.eq(i) for i in range(5)})
    result = {}
    for name, mask in flags.items():
        result[name] = dict(n=int(mask.sum()), errors=int((mask & wrong).sum()),
                            shared=int((mask & shared).sum()), shared_fn=int((mask & shared & y).sum()))
    # Optimistic in-sample bound over all global cutoffs, including tied scores.
    gain = (2 * y.astype(int) - 1).groupby(p).sum().sort_index(ascending=False).cumsum()
    result["oracle_correct"] = int((~y).sum() + max(0, gain.max()))
    print(json.dumps(result))
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    # Blind review with correctly classified controls. Preserve any prior annotations.
    key = pd.DataFrame(dict(shared=shared, speed=d.AdoptionSpeed, v9=p, v11=q,
                            status=status, mixed=conflict))
    eligible = shared | (~wrong & y.eq(q >= .5))
    sample = key[eligible].groupby(["shared", "speed"]).sample(n=20, random_state=29).sample(frac=1, random_state=31)
    sample.to_csv(out / "private_key.csv")
    template = out / "review_template.csv"
    if not template.exists():
        pd.DataFrame(index=sample.index, columns=["publication_verified", "day30_verified",
                     "placement_day", "competing_exit", "source_reference"]).to_csv(template)


if __name__ == "__main__":
    main()
