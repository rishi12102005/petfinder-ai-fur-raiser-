"""New photo and rescuer splits for the two-network confirmation, with profile-risk predictions made on them.

Also decides, by rules fixed before the run, whether a rescuer's listing count joins the profile model, and reports
the 100-day target (AdoptionSpeed == 4) beside the 30-day one. One split seed only: no seeds are added later.

Usage: python tools/confirm_splits.py        (CPU only, writes data/review/confirm/)
"""
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/review/confirm"
SPLIT_SEED = 1223
DRAWS = 1000
# Listing count is used only if all four hold
COUNT_MIN_GAIN = 0.005        # ROC-AUC gain, with the 95% interval above zero
COUNT_UNKNOWN_MARGIN = -0.003  # change against today's model when every rescuer appears to have one listing
COUNT_MAX_GAMED = 0.05        # share of listings whose food budget could be raised by misstating the count
CLAIMS = (1, 2, 5, 10, 20)


def notebook_code():
    import nbformat
    book = nbformat.read(ROOT / "notebooks/petfinder_fundraising_model.ipynb", 4)
    return [c.source for c in book.cells if c.cell_type == "code"]


def cell(code, start):
    """The one code cell that holds this text."""
    found = [c for c in code if start in c]
    assert len(found) == 1, (start, len(found))
    return found[0]


def notebook_basics():
    """Data tables, shared feature code and the risk recipe, taken from the notebook itself."""
    code, space = notebook_code(), {"__name__": "notebook"}
    here = Path.cwd()
    os.chdir(ROOT / "notebooks")
    try:
        for block in code[:3]:
            exec(block, space)
        exec(cell(code, "def fit_blend(").split("names = [")[0], space)
        space["adopt_train_path"], space["DATA_ROOT"] = space["adopt_train_path"].resolve(), space["DATA_ROOT"].resolve()
    finally:
        os.chdir(here)
    return code, space


def auc_change(y, new, old, groups):
    from sklearn.metrics import roc_auc_score
    from gate_photo_arm import group_weights
    draws = [roc_auc_score(y, new, sample_weight=w) - roc_auc_score(y, old, sample_weight=w) for w in group_weights(groups)]
    return {"change": roc_auc_score(y, new) - roc_auc_score(y, old), "interval": np.percentile(draws, [2.5, 97.5]).round(5).tolist()}


def main():
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

    OUT.mkdir(parents=True, exist_ok=True)
    code, nb = notebook_basics()
    df, y, rescuers = nb["adopt_df"], nb["y_adopt"], nb["groups"]
    paw = nb["paw_df"]
    paw_groups, old_fold = np.full(len(paw), -1), np.full(len(paw), -1)
    for i in range(5):
        part = np.load(ROOT / f"data/review/final_v5/split_{i}.npz")
        paw_groups[part["idx"]], old_fold[part["idx"]] = part["groups"], i
    assert (paw_groups >= 0).all()

    paw_fold, adopt_fold = np.full(len(paw), -1), np.full(len(df), -1)
    bins = np.minimum(paw["Pawpularity"].to_numpy() // 10, 9)
    for i, (_, va) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SPLIT_SEED).split(paw, bins, paw_groups)):
        paw_fold[va] = i
    for i, (_, va) in enumerate(GroupKFold(5, shuffle=True, random_state=SPLIT_SEED).split(df, groups=rescuers)):
        adopt_fold[va] = i
    for fold, owner in ((paw_fold, paw_groups), (adopt_fold, rescuers)):
        assert (fold >= 0).all() and all(len(set(fold[owner == g])) == 1 for g in np.unique(owner)[:200])

    # The notebook's recipe, with the listing count as one more column when the frame carries it
    plain = nb["build_adoption_features"]
    def with_count(frame, **kw):
        X, vec = plain(frame, **kw)
        if "_count" in frame:
            X = X.copy()
            X["listing_count"] = frame["_count"].to_numpy(float)
        return X, vec
    nb["build_adoption_features"] = with_count
    counted = df.assign(_count=np.minimum(df.groupby("RescuerID")["PetID"].transform("count"), 20))
    slow = (df["AdoptionSpeed"] == 4).to_numpy(int)
    base, count, slow_oof = (np.zeros(len(df)) for _ in range(3))
    claimed = np.zeros((len(CLAIMS), len(df)))
    for i in range(5):
        tr, va = np.flatnonzero(adopt_fold != i), np.flatnonzero(adopt_fold == i)
        assert not set(rescuers[tr]) & set(rescuers[va])
        seed = SPLIT_SEED + i
        base[va] = nb["expit"](nb["fit_blend"](df.iloc[tr], y[tr], seed)(df.iloc[va]))
        slow_oof[va] = nb["expit"](nb["fit_blend"](df.iloc[tr], slow[tr], seed)(df.iloc[va]))
        model = nb["fit_blend"](counted.iloc[tr], y[tr], seed)
        count[va] = nb["expit"](model(counted.iloc[va]))
        for k, n in enumerate(CLAIMS):
            claimed[k, va] = nb["expit"](model(counted.iloc[va].assign(_count=n)))
        print(f"fold {i + 1} of 5 done", flush=True)

    cuts = (0.39, 0.515, 0.63)
    assert "FOOD_MONTH_CUTS = (0.39, 0.515, 0.63)" in cell(code, "FOOD_MONTH_CUTS =")
    months = lambda p: np.digitize(p, cuts)
    gamed = float((months(claimed.max(0)) > months(count)).mean())
    gain, unknown = auc_change(y, count, base, rescuers), auc_change(y, claimed[0], base, rescuers)
    rules = {"gain": gain["change"] >= COUNT_MIN_GAIN and gain["interval"][0] > 0,
             "safe_when_unknown": unknown["change"] >= COUNT_UNKNOWN_MARGIN,
             "hard_to_game": gamed <= COUNT_MAX_GAMED}
    use_count = all(rules.values())
    score = lambda t, p: {"roc_auc": roc_auc_score(t, p), "pr_auc": average_precision_score(t, p), "brier": brier_score_loss(t, p),
                          "calibration_error": nb["expected_calibration_error"](p, t), "base_rate": float(t.mean())}
    report = {"split_seed": SPLIT_SEED, "wait_over_30_days": score(y, base), "wait_over_100_days_or_not_adopted": score(slow, slow_oof),
              "listing_count": {**score(y, count), "gain": gain, "all_claim_one_listing": unknown,
                                "share_that_can_raise_the_goal": gamed, "rules": rules, "used": use_count}}
    np.savez(OUT / "splits.npz", paw_fold=paw_fold, paw_groups=paw_groups, adopt_fold=adopt_fold,
             pet_id=df["PetID"].astype(str).to_numpy(str), profile=count if use_count else base,
             profile_plain=base, profile_count=count, slow=slow_oof)
    text = json.dumps(report, indent=2, default=lambda v: v.item())
    (OUT / "risk_report.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
