import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build_clean_v2 import clean_adoption, conflicting_text  # noqa: E402

DEST = ROOT / "data/processed/clean_v2"


def table(**overrides):
    base = dict(PetID=["a", "b", "c"], Type=[1, 1, 2], Breed1=[20, 0, 20], Breed2=[20, 266, 0],
                Name=[None, "  Mo\n Mo ", "Kit"], Description=["x", None, "y"])
    return pd.DataFrame(base | overrides)


def test_cleaning_changes_only_what_it_records():
    raw = table()
    df, changes = clean_adoption(raw, {20: 1, 266: 2})
    assert df.Breed2.tolist() == [0, 266, 0]
    assert df.Name.tolist() == ["", "Mo Mo", "Kit"] and df.Description.tolist() == ["x", "", "y"]
    assert df.breed_unknown.tolist() == [False, True, False]
    assert df.breed_species_mismatch.tolist() == [False, True, True]  # cat breed on a dog, dog breed on a cat
    assert ("a", "Breed2", "set to 0", "second breed repeats the first") in changes
    assert raw.Breed2.tolist() == [20, 266, 0]  # the input is not edited


def test_conflict_flag_ignores_the_locked_holdout():
    text = "the same long description used by two listings here"
    df = pd.DataFrame(dict(Description=[text] * 3 + ["short"] * 2, AdoptionSpeed=[1, 1, 4, 1, 4],
                           locked_holdout=[False, False, True, False, False]))
    assert not conflicting_text(df).any()
    df.loc[2, "locked_holdout"] = False
    assert conflicting_text(df).tolist() == [True, True, True, False, False]


@pytest.mark.skipif(not (DEST / "manifest.json").exists(), reason="clean copy not built")
def test_built_copy_keeps_labels_and_groups():
    raw = pd.read_csv(ROOT / "data/petfinder-adoption-prediction/train/train.csv")
    df = pd.read_csv(DEST / "adoption_train.csv")
    for column in ("PetID", "RescuerID", "AdoptionSpeed"):
        assert df[column].equals(raw[column])
    dev = df[df.fold >= 0]
    assert (df.locked_holdout == (df.fold < 0)).all()
    for key in ("component", "RescuerID"):
        assert (dev.groupby(key).fold.nunique() == 1).all()


def notebook_cell(text):
    book = json.loads((ROOT / "notebooks/petfinder_fundraising_model.ipynb").read_text(encoding="utf-8"))
    return next("".join(c["source"]) for c in book["cells"] if text in "".join(c["source"]))


def test_history_never_counts_its_own_or_a_later_batch():
    source = notebook_cell("def past_outcomes")
    ns = {"np": np, "pd": pd}
    exec(source[source.index("def past_outcomes"):source.index("def with_history")], ns)
    owner = np.array(["r", "r", "r", "r", "s"])
    batch = np.array([0, 0, 1, 2, 3])
    slow = np.array([1, 0, 1, 1, 1])
    arrival = np.array([0.2, 0.9, 0.5, 0.1])  # batch 0 first, then batch 2, then batch 1
    known = np.ones(5, bool)
    s, n = ns["past_outcomes"](owner, batch, slow, arrival, known)
    assert n.tolist() == [0, 0, 3, 2, 0] and s.tolist() == [0, 0, 2, 1, 0]
    s2, n2 = ns["past_outcomes"](owner, batch, 1 - slow, arrival, known)
    assert s2[0] == s2[1] == 0  # nothing earlier, so changing outcomes changes nothing
