import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))

from v8 import breed_rate, stack
from v8_facts import facts


def test_facts_keep_yes_no_and_not_mentioned_apart():
    found = facts('Very friendly, litter trained. Not good with cats. No adoption fee.')
    assert found['friendly'] == 'yes'
    assert found['toilet_trained'] == 'yes'
    assert found['good_with_cats'] == 'no'
    assert found['money_asked'] == 'no'
    assert found['good_with_dogs'] is None
    assert facts('She is not friendly')['friendly'] == 'no'
    assert facts('Anjing ini manja, boleh hantar')['transport_offered'] == 'yes'
    assert facts('很亲人，免费领养')['friendly'] == 'yes'
    assert set(facts(np.nan).values()) == {None}


def test_stack_gives_a_harmful_head_no_weight():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    good = y + rng.normal(0, .8, 2000)
    harmful = -y + rng.normal(0, .8, 2000)
    x = np.column_stack([good, harmful])
    p, weights = stack(x, y, x)
    assert weights[0] > 0 and weights[1] == 0
    assert np.all((p > 0) & (p < 1))


def test_breed_rate_uses_fit_rows_only():
    key = pd.Series([1001, 1001, 2002, 1001]).to_numpy()
    species = np.array([1, 1, 2, 1])
    y = np.array([1, 1, 0, 0])
    first = breed_rate(key, species, y, np.array([0, 1, 2]), np.array([3]))
    y[3] = 1
    assert np.array_equal(first, breed_rate(key, species, y, np.array([0, 1, 2]), np.array([3])))
