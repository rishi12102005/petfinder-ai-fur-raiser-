"""Unit and integrity tests for tools/clean_slate_survival.py."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import clean_slate_survival as cs


def test_union_find_merges_transitive_components():
    uf = cs.UnionFind(6)
    uf.union(0, 1)
    uf.union(1, 2)
    uf.union(4, 5)
    assert uf.find(0) == uf.find(2)
    assert uf.find(0) != uf.find(3)
    assert uf.find(4) == uf.find(5)


def test_survival_hazards_to_probs_sum_to_one():
    hazards = np.array([
        [0.95, 0.80, 0.60, 0.40],
        [0.10, 0.50, 0.50, 0.50],
        [0.99, 0.99, 0.99, 0.99],
    ])
    probs = cs.survival_hazards_to_probs(hazards)
    assert probs.shape == (3, 5)
    assert np.all(probs >= 0.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    # High continuation probabilities produce higher long-stay (buckets 3+4) mass
    assert (probs[2, 3] + probs[2, 4]) > (probs[0, 3] + probs[0, 4]) > (probs[1, 3] + probs[1, 4])


def test_ranked_probability_score_orders_better_predictions():
    speed = np.array([0, 2, 4])
    perfect = np.array([
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0],
    ])
    uniform = np.full((3, 5), 0.2)
    assert cs.ranked_probability_score(speed, perfect) == 0.0
    assert 0.0 < cs.ranked_probability_score(speed, uniform) < 0.25


def test_saved_clean_slate_metrics_integrity_if_present():
    metrics_path = ROOT / 'data/review/clean_slate_survival/metrics.json'
    if not metrics_path.exists():
        return
    m = json.loads(metrics_path.read_text(encoding='utf-8'))
    assert m['dedup_stats']['cross_fold_leaks'] == 0
    assert m['dedup_stats']['n_rows'] == 12760
    assert len(m['models']) == 6
    for name, res in m['models'].items():
        assert 0.65 < res['roc_auc'] < 0.85, name
        assert 0.05 < res['rps_5bin'] < 0.20, name
        assert res['selective_28_72']['accuracy'] > res['accuracy'], name
