"""Tests for Priority 1/2 temporal shelter benchmark and Priority 3 zero-leak multimodal fusion."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import priority12_shelter_temporal as p12


def test_parse_age_days_units():
    assert p12.parse_age_days('2 weeks') == 14.0
    assert abs(p12.parse_age_days('3 months') - 91.3125) < 1e-3
    assert abs(p12.parse_age_days('2 years') - 730.5) < 1e-3
    assert np.isnan(p12.parse_age_days(None))


def test_past_velocity_features_have_zero_future_leakage():
    # Two animals on Day 0 and Day 10; animal on Day 0 must see 0 prior intakes/outcomes,
    # even though another animal enters and adopts later on Day 10!
    df = pd.DataFrame([
        {'intake_date': pd.Timestamp('2023-01-01'), 'outcome_date': pd.Timestamp('2023-01-05'), 'species': 'dog', 'is_adoption': 1, 'days': 4},
        {'intake_date': pd.Timestamp('2023-01-11'), 'outcome_date': pd.Timestamp('2023-02-20'), 'species': 'dog', 'is_adoption': 1, 'days': 40},
    ])
    out = p12.add_temporal_and_past_velocity_features(df)
    assert out.loc[0, 'vel_active_total'] == 0.0
    assert out.loc[0, 'vel_intakes_30d'] == 0.0
    # On Day 10 (Jan 11), animal 0 already entered (Jan 1) and exited (Jan 5) -> active=0, intakes_30d=1
    assert out.loc[1, 'vel_active_total'] == 0.0
    assert out.loc[1, 'vel_intakes_30d'] == 1.0


def test_saved_priority12_metrics_if_present():
    p = ROOT / 'data/review/priority12_shelter_temporal/metrics.json'
    if not p.exists():
        return
    m = json.loads(p.read_text(encoding='utf-8'))
    for city in ('austin', 'longbeach'):
        arms = m[city]['arms']
        assert arms['arm4_right_censored_survival']['roc_auc'] > arms['arm1_static_profile']['roc_auc']
        assert arms['arm4_right_censored_survival']['brier'] < arms['arm1_static_profile']['brier']
        assert arms['arm4_right_censored_survival']['ci95_delta_auc'][0] > 0.0
        assert m[city]['day7_cohort']['day7_dynamic_queue_model']['brier'] < m[city]['day7_cohort']['day0_static_on_active7']['brier']


def test_saved_priority3_metrics_if_present():
    p = ROOT / 'data/review/priority3_fusion/metrics.json'
    if not p.exists():
        return
    m = json.loads(p.read_text(encoding='utf-8'))
    assert m['dedup_stats']['cross_fold_leaks'] == 0
    assert len(m['arms']) >= 5
    for name, res in m['arms'].items():
        assert 0.68 < res['roc_auc'] < 0.85, name
        assert res['selective_28_72']['accuracy'] > res['accuracy'], name


def test_saved_double_digit_metrics_if_present():
    pf = ROOT / 'data/review/double_digit_analysis/petfinder_levers.json'
    if pf.exists():
        m = json.loads(pf.read_text(encoding='utf-8'))
        ret = m['lever2a_returning_rescuer_platform']
        assert ret['ceiling_plus_rescuer_velocity_all']['roc_auc'] > 0.76
        assert ret['ceiling_plus_rescuer_velocity_repeat5plus']['speed_1_vs_4_auc'] > 0.90
    oi = ROOT / 'data/review/double_digit_analysis/orange_irvine_metrics.json'
    if oi.exists():
        m = json.loads(oi.read_text(encoding='utf-8'))
        assert m['orange_county']['arms']['arm4_plus_timestamp_past_velocity']['ci95_delta_auc'][0] > 0.0
        assert m['irvine']['arms']['arm5_right_censored_survival']['delta_auc_vs_static'] > 0.10
