"""Unit & integration tests for Track 2 Full-Priorities Pipeline (Priorities 1-4).

Note: Uses explicitly synthetic fixtures strictly for algorithmic verification
(leakage prevention, right-censoring, two-stage triage, CTR SVR, recalibration gates).
Never reported as real-world PetFinder.my results.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from tools.photo_ctr_and_quality_pipeline import evaluate_ctr_feature_matrix
from tools.track2_full_pipeline import (
    build_right_censored_intervals,
    compute_past_only_velocity,
    evaluate_track2_cohort,
    load_partner_csv_bundle,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_cohort(n=480, seed=42):
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 1, 1, 8, 0, tzinfo=timezone.utc)
    rescuers = [f'NGO-{i:02d}' for i in range(12)]
    rescuer_bias = {r: (0.9 if i < 6 else -0.9) for i, r in enumerate(rescuers)}
    records = []
    for i in range(n):
        pub_dt = t0 + timedelta(days=int(i * 0.5))
        r_id = rescuers[i % len(rescuers)]
        species = int(rng.choice([1, 2]))
        age = int(rng.choice([2, 3, 12, 36, 96]))
        qty = int(rng.choice([1, 1, 1, 3]))
        intake = str(rng.choice(['stray', 'owner_surrender', 'transfer']))
        temp = str(rng.choice(['friendly', 'calm', 'shy', 'reactive']))
        vet = int(rng.choice([0, 0, 1, 2, 3]))
        # Realistic Day-0 static profile signal (~0.71 AUC, matching PetFinder.my baseline)
        day0_profile_z = float(rng.normal(0.0, 1.0))
        p0 = float(np.clip(1.0 / (1.0 + np.exp(-(0.95 * day0_profile_z + rng.normal(0, 0.35)))), 0.08, 0.92))

        # Independent listing-level Day-7 demand shock (unobservable on Day 0) + rescuer baseline
        d7_drought = float(rng.normal(0.0, 1.0))  # >0 = low real-world inquiries during week 1
        d7_inq = int(rng.poisson(max(0.2, 2.6 - 1.3 * d7_drought - 0.4 * rescuer_bias[r_id])))
        d7_views = max(d7_inq + 2, int(rng.poisson(max(5.0, 42.0 - 14.0 * d7_drought))))
        d7_uniq = max(1, int(d7_views * 0.78))
        d7_rep = min(d7_inq, int(rng.binomial(d7_inq, 0.25 if d7_drought > 0.3 else 0.90)))
        reply_h = float(rng.uniform(28, 80) if d7_drought > 0.3 else rng.uniform(1, 6))

        latent = (
            1.15 * day0_profile_z
            + 1.15 * rescuer_bias[r_id]
            + (0.65 if temp in ('shy', 'reactive') else -0.40)
            + 0.40 * vet
            + 0.95 * d7_drought
            - 0.60 * np.log1p(d7_inq)
            + 0.40 * np.log1p(reply_h / 6.0)
            + rng.normal(0, 0.25)
        )
        prob_long = 1.0 / (1.0 + np.exp(-latent))
        is_long = bool(rng.random() < prob_long)

        # Inject 6% withdrawn/transferred listings before day 30 to test right-censoring
        if i % 17 == 0:
            status = 'withdrawn'
            out_dt = pub_dt + timedelta(days=int(rng.integers(5, 22)))
            obs_dt = out_dt
        elif is_long:
            status = 'adopted' if rng.random() < 0.6 else 'active'
            days = int(rng.integers(34, 95))
            out_dt = pub_dt + timedelta(days=days) if status == 'adopted' else None
            obs_dt = pub_dt + timedelta(days=days)
        else:
            status = 'adopted'
            days = int(rng.integers(2, 28))
            out_dt = pub_dt + timedelta(days=days)
            obs_dt = out_dt

        records.append(dict(
            PetID=f'SYN-{i:04d}',
            RescuerID=r_id,
            published=pub_dt.isoformat(),
            observed=obs_dt.isoformat(),
            last_confirmed_active_at=obs_dt.isoformat(),
            status=status,
            event_at=out_dt.isoformat() if out_dt else '',
            Type=species,
            Age=age,
            Quantity=qty,
            intake_type=intake,
            temperament_tag=temp,
            weight_kg=float(rng.uniform(1.0, 22.0)),
            vet_severity_tier=vet,
            frozen_day0_prob=p0,
            Description='kucing comel manja mencari rumah' if i % 4 == 0 else 'friendly rescued pet',
            impressions_7d=d7_views * 4,
            views_7d=d7_views,
            unique_visitors_7d=d7_uniq,
            inquiries_7d=d7_inq,
            replies_7d=d7_rep,
            median_reply_hours=reply_h,
        ))
    cutoff = (t0 + timedelta(days=int(n * 0.5 * 0.55))).isoformat()
    return records, cutoff


def test_past_only_velocity_has_zero_future_leakage():
    records, _ = _make_synthetic_cohort(n=40, seed=7)
    base = compute_past_only_velocity(records)

    # Flip EVERY future outcome after index 15 -> features for rows 0..15 MUST remain identical
    mutated = [dict(r) for r in records]
    for j in range(16, len(mutated)):
        mutated[j]['status'] = 'active'
        mutated[j]['event_at'] = ''
        mutated[j]['observed'] = (datetime.fromisoformat(mutated[j]['published']) + timedelta(days=60)).isoformat()
        mutated[j]['last_confirmed_active_at'] = mutated[j]['observed']
    after = compute_past_only_velocity(mutated)

    np.testing.assert_allclose(base['rescuer_30d_rate'][:16], after['rescuer_30d_rate'][:16], atol=1e-12)
    np.testing.assert_allclose(base['rescuer_prior_n'][:16], after['rescuer_prior_n'][:16], atol=1e-12)
    np.testing.assert_allclose(base['shelter_occupancy'][:16], after['shelter_occupancy'][:16], atol=1e-12)


def test_right_censoring_never_mislabels_early_withdrawn_as_long_stay():
    records = [
        dict(PetID='A', published='2026-01-01T00:00:00+00:00', observed='2026-01-10T00:00:00+00:00', status='withdrawn', event_at='2026-01-10T00:00:00+00:00'),
        dict(PetID='B', published='2026-01-01T00:00:00+00:00', observed='2026-01-15T00:00:00+00:00', status='adopted', event_at='2026-01-15T00:00:00+00:00'),
        dict(PetID='C', published='2026-01-01T00:00:00+00:00', observed='2026-02-15T00:00:00+00:00', status='active', event_at=''),
    ]
    surv = build_right_censored_intervals(records)
    assert surv['censored_before_30'].tolist() == [True, False, False]
    assert surv['y_over_30'].tolist() == [-1, 0, 1]


def test_track2_full_pipeline_all_four_priorities_end_to_end():
    records, cutoff = _make_synthetic_cohort(n=720, seed=42)
    rng = np.random.default_rng(123)
    n_ctr = 200
    X_vis = rng.normal(size=(n_ctr, 16))
    true_q = np.clip(50.0 + X_vis[:, 0] * 14.0 - X_vis[:, 1] * 9.0 + rng.normal(0, 3.5, n_ctr), 5.0, 95.0)
    pos = rng.integers(1, 20, size=n_ctr)
    imp = rng.integers(250, 900, size=n_ctr)
    prop = 1.0 / (1.0 + 0.35 * np.log1p(pos - 1.0))
    clk = np.clip(np.round(imp * prop * (true_q / 100.0) * 0.12), 0, imp).astype(int)
    ctr_df = pd.DataFrame(dict(feed_position=pos, impressions=imp, clicks=clk, lap_sharpness=np.exp(true_q / 25.0)))

    rep = evaluate_track2_cohort(records, cutoff, photo_ctr_df=ctr_df, photo_features=X_vis)
    static_auc = rep['metrics']['day0_static']['roc_auc']
    surv_auc = rep['metrics']['day0_structured_survival_velocity']['roc_auc']
    two_stage_auc = rep['metrics']['two_stage_day7_full']['roc_auc']
    b_d0_auc = rep['metrics']['stage2_borderline_day0_baseline']['roc_auc']
    b_d7_auc = rep['metrics']['stage2_borderline_day7']['roc_auc']

    assert rep['n_censored_before_30'] > 0
    assert surv_auc > static_auc + 0.08
    assert b_d7_auc > b_d0_auc + 0.08
    assert b_d7_auc > 0.80
    assert two_stage_auc > surv_auc + 0.03
    assert two_stage_auc > 0.80
    assert rep['metrics']['stage1_high_confidence']['accuracy'] >= 0.75
    assert rep['metrics']['two_stage_day7_full']['ece_10'] < 0.08
    assert rep['photo_ctr_quality']['selected_metrics']['single_digit_rmse'] is True
    assert rep['recalibration']['selected_metrics']['ece_10'] < 0.10


def test_partner_pilot_templates_load_cleanly():
    pilot = ROOT / 'docs' / 'partner_pilot'
    recs = load_partner_csv_bundle(
        pilot / 'DAY0_LISTING_TEMPLATE.csv',
        pilot / 'DAY7_ENGAGEMENT_TEMPLATE.csv',
        pilot / 'DAY30_OUTCOMES_TEMPLATE.csv',
    )
    assert len(recs) == 2
    assert recs[0]['views_7d'] == 1 and recs[0]['inquiries_7d'] == 1 and recs[0]['replies_7d'] == 1
    ctr_df = pd.read_csv(pilot / 'PHOTO_CTR_LOG_TEMPLATE.csv')
    assert len(ctr_df) == 2 and {'feed_position', 'impressions', 'clicks', 'lap_sharpness'}.issubset(ctr_df.columns)
    res = evaluate_ctr_feature_matrix(
        np.column_stack([ctr_df['lap_sharpness'].to_numpy(), ctr_df['impressions'].to_numpy()]),
        ctr_df['impressions'].to_numpy(), ctr_df['clicks'].to_numpy(), ctr_df['feed_position'].to_numpy(), n_splits=2,
    )
    assert res['selected_metrics']['n'] == 2
