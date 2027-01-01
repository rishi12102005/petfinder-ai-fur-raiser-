"""Unit and integration tests for quarterly recalibration, structured enrichment import,
unified 8-parameter benchmark, and 1,825-pool sponsor upgrade replay.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import import_partner_csv as importer
import photo_ctr_and_quality_pipeline as pctr
import recalibrate_and_monitor as rm
import two_stage_orchestrator as tso


def test_recalibrate_and_monitor_fixes_shifted_probabilities():
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 1.5, size=8000)
    true_p = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(8000) < true_p).astype(int)
    # Introduce severe systematic over-prediction drift (+1.0 logit shift)
    drifted_p = 1.0 / (1.0 + np.exp(-(logits + 1.0)))
    rep = rm.evaluate_recalibration(y[:4000], drifted_p[:4000], y[4000:], drifted_p[4000:])
    assert rep['raw']['ece_10'] > 0.12
    assert rep['temperature']['ece_10'] < 0.03
    assert rep['temperature']['brier'] < rep['raw']['brier']
    assert rep['selected'] in ('temperature', 'isotonic')


def test_import_partner_csv_writes_pdpa_scrubbed_enrichment(tmp_path):
    csv_path = tmp_path / 'day0.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow([
            'PetID', 'RescuerID', 'published', 'snapshot', 'Name', 'Type', 'Age', 'Breed1', 'Breed2',
            'Gender', 'Color1', 'Color2', 'Color3', 'MaturitySize', 'FurLength', 'Vaccinated',
            'Dewormed', 'Sterilized', 'Health', 'Quantity', 'Fee', 'State', 'VideoAmt', 'PhotoAmt',
            'Description', 'intake_type', 'intake_cond', 'weight_kg', 'good_with_kids',
            'good_with_pets', 'house_trained', 'temperament_tag', 'vet_severity_tier', 'last_confirmed_active_at'
        ])
        w.writerow([
            'P-ENR-1', 'SHELTER-X', '2026-12-28T01:00:00+08:00', '2026-12-28T01:00:00+08:00',
            'Milo', 1, 18, 307, 0, 1, 2, 0, 0, 2, 1, 1, 1, 1, 1, 1, 0, 41326, 0, 2,
            'Friendly dog', 'stray', 'normal', '12.5', 'yes', 'yes', 'yes',
            'friendly call 012-3456789', '1', '2026-12-28T01:00:00+08:00'
        ])
    out_l = tmp_path / 'listings.jsonl'
    out_e = tmp_path / 'enrichment.jsonl'
    assert importer.convert_day0(csv_path, out_l, 'test-salt-1234', enrichment_jsonl=out_e) == 1
    enr = json.loads(out_e.read_text(encoding='utf-8').strip())
    assert enr['PetID'] == 'P-ENR-1'
    assert enr['weight_kg'] == 12.5
    assert enr['vet_severity_tier'] == 1
    assert '3456789' not in enr['temperament_tag']


def test_saved_nextgen_unified_and_sponsor_replay_if_present():
    m_path = ROOT / 'data/review/nextgen_unified/metrics.json'
    s_path = ROOT / 'data/review/nextgen_unified/sponsor_replay.json'
    if m_path.exists():
        m = json.loads(m_path.read_text(encoding='utf-8'))
        cards = m['cards']
        assert cards['nextgen_0leak_browser_52mb']['kitten_advisory35_recall'] > cards['shipped_closer_98mb']['kitten_recall_50']
        assert cards['nextgen_live_offline_fusion']['roc_auc'] > 0.76
    if s_path.exists():
        s = json.loads(s_path.read_text(encoding='utf-8'))
        assert s['nextgen_live_offline_fusion']['risk']['long_share_pct'] > s['shipped_profile']['risk']['long_share_pct']
        assert s['nextgen_live_offline_fusion']['protected_medical_15pct']['serious_med_funded_pct'] > s['nextgen_live_offline_fusion']['protected']['serious_med_funded_pct']


def test_position_adjusted_ctr_debiases_lower_feed_positions():
    # Same raw 5% CTR at position 10 (harder to get seen) must score higher than position 1
    scores, adj = pctr.compute_position_adjusted_ctr([200, 200], [10, 10], [1, 10], prior_strength=20.0)
    assert adj[1] > adj[0]
    assert scores[1] > scores[0]
    assert np.all((scores >= 0.0) & (scores <= 100.0))


def test_two_stage_triage_router_and_saved_above_80_and_single_digit_rmse():
    r_hi = tso.triage_route(0.82, age_months=24)
    r_lo = tso.triage_route(0.18, age_months=2)
    r_mid_kit = tso.triage_route(0.42, age_months=2)
    assert r_hi['stage'] == 'stage1_urgent' and not r_hi['day7_recheck']
    assert r_lo['stage'] == 'stage1_standard' and not r_lo['kitten_day21_backup']
    assert r_mid_kit['stage'] == 'stage2_defer_day7' and r_mid_kit['day7_recheck'] and r_mid_kit['kitten_day21_backup']

    t_path = ROOT / 'data/review/nextgen_unified/two_stage_audit.json'
    if t_path.exists():
        t = json.loads(t_path.read_text(encoding='utf-8'))
        assert t['nextgen_live_browser_52mb']['25_75']['all_six_core_metrics_above_80'] is True
        assert t['nextgen_live_offline_fusion']['25_75']['roc_auc'] > 0.87

    c_path = ROOT / 'data/review/nextgen_unified/clive_single_digit_rmse.json'
    if c_path.exists():
        c = json.loads(c_path.read_text(encoding='utf-8'))
        best = c['browser_pe_full_plus_crop_plus_sharpness']['svr_cosine_rbf']
        assert best['single_digit_rmse'] is True
        assert best['rmse'] < 10.0
        assert best['spearman'] > 0.85
