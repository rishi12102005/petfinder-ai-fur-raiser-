"""End-to-end tests for Malaysian shelter CSV -> PDPA scrubbing -> prospective freeze/evaluate pipeline."""
from datetime import datetime, timedelta, timezone
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import import_partner_csv as importer
import prospective


def test_pdpa_scrubber_strips_malaysian_pii():
    raw = 'WhatsApp 012-345 6789 or +60198887766, IC 940512-10-5521, mail adopt@spca.org.my https://wa.me/60123456789 @rescuer_my'
    cleaned = importer.scrub_pdpa_text(raw)
    for secret in ('345 6789', '8887766', '940512-10-5521', 'adopt@spca.org.my', 'wa.me', '@rescuer_my'):
        assert secret not in cleaned
    assert '[phone removed]' in cleaned
    assert '[ic removed]' in cleaned
    assert '[email removed]' in cleaned
    assert '[link removed]' in cleaned
    assert '[handle removed]' in cleaned


def test_csv_to_prospective_freeze_and_evaluate(tmp_path):
    now = datetime.now(timezone.utc)
    pub = (now - timedelta(hours=2)).isoformat()
    day0_csv = tmp_path / 'day0.csv'
    day7_csv = tmp_path / 'day7.csv'
    day30_csv = tmp_path / 'day30.csv'

    with day0_csv.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow([
            'PetID', 'RescuerID', 'published', 'snapshot', 'Name', 'Type', 'Age', 'Breed1', 'Breed2',
            'Gender', 'Color1', 'Color2', 'Color3', 'MaturitySize', 'FurLength', 'Vaccinated',
            'Dewormed', 'Sterilized', 'Health', 'Quantity', 'Fee', 'State', 'VideoAmt', 'PhotoAmt', 'Description'
        ])
        w.writerow([
            'PILOT-SMOKE-1', 'RAW-SHELTER-NAME', pub, pub, 'Kopi', 1, 36, 307, 0,
            1, 2, 7, 0, 2, 1, 1, 1, 2, 1, 1, 0, 41326, 0, 3,
            'Sweet dog call 012-9998877 email kopi@test.my'
        ])

    with day7_csv.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['PetID', 'event_id', 'at', 'kind', 'verified', 'visitor'])
        w.writerow(['PILOT-SMOKE-1', 'E1', (now - timedelta(hours=1)).isoformat(), 'visit', 'true', 'USER-PRIVATE-ID'])

    with day30_csv.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['PetID', 'observed', 'status', 'event_at'])
        w.writerow(['PILOT-SMOKE-1', now.isoformat(), 'adopted', (now - timedelta(minutes=10)).isoformat()])

    out_dir = tmp_path / 'jsonl'
    out_dir.mkdir()
    assert importer.convert_day0(day0_csv, out_dir / 'listings.jsonl', 'partner-salt-2026') == 1
    assert importer.convert_day7(day7_csv, out_dir / 'events.jsonl', 'partner-salt-2026') == 1
    assert importer.convert_day30(day30_csv, out_dir / 'outcomes.jsonl') == 1

    listing = json.loads((out_dir / 'listings.jsonl').read_text(encoding='utf-8').strip())
    assert listing['RescuerID'].startswith('RSC_')
    assert 'RAW-SHELTER-NAME' not in listing['RescuerID']
    assert '9998877' not in listing['profile']['Description']
    assert 'kopi@test.my' not in listing['profile']['Description']

    event = json.loads((out_dir / 'events.jsonl').read_text(encoding='utf-8').strip())
    assert event['visitor'].startswith('VIS_')
    assert 'USER-PRIVATE-ID' not in event['visitor']

    # Run real prospective.py freeze on the imported JSONL!
    snapshot = tmp_path / 'snapshot.jsonl'
    prospective.freeze(prospective.lines(out_dir / 'listings.jsonl'), snapshot)
    snap_row = json.loads(snapshot.read_text(encoding='utf-8').strip())
    assert snap_row['PetID'] == 'PILOT-SMOKE-1'
    assert 0.0 <= snap_row['score'] <= 1.0


def test_prospective_cli_without_coverage_preserves_day7_and_zero_event_listings(tmp_path):
    import subprocess
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    snap = tmp_path / 'snap.jsonl'
    outc = tmp_path / 'out.jsonl'
    evts = tmp_path / 'evts.jsonl'
    feats = tmp_path / 'feats.jsonl'
    cov = tmp_path / 'cov.jsonl'
    snap.write_text(
        json.dumps(dict(PetID='P1', RescuerID='R1', published=start.isoformat(), frozen=(start + timedelta(hours=1)).isoformat(), model='m1', score=0.4)) + '\n'
        + json.dumps(dict(PetID='P2', RescuerID='R2', published=start.isoformat(), frozen=(start + timedelta(hours=1)).isoformat(), model='m1', score=0.7)) + '\n',
        encoding='utf-8',
    )
    outc.write_text(
        json.dumps(dict(PetID='P1', status='active', observed=(start + timedelta(days=40)).isoformat())) + '\n'
        + json.dumps(dict(PetID='P2', status='active', observed=(start + timedelta(days=40)).isoformat())) + '\n',
        encoding='utf-8',
    )
    # P1 has verified + unverified + post-day7 events; P2 is tracked with ZERO events!
    evts.write_text(
        json.dumps(dict(PetID='P1', event_id='e1', at=(start + timedelta(days=2)).isoformat(), kind='visit', verified=True, visitor='V1')) + '\n'
        + json.dumps(dict(PetID='P1', event_id='e2', at=(start + timedelta(days=3)).isoformat(), kind='visit', verified=False, visitor='BOT')) + '\n'
        + json.dumps(dict(PetID='P1', event_id='e3', at=(start + timedelta(days=9)).isoformat(), kind='inquiry', verified=True, visitor='V1')) + '\n',
        encoding='utf-8',
    )
    # Omitting --coverage must NOT drop active day-7 rows (regression test for coverage=[] bug!)
    raw = subprocess.check_output(
        [sys.executable, str(ROOT / 'tools/prospective.py'), 'evaluate', str(snap), str(outc), str(evts), str(feats)],
        text=True,
    )
    rep = json.loads(raw)
    assert rep['tracking_incomplete'] == 0
    assert rep['day7_zero_event_tracked'] == 1
    assert rep['events_skipped_unverified'] == 1
    assert rep['events_skipped_post_day7'] == 1
    written = [json.loads(ln) for ln in feats.read_text(encoding='utf-8').splitlines() if ln.strip()]
    assert len(written) == 2

    # With explicit coverage excluding P2, only P1 is written
    cov.write_text(json.dumps(dict(PetID='P1', complete=True)) + '\n' + json.dumps(dict(PetID='P2', complete=False)) + '\n', encoding='utf-8')
    feats2 = tmp_path / 'feats2.jsonl'
    raw2 = subprocess.check_output(
        [sys.executable, str(ROOT / 'tools/prospective.py'), 'evaluate', '--coverage', str(cov), str(snap), str(outc), str(evts), str(feats2)],
        text=True,
    )
    rep2 = json.loads(raw2)
    assert rep2['tracking_incomplete'] == 1
    assert len([ln for ln in feats2.read_text(encoding='utf-8').splitlines() if ln.strip()]) == 1


def test_day7_equal_capacity_and_leak_free_ctr():
    import numpy as np
    import day7_engagement as d7
    import photo_ctr_and_quality_pipeline as pctr

    records = []
    for i in range(40):
        year = 2024 if i < 20 else 2026
        y = i % 2
        records.append(dict(
            PetID=f'P{i}', RescuerID=f'R{i}', day7=True, model='same', y=y,
            score=0.35 + 0.30 * y, impression=10 + 5 * (1 - y), visit=5 + 4 * (1 - y),
            unique_visitors=4 + 3 * (1 - y), inquiry=2 * (1 - y), reply=1 * (1 - y),
            published=f'{year}-01-01T00:00:00Z', observed=f'{year}-03-01T00:00:00Z',
        ))
    rep = d7.evaluate(records, datetime(2025, 1, 1, tzinfo=timezone.utc))
    for key in ('original', 'recalibrated', 'exposure', 'engagement'):
        assert 'equal_capacity' in rep[key] and 'top_20pct' in rep[key]['equal_capacity']
        assert 'log_loss' in rep[key] and 'cal_slope' in rep[key]
    assert rep['paired_top20_detections_gain_95'] is not None

    # Grouped, leak-free CTR evaluation (propensity fitted inside train fold only, zero impressions in X)
    rng = np.random.default_rng(7)
    X = rng.normal(size=(30, 4))
    imp = rng.integers(50, 500, size=30)
    pos = rng.integers(1, 15, size=30)
    clk = np.minimum(imp, rng.binomial(imp, 0.08))
    groups = np.repeat(np.arange(10), 3)
    ctr_rep = pctr.evaluate_ctr_feature_matrix(X, imp, clk, pos, n_splits=5, groups=groups)
    assert ctr_rep['split_mode'] == 'GroupKFold(5)'
    assert 'does not substitute' in ctr_rep['note']


def test_prospective_freeze_v3_offline_candidate(tmp_path):
    if not (ROOT / 'data/review/all123_v3_offline_candidate/models/adoption_fusion_v6.json').exists():
        return
    now = datetime.now(timezone.utc).isoformat()
    p = dict(
        Name='Oyen', Description='Healthy playful kitten looking for home', Age=3, Type=2,
        Breed1=266, Breed2=0, Gender=2, Color1=4, Color2=7, Color3=0, MaturitySize=1,
        FurLength=1, Vaccinated=1, Dewormed=1, Sterilized=2, Health=1, Quantity=1, Fee=0,
        State=41401, VideoAmt=0, PhotoAmt=0,
    )
    listing = dict(PetID='V3-SMOKE-1', RescuerID='RSC-V3-SMOKE', published=now, snapshot=now, profile=p)
    snap = tmp_path / 'v3_snap.jsonl'
    prospective.freeze([listing], snap, v3=True)
    row = json.loads(snap.read_text(encoding='utf-8').strip())
    assert 0.0 <= row['score'] <= 1.0 and 0.0 <= row['browser_profile'] <= 1.0
    assert len(row['model']) == 64
