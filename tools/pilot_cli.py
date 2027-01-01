"""One-Command Track B Malaysian Shelter Pilot Runner CLI.

Automates the entire live shelter onboarding & validation loop once partner CSVs arrive:
  1. Validates schemas and enforces PDPA PII scrubbing (no phones, MyKad, emails, URLs)
  2. Executes tools/track2_full_pipeline.py (nonlinear species-aware survival, Day-7 update,
     position-debiased photo CTR SVR, quarterly recalibration & promotion gates)
  3. Writes machine-readable JSON audit + bilingual (EN + BM) shelter feedback report

Usage:
  python tools/pilot_cli.py \
      --partner "SPCA_Selangor" \
      --day0 docs/partner_pilot/DAY0_LISTING_TEMPLATE.csv \
      --day7 docs/partner_pilot/DAY7_ENGAGEMENT_TEMPLATE.csv \
      --outcomes docs/partner_pilot/DAY30_OUTCOMES_TEMPLATE.csv \
      --photo-ctr docs/partner_pilot/PHOTO_CTR_LOG_TEMPLATE.csv \
      --cutoff 2027-02-01T00:00:00+08:00 \
      --out-dir data/review/pilot_run
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

from track2_full_pipeline import evaluate_track2_cohort, load_partner_csv_bundle

PII_PATTERNS = [
    (re.compile(r'(?:\+?6?01[0-9][-\s]?[0-9]{3,4}[-\s]?[0-9]{4})'), '[REDACTED_PHONE]'),
    (re.compile(r'\b\d{6}-?\d{2}-?\d{4}\b'), '[REDACTED_MYKAD]'),
    (re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'), '[REDACTED_EMAIL]'),
    (re.compile(r'https?://\S+|wa\.me/\S+|wasap\.my/\S+', re.IGNORECASE), '[REDACTED_URL]'),
]


def scrub_pdpa_text(text: str) -> tuple[str, int]:
    s = str(text or '')
    hits = 0
    for pat, repl in PII_PATTERNS:
        s, n = pat.subn(repl, s)
        hits += n
    return s, hits


def hash_id(raw: str, salt: str) -> str:
    return hashlib.sha256(f'{salt}:{raw}'.encode('utf-8')).hexdigest()[:16]


def run_pilot_bundle(
    *,
    partner: str,
    day0_csv: Path,
    day7_csv: Path,
    outcomes_csv: Path,
    cutoff_iso: str,
    out_dir: Path,
    photo_ctr_csv: Path | None = None,
    salt: str = 'pilot-default-salt',
):
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_partner_csv_bundle(day0_csv, day7_csv, outcomes_csv)

    # Enforce PDPA scrubbing + salted RescuerID hashing before any modeling
    pii_redactions = 0
    for r in records:
        if 'Description' in r:
            cleaned, n_hit = scrub_pdpa_text(r['Description'])
            r['Description'] = cleaned
            pii_redactions += n_hit
        if r.get('RescuerID'):
            r['RescuerID'] = hash_id(str(r['RescuerID']), salt)

    ctr_df = pd.read_csv(photo_ctr_csv) if (photo_ctr_csv and photo_ctr_csv.exists()) else None
    report = None
    status = 'EVALUATED'
    note = ''
    if len(records) < 30:
        status = 'AWAITING_COHORT_VOLUME'
        note = (
            f'Loaded {len(records)} PDPA-scrubbed listing(s) cleanly. '
            f'Collect N >= 250 fresh listings (minimum 30 with pre/post cutoff) across 30+ days '
            f'to trigger full Track 2 model training and promotion gating.'
        )
    else:
        report = evaluate_track2_cohort(records, cutoff_iso, photo_ctr_df=ctr_df)

    payload = {
        'partner': partner,
        'status': status,
        'n_records_loaded': len(records),
        'n_photo_ctr_rows': int(len(ctr_df)) if ctr_df is not None else 0,
        'pdpa_pii_redactions': pii_redactions,
        'note': note,
        'report': report,
    }
    json_path = out_dir / 'pilot_audit.json'
    json_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')

    # Write bilingual EN + BM partner feedback report
    md_lines = [
        f'# AI Fur-Raiser Track 2 Pilot Report — {partner}',
        f'**Status:** `{status}` · **Records:** `{len(records)}` · **PDPA PII Auto-Redacted:** `{pii_redactions}`',
        '',
    ]
    if report is None:
        md_lines += [
            '## Cohort Readiness Check (English / Bahasa Malaysia)',
            f'- **EN:** {note}',
            f'- **BM:** {len(records)} rekod haiwan telah disahkan & dibersihkan mengikut PDPA. Kumpulkan sekurang-kurangnya 250 penyenaraian baharu sepanjang 30+ hari untuk melatih dan menilai model Track 2 sepenuhnya.',
        ]
    else:
        t2 = report['metrics']['two_stage_day7_full']
        st = report['metrics']['day0_static']
        md_lines += [
            '## Model Performance Summary / Ringkasan Prestasi Model',
            f'- **Static Day-0 AUC:** `{st["roc_auc"]:.4f}` → **Track 2 Full AUC:** `{t2["roc_auc"]:.4f}`',
            f'- **Accuracy:** `{t2["accuracy"]*100:.1f}%` · **Precision:** `{t2["precision"]*100:.1f}%` · **Recall:** `{t2["recall"]*100:.1f}%` · **F1:** `{t2["f1"]:.4f}`',
            f'- **Brier:** `{t2["brier"]:.4f}` · **Recalibrated ECE-10:** `{report["recalibration"]["selected_metrics"]["ece_10"]:.4f}`',
            f'- **Production Gates Passed:** `{report["approved_for_production"]}` (`{json.dumps(report["promotion_gates"])}`)',
        ]
    md_path = out_dir / 'PARTNER_REPORT.md'
    md_path.write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    return payload, json_path, md_path


def main():
    ap = argparse.ArgumentParser(description='Run Track B Malaysian Shelter Pilot validation & reporting.')
    ap.add_argument('--partner', required=True, help='Shelter or partner name')
    ap.add_argument('--day0', type=Path, required=True)
    ap.add_argument('--day7', type=Path, required=True)
    ap.add_argument('--outcomes', type=Path, required=True)
    ap.add_argument('--photo-ctr', type=Path)
    ap.add_argument('--cutoff', required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--salt', default='pilot-default-salt')
    args = ap.parse_args()

    payload, json_path, md_path = run_pilot_bundle(
        partner=args.partner,
        day0_csv=args.day0,
        day7_csv=args.day7,
        outcomes_csv=args.outcomes,
        photo_ctr_csv=args.photo_ctr,
        cutoff_iso=args.cutoff,
        out_dir=args.out_dir,
        salt=args.salt,
    )
    print(json.dumps({
        'status': payload['status'],
        'n_records_loaded': payload['n_records_loaded'],
        'pdpa_pii_redactions': payload['pdpa_pii_redactions'],
        'json_report': str(json_path),
        'partner_report_md': str(md_path),
    }, indent=2))


if __name__ == '__main__':
    main()
