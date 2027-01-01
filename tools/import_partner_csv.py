"""Convert Malaysian shelter pilot CSV spreadsheets into PDPA-compliant JSONL files
compatible with tools/prospective.py and tools/day7_engagement.py.

Automatically strips Malaysia PII (phone numbers, WhatsApp links, MyKad/IC numbers,
emails, URLs, social handles) and irreversibly hashes RescuerIDs and visitor keys
with a partner-supplied salt.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

INT_FIELDS = (
    'Type', 'Age', 'Breed1', 'Breed2', 'Gender', 'Color1', 'Color2', 'Color3',
    'MaturitySize', 'FurLength', 'Vaccinated', 'Dewormed', 'Sterilized',
    'Health', 'Quantity', 'State', 'VideoAmt', 'PhotoAmt',
)

RE_URL = re.compile(r'\b(?:https?://|www\.)\S+', re.IGNORECASE)
RE_EMAIL = re.compile(r'\b[\w.+-]+@[\w-]+\.[\w.-]+\b')
RE_MYKAD = re.compile(r'\b\d{6}-\d{2}-\d{4}\b')
RE_MY_PHONE = re.compile(r'(?<!\d)(?:\+?60|0)\d(?:[\s().-]*\d){7,10}(?!\d)')
RE_LONG_DIGITS = re.compile(r'(?<!\d)\d(?:[\s.-]*\d){8,}(?!\d)')
RE_HANDLE = re.compile(r'(^|[\s(:])@[\w.]{3,}')


def scrub_pdpa_text(text: str) -> str:
    """Remove Malaysian personal contact & identity data for PDPA 2010/2024 compliance."""
    s = str(text or '')
    s = RE_URL.sub('[link removed]', s)
    s = RE_EMAIL.sub('[email removed]', s)
    s = RE_MYKAD.sub('[ic removed]', s)
    s = RE_MY_PHONE.sub('[phone removed]', s)
    s = RE_LONG_DIGITS.sub('[number removed]', s)
    s = RE_HANDLE.sub(r'\1[handle removed]', s)
    return ' '.join(s.split())


def salted_hash(prefix: str, raw_id: str, salt: str) -> str:
    digest = hashlib.sha256(f'{salt}:{prefix}:{raw_id.strip()}'.encode('utf-8')).hexdigest()[:16]
    return f'{prefix}_{digest}'


ENRICHMENT_FIELDS = (
    'intake_type', 'intake_cond', 'weight_kg', 'good_with_kids',
    'good_with_pets', 'house_trained', 'temperament_tag',
    'vet_severity_tier', 'last_confirmed_active_at',
)


def convert_day0(csv_path: Path, out_jsonl: Path, salt: str, enrichment_jsonl: Path | None = None) -> int:
    rows_written = 0
    enrich_records = []
    with csv_path.open('r', encoding='utf-8-sig', newline='') as f, out_jsonl.open('w', encoding='utf-8') as out:
        for row in csv.DictReader(f):
            pet_id = row['PetID'].strip()
            rescuer_hashed = salted_hash('RSC', row['RescuerID'], salt)
            profile = {
                'Name': scrub_pdpa_text(row.get('Name', ''))[:80],
                'Description': scrub_pdpa_text(row.get('Description', ''))[:10000],
                'Fee': float(row['Fee']) if '.' in str(row['Fee']) else int(row['Fee']),
            }
            for k in INT_FIELDS:
                profile[k] = int(row[k])
            record = {
                'PetID': pet_id,
                'RescuerID': rescuer_hashed,
                'published': row['published'].strip(),
                'snapshot': row['snapshot'].strip(),
                'profile': profile,
            }
            out.write(json.dumps(record, ensure_ascii=False) + '\n')
            # Capture optional structured intake/temperament/medical enrichment sidecar (PDPA-scrubbed)
            extra = {k: scrub_pdpa_text(row.get(k, '')) for k in ENRICHMENT_FIELDS if k in row and str(row.get(k, '')).strip()}
            if extra:
                if 'weight_kg' in extra:
                    try:
                        extra['weight_kg'] = float(extra['weight_kg'])
                    except ValueError:
                        del extra['weight_kg']
                if 'vet_severity_tier' in extra:
                    try:
                        extra['vet_severity_tier'] = int(extra['vet_severity_tier'])
                    except ValueError:
                        del extra['vet_severity_tier']
                enrich_records.append({'PetID': pet_id, 'RescuerID': rescuer_hashed, **extra})
            rows_written += 1
    if enrichment_jsonl is not None and enrich_records:
        with enrichment_jsonl.open('w', encoding='utf-8') as ef:
            for rec in enrich_records:
                ef.write(json.dumps(rec, ensure_ascii=False) + '\n')
    return rows_written


def convert_day7(csv_path: Path, out_jsonl: Path, salt: str, *, deduplicate: bool = True) -> int:
    rows_written = 0
    seen_ids = set()
    with csv_path.open('r', encoding='utf-8-sig', newline='') as f, out_jsonl.open('w', encoding='utf-8') as out:
        for row in csv.DictReader(f):
            ev_id = row['event_id'].strip()
            if deduplicate and ev_id:
                key = (row['PetID'].strip(), ev_id)
                if key in seen_ids:
                    continue
                seen_ids.add(key)
            verified = str(row.get('verified', '')).strip().lower() in ('true', '1', 'yes')
            rec = {
                'PetID': row['PetID'].strip(),
                'event_id': ev_id,
                'at': row['at'].strip(),
                'kind': row['kind'].strip().lower(),
                'verified': verified,
            }
            visitor = str(row.get('visitor', '')).strip()
            if visitor:
                rec['visitor'] = salted_hash('VIS', visitor, salt)
            out.write(json.dumps(rec, ensure_ascii=False) + '\n')
            rows_written += 1
    return rows_written


def convert_coverage(csv_path: Path, out_jsonl: Path) -> int:
    rows_written = 0
    with csv_path.open('r', encoding='utf-8-sig', newline='') as f, out_jsonl.open('w', encoding='utf-8') as out:
        for row in csv.DictReader(f):
            complete = str(row.get('complete', '')).strip().lower() in ('true', '1', 'yes')
            rec = {'PetID': row['PetID'].strip(), 'complete': complete}
            out.write(json.dumps(rec, ensure_ascii=False) + '\n')
            rows_written += 1
    return rows_written


def convert_day30(csv_path: Path, out_jsonl: Path) -> int:
    rows_written = 0
    with csv_path.open('r', encoding='utf-8-sig', newline='') as f, out_jsonl.open('w', encoding='utf-8') as out:
        for row in csv.DictReader(f):
            rec = {
                'PetID': row['PetID'].strip(),
                'observed': row['observed'].strip(),
                'status': row['status'].strip().lower(),
            }
            ev = str(row.get('event_at', '')).strip()
            if ev:
                rec['event_at'] = ev
            out.write(json.dumps(rec, ensure_ascii=False) + '\n')
            rows_written += 1
    return rows_written


def main():
    parser = argparse.ArgumentParser(description='Convert shelter pilot CSVs into PDPA-scrubbed JSONL.')
    parser.add_argument('--day0', type=Path, required=True)
    parser.add_argument('--day7', type=Path)
    parser.add_argument('--coverage', type=Path)
    parser.add_argument('--day30', type=Path)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--salt', type=str, required=True, help='Partner-held salt for hashing IDs')
    args = parser.parse_args()

    if len(args.salt.strip()) < 8:
        raise SystemExit('Provide a --salt with at least 8 characters for PDPA hashing.')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    enrich_path = args.out_dir / 'enrichment.jsonl'
    summary = {'listings': convert_day0(args.day0, args.out_dir / 'listings.jsonl', args.salt, enrichment_jsonl=enrich_path)}
    if enrich_path.exists():
        summary['enrichment_rows'] = sum(1 for _ in enrich_path.open('r', encoding='utf-8'))
    if args.day7:
        summary['events'] = convert_day7(args.day7, args.out_dir / 'events.jsonl', args.salt)
    if args.coverage:
        summary['coverage'] = convert_coverage(args.coverage, args.out_dir / 'coverage.jsonl')
    if args.day30:
        summary['outcomes'] = convert_day30(args.day30, args.out_dir / 'outcomes.jsonl')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
