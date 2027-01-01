"""Run temporal adoption forecasting on four shelter cohorts.

Uses strictly real, unfabricated open datasets already verified locally:
  1. Long Beach Animal Care Services (CA): 2024-2025 train -> 2026 unseen future eval
  2. Irvine Animal Care Center (CA): 2021-2023 train -> 2024-2025 unseen future eval
  3. Orange County Animal Care (CA): 2021-2022 train -> Jul 2023-Jun 2024 unseen future eval
  4. Austin Animal Center (TX): 2021-2022 train -> 2023 unseen future eval

Strictly separate from app/ (Option 1 competition baseline remains untouched).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

from orange_irvine_double_digit import excel_to_datetime, stream_xlsx
from track2_full_pipeline import evaluate_track2_cohort

LB_CSV = ROOT / 'data' / 'review' / 'external_shelters' / 'longbeach.csv'
FIG = ROOT / 'data' / 'review' / 'external_shelters' / 'figshare'
AUSTIN = ROOT / 'data' / 'review' / 'austin_benchmark'
OUT_MULTI = ROOT / 'data' / 'review' / 'track2_temporal_v2.json'
OUT_SINGLE = ROOT / 'data' / 'review' / 'track2_longbeach_v2.json'


def _map_intake_type(raw):
    s = str(raw or '').strip().upper()
    if 'SURRENDER' in s:
        return 'owner_surrender'
    if 'CONFISCATE' in s or 'SEIZED' in s or 'CRUELTY' in s or 'EUTH' in s:
        return 'confiscated'
    if 'TRANSFER' in s or 'RETURN' in s:
        return 'transfer'
    return 'stray'


def _map_cond(raw, temp_raw=''):
    s = f'{raw or ""} {temp_raw or ""}'.strip().upper()
    vet = 0
    if any(k in s for k in ('SEVERE', 'CRITICAL', 'FRACTURE', 'URGENT', 'MED', 'SICK')):
        vet = 3 if ('SEVERE' in s or 'CRITICAL' in s or 'FRACTURE' in s) else 2
    elif any(k in s for k in ('MODERATE', 'UNDER AGE', 'AGED', 'NURSING', 'PREGNANT')):
        vet = 2
    elif any(k in s for k in ('MILD', 'ILL', 'INJURED', 'SPACE')):
        vet = 1
    temp = 'friendly'
    if any(k in s for k in ('FERAL', 'FRACTIOUS', 'AGGRESS', 'BEHAVIOR', 'UNSOCIAL', 'DANGER')):
        temp = 'reactive'
    elif any(k in s for k in ('SHY', 'TIMID', 'FEAR', 'NERVOUS')):
        temp = 'shy'
    return vet, temp


def _parse_austin_age_months(series):
    vals = []
    for raw in series.astype(str):
        parts = raw.strip().lower().split()
        if len(parts) < 2:
            vals.append(np.nan)
            continue
        try:
            n = float(parts[0])
        except ValueError:
            vals.append(np.nan)
            continue
        unit = parts[1]
        if 'year' in unit:
            vals.append(n * 12.0)
        elif 'month' in unit:
            vals.append(n)
        elif 'week' in unit:
            vals.append(n / 4.345)
        elif 'day' in unit:
            vals.append(n / 30.4375)
        else:
            vals.append(np.nan)
    s = pd.Series(vals, dtype=float).clip(0.0, 240.0)
    return s.fillna(12.0)


def _build_records_from_table(df, cutoff_iso, *, default_rescuer='SHELTER'):
    """Shared leak-free cohort converter: computes pre-cutoff static baseline + breed prior logit."""
    # Unknown-time weight, temperament, names and altered status use constants.
    # Only Austin explicitly labels its sex field as known at intake.
    df = df.sort_values('in_dt').reset_index(drop=True)
    cutoff_ts = pd.Timestamp(cutoff_iso)
    max_dt = df['in_dt'].max()
    is_adopted = df['out_type_u'].eq('ADOPTION')
    eff_end = df['out_dt'].fillna(max_dt)
    dur_days = ((eff_end - df['in_dt']).dt.total_seconds() / 86400.0).clip(lower=0.0)

    mature = df['in_dt'] + pd.Timedelta(days=30)
    tr_static = (mature < cutoff_ts) & ((is_adopted & df['out_dt'].notna()) | (dur_days > 30.0))
    y_static = (dur_days > 30.0).astype(int)

    # Strictly pre-cutoff smoothed breed prior (Empirical Bayes, zero future leakage)
    breed_key = df['species'].astype(str) + '|' + df['breed'].astype(str).str.upper().str.strip()
    # As-of lookup excludes the current animal's own label and all immature outcomes.
    asof = df.in_dt.clip(upper=cutoff_ts)
    def history(idx):
        known = idx[tr_static.to_numpy()[idx]]
        count = mature.iloc[known].searchsorted(asof.iloc[idx], side='left')
        total = np.r_[0, y_static.iloc[known].to_numpy().cumsum()]
        return count,total[count]
    n,total = history(np.arange(len(df)))
    prior = (total+5)/(n+10)
    breed_p = np.empty(len(df))
    for idx in breed_key.groupby(breed_key).indices.values():
        n,total = history(idx)
        breed_p[idx] = (total+10*prior[idx])/(n+10)
    breed_p = breed_p.clip(.03,.97)
    breed_logit = logit(breed_p)

    # Static Day-0 profile-only baseline (species, age, altered, black, has_name) matching PetFinder.my Day 0
    X_static = np.column_stack([
        (df['species'] == 2).astype(float),
        np.log1p(df['age_months'].to_numpy(dtype=float)),
        df['is_altered'].to_numpy(dtype=float),
        df['is_black'].to_numpy(dtype=float),
        df['has_name'].to_numpy(dtype=float),
    ])
    static_clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500)).fit(
        X_static[tr_static], y_static[tr_static]
    )
    p_static = np.clip(static_clf.predict_proba(X_static)[:, 1], 0.02, 0.98)
    for block in np.array_split(np.flatnonzero((df.in_dt < cutoff_ts).to_numpy()), 8):
        if not block.size:
            continue
        past = tr_static & (mature < df.in_dt.iloc[block[0]])
        p_static[block] = prior[block]
        if y_static[past].nunique() == 2:
            historical = make_pipeline(StandardScaler(), LogisticRegression(C=.5,max_iter=500))
            historical.fit(X_static[past],y_static[past])
            p_static[block] = historical.predict_proba(X_static[block])[:,1].clip(.02,.98)

    records = []
    for i, row in df.iterrows():
        out_type = row['out_type_u']
        has_out = pd.notna(row['out_dt'])
        if out_type == 'ADOPTION' and has_out:
            status = 'adopted'
            event_at = row['out_dt'].isoformat()
            observed = event_at
        elif not has_out:
            status = 'active'
            event_at = ''
            observed = max_dt.isoformat()
        else:
            status = 'withdrawn'
            event_at = row['out_dt'].isoformat()
            observed = event_at

        vet, temp = _map_cond(row['intake_cond'], row.get('temp_raw', ''))
        records.append(dict(
            PetID=str(row['animal_id']),
            RescuerID=str(row['rescuer'] or default_rescuer),
            published=row['in_dt'].isoformat(),
            observed=observed,
            last_confirmed_active_at=observed,
            status=status,
            event_at=event_at,
            Type=int(row['species']),
            Age=float(row['age_months']),
            Quantity=1,
            intake_type=_map_intake_type(row['intake_type']),
            temperament_tag=temp,
            weight_kg=float(row['weight_kg']),
            vet_severity_tier=vet,
            is_altered=float(row['is_altered']),
            is_black=float(row['is_black']),
            has_name=float(row['has_name']),
            breed_prior_logit=float(breed_logit[i]),
            frozen_day0_prob=float(p_static[i]),
            Description='',
            impressions_7d=0,
            views_7d=0,
            unique_visitors_7d=0,
            inquiries_7d=0,
            replies_7d=0,
            median_reply_hours=24.0,
        ))
    return records, cutoff_iso


def load_longbeach_cohort(start_year=2024, cutoff_year=2026):
    df = pd.read_csv(LB_CSV, low_memory=False)
    df['animal_type_u'] = df['animal_type'].astype(str).str.upper().str.strip()
    df = df[df['animal_type_u'].isin(['DOG', 'CAT'])].copy()
    df['in_dt'] = pd.to_datetime(df['intake_date'], errors='coerce', utc=True)
    df['out_dt'] = pd.to_datetime(df['outcome_date'], errors='coerce', utc=True)
    df['dob_dt'] = pd.to_datetime(df['dob'], errors='coerce', utc=True)
    df = df[df['in_dt'].notna() & (df['in_dt'].dt.year >= start_year)].copy()
    age_m = ((df['in_dt'] - df['dob_dt']).dt.total_seconds() / (86400.0 * 30.4375)).clip(0.0, 240.0)
    tbl = pd.DataFrame(dict(
        animal_id=df['animal_id'].astype(str),
        rescuer=df['jurisdiction'].fillna('LONG_BEACH').astype(str),
        in_dt=df['in_dt'],
        out_dt=df['out_dt'],
        out_type_u=df['outcome_type'].fillna('').astype(str).str.upper().str.strip(),
        species=np.where(df['animal_type_u'] == 'CAT', 2, 1),
        age_months=age_m.fillna(12.0),
        intake_type=df['intake_type'].fillna(''),
        intake_cond=df['intake_cond'].fillna(''),
        temp_raw='',
        weight_kg=5.0,
        is_altered=0.5,
        is_black=df['primary_color'].astype(str).str.upper().str.contains('BLACK', regex=False).astype(float),
        has_name=0.5,
        breed=df['primary_color'].fillna('UNKNOWN').astype(str),
    ))
    return _build_records_from_table(tbl, f'{cutoff_year}-01-01T00:00:00+00:00', default_rescuer='LONG_BEACH')


def load_irvine_cohort():
    path = FIG / 'irvine/Irvine 20251008 Attachment A.xlsx'
    keep = [
        'animal_id', 'animal_type', 'sex', 'dob', 'primary_color', 'primary_breed',
        'last weigh', 'intake_type', 'intake_date', 'intake_cond', 'jurisdiction',
        'outcome_type', 'outcome_date',
    ]
    df = stream_xlsx(path, keep, col_overrides={38: 'outcome_date'})
    df['animal_type_u'] = df['animal_type'].astype(str).str.upper().str.strip()
    df = df[df['animal_type_u'].isin(['DOG', 'CAT'])].copy()
    df['in_dt'] = pd.to_datetime(excel_to_datetime(df['intake_date']), utc=True)
    df['out_dt'] = pd.to_datetime(excel_to_datetime(df['outcome_date']), utc=True)
    df['dob_dt'] = pd.to_datetime(excel_to_datetime(df['dob']), utc=True)
    df = df[df['in_dt'].notna() & (df['in_dt'].dt.year >= 2021) & (df['in_dt'] <= '2025-06-01T00:00:00+00:00')].copy()
    age_m = ((df['in_dt'] - df['dob_dt']).dt.total_seconds() / (86400.0 * 30.4375)).clip(0.0, 240.0)
    tbl = pd.DataFrame(dict(
        animal_id=df['animal_id'].astype(str),
        rescuer=df['jurisdiction'].replace('', 'IRVINE').fillna('IRVINE').astype(str),
        in_dt=df['in_dt'],
        out_dt=df['out_dt'],
        out_type_u=df['outcome_type'].fillna('').astype(str).str.upper().str.strip(),
        species=np.where(df['animal_type_u'] == 'CAT', 2, 1),
        age_months=age_m.fillna(12.0),
        intake_type=df['intake_type'].fillna(''),
        intake_cond=df['intake_cond'].fillna(''),
        temp_raw='',
        weight_kg=5.0,
        is_altered=0.5,
        is_black=df['primary_color'].astype(str).str.upper().str.contains('BLACK', regex=False).astype(float),
        has_name=0.5,
        breed=df['primary_breed'].fillna('UNKNOWN').astype(str),
    ))
    return _build_records_from_table(tbl, '2024-06-01T00:00:00+00:00', default_rescuer='IRVINE')


def load_orange_county_cohort():
    path = FIG / 'orange_county/24-5928 Intakes and Outcomes 2018 to 20241020_1.xlsx'
    keep = [
        'animal_id', 'animal_type', 'sex', 'dob', 'primary_breed', 'primary_color',
        'jurisdiction', 'intake_type', 'intake_cond', 'intake_date', 'temperament',
        'outcome_type', 'outcome_date',
    ]
    df = stream_xlsx(path, keep)
    df['animal_type_u'] = df['animal_type'].astype(str).str.upper().str.strip()
    df = df[df['animal_type_u'].isin(['DOG', 'CAT'])].copy()
    df['in_dt'] = pd.to_datetime(excel_to_datetime(df['intake_date']), utc=True)
    df['out_dt'] = pd.to_datetime(excel_to_datetime(df['outcome_date']), utc=True)
    df['dob_dt'] = pd.to_datetime(excel_to_datetime(df['dob']), utc=True)
    df = df[df['in_dt'].notna() & (df['in_dt'] >= '2022-01-01T00:00:00+00:00') & (df['in_dt'] <= '2024-06-30T00:00:00+00:00')].copy()
    age_m = ((df['in_dt'] - df['dob_dt']).dt.total_seconds() / (86400.0 * 30.4375)).clip(0.0, 240.0)
    tbl = pd.DataFrame(dict(
        animal_id=df['animal_id'].astype(str),
        rescuer=df['jurisdiction'].replace('', 'ORANGE_COUNTY').fillna('ORANGE_COUNTY').astype(str),
        in_dt=df['in_dt'],
        out_dt=df['out_dt'],
        out_type_u=df['outcome_type'].fillna('').astype(str).str.upper().str.strip(),
        species=np.where(df['animal_type_u'] == 'CAT', 2, 1),
        age_months=age_m.fillna(12.0),
        intake_type=df['intake_type'].fillna(''),
        intake_cond=df['intake_cond'].fillna(''),
        temp_raw='',
        weight_kg=5.0,
        is_altered=0.5,
        is_black=df['primary_color'].astype(str).str.upper().str.contains('BLACK', regex=False).astype(float),
        has_name=0.5,
        breed=df['primary_breed'].fillna('UNKNOWN').astype(str),
    ))
    return _build_records_from_table(tbl, '2023-07-01T00:00:00+00:00', default_rescuer='ORANGE_COUNTY')


def load_austin_cohort():
    a = pd.read_csv(AUSTIN / 'wter-evkm.csv', low_memory=False)
    b = pd.read_csv(AUSTIN / '9t4d-g238.csv', low_memory=False)
    a = a[a['animal_id'].notna() & ~a['animal_id'].duplicated(keep=False)]
    b = b[b['animal_id'].notna() & ~b['animal_id'].duplicated(keep=False)]
    df = a.merge(b, on='animal_id', how='left')
    df['animal_type_u'] = df['animal_type'].astype(str).str.upper().str.strip()
    df = df[df['animal_type_u'].isin(['DOG', 'CAT'])].copy()
    df['in_dt'] = pd.to_datetime(df['datetime_x'].astype(str).str[:10], format='%Y-%m-%d', errors='coerce', utc=True)
    df['out_dt'] = pd.to_datetime(df['datetime_y'].astype(str).str[:10], format='%Y-%m-%d', errors='coerce', utc=True)
    df = df[df['in_dt'].notna() & (df['in_dt'].dt.year.between(2021, 2023))].reset_index(drop=True)
    tbl = pd.DataFrame(dict(
        animal_id=df['animal_id'].astype(str),
        rescuer='AUSTIN_' + df['intake_type'].fillna('STRAY').astype(str).str.upper().str[:12],
        in_dt=df['in_dt'],
        out_dt=df['out_dt'],
        out_type_u=df['outcome_type'].fillna('').astype(str).str.upper().str.strip(),
        species=np.where(df['animal_type_u'] == 'CAT', 2, 1),
        age_months=_parse_austin_age_months(df['age_upon_intake']).to_numpy(),
        intake_type=df['intake_type'].fillna(''),
        intake_cond=df['intake_condition'].fillna(''),
        temp_raw='',
        weight_kg=5.0,
        is_altered=df['sex_upon_intake'].astype(str).str.upper().str.contains('NEUTERED|SPAYED', regex=True).astype(float),
        is_black=df['color'].astype(str).str.upper().str.contains('BLACK', regex=False).astype(float),
        has_name=0.5,
        breed=df['breed'].fillna('UNKNOWN').astype(str),
    ))
    return _build_records_from_table(tbl, '2023-01-01T00:00:00+00:00', default_rescuer='AUSTIN')


def _summarize(rep):
    d0 = rep['metrics']['day0_static']
    t2 = rep['metrics']['day0_structured_survival_velocity']
    s1 = rep['metrics']['stage1_high_confidence']
    sp = rep['metrics'].get('by_species', {})
    return {
        'n_total': rep['n_total'],
        'n_eval_uncensored': rep['n_eval_uncensored'],
        'n_censored_before_30': rep['n_censored_before_30'],
        'static_auc': round(d0['roc_auc'], 4),
        'track2_auc': round(t2['roc_auc'], 4),
        'delta_auc': round(t2['roc_auc'] - d0['roc_auc'], 4),
        'track2_pr_auc': round(t2['pr_auc'], 4),
        'track2_acc': round(t2['accuracy'], 4),
        'track2_prec': round(t2['precision'], 4),
        'track2_rec': round(t2['recall'], 4),
        'track2_f1': round(t2['f1'], 4),
        'track2_spec': round(t2['specificity'], 4) if t2['specificity'] is not None else None,
        'track2_brier': round(t2['brier'], 4),
        'track2_ece': round(t2['ece_10'], 4),
        'recal_ece': round(rep['recalibration']['selected_metrics']['ece_10'], 4),
        'recal_healthy': rep['recalibration']['healthy'],
        'stage1_cov': round(rep['stage1_coverage'], 4),
        'stage1_acc': round(s1['accuracy'], 4) if s1 else None,
        'stage1_spec': round(s1['specificity'], 4) if (s1 and s1['specificity'] is not None) else None,
        'dog_auc': round(sp['dog']['roc_auc'], 4) if 'dog' in sp and sp['dog']['roc_auc'] else None,
        'cat_auc': round(sp['cat']['roc_auc'], 4) if 'cat' in sp and sp['cat']['roc_auc'] else None,
        'puppy_bias': round(rep['recalibration']['subgroups']['puppies']['bias'], 4) if 'puppies' in rep['recalibration']['subgroups'] else None,
    }


def main():
    cohorts = {}
    for name, loader in [
        ('long_beach_ca', load_longbeach_cohort),
        ('irvine_ca', load_irvine_cohort),
        ('orange_county_ca', load_orange_county_cohort),
        ('austin_tx', load_austin_cohort),
    ]:
        print(f'Running Track 2 upgraded pipeline on {name}...', flush=True)
        recs, cut = loader()
        rep = evaluate_track2_cohort(recs, cut)
        cohorts[name] = rep
        if name == 'long_beach_ca':
            OUT_SINGLE.write_text(json.dumps(rep, indent=2), encoding='utf-8')
        print(f'  {name}: {json.dumps(_summarize(rep))}', flush=True)

    summary = {k: _summarize(v) for k, v in cohorts.items()}
    OUT_MULTI.write_text(json.dumps({'summary': summary, 'cohorts': cohorts}, indent=2), encoding='utf-8')
    print('\n=== 4-SHELTER SUMMARY ===')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
