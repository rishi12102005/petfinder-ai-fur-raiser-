"""Track 2B: 8-Shelter Cross-Shelter Leave-One-Shelter-Out (LOSO) Competing-Risk Survival Engine.

Unifies >600,000 real municipal shelter stays across 8 US shelters into one standardized,
strictly Day-0 intake-only schema (zero post-intake leakage: Irvine `last weigh` and
Orange County `temperament/level/due_out/hold_notify` are strictly EXCLUDED).

Shelters:
  1. Austin Animal Center (TX)          [stays.parquet, 2013-2026]
  2. San Jose Animal Care Center (CA)   [stays.parquet, 2021-2026]
  3. Long Beach Animal Care (CA)        [stays.parquet, 2013-2026]
  4. Montgomery County (MD)             [stays.parquet, 2017-2026]
  5. Sonoma County (CA)                 [kaggle_sonoma, 2013-2023]
  6. Dallas Animal Services (TX)        [kaggle_dallas, 2017-2021]
  7. Orange County Animal Care (CA)     [figshare xlsx, 2018-2024]
  8. Irvine Animal Care Center (CA)     [figshare xlsx, 2018-2025]

Evaluations (both Eventual Adoptions >=30d AND All-Intake Competing-Risk not_adopted_30d):
  - Zero-Shot LOSO: train on 7 shelters ONLY -> test on 8th completely unseen shelter
  - Few-Shot Adapted LOSO: adapt zero-shot model using ONLY 500 earliest historical rows of
    the unseen shelter -> evaluate strictly on later held-out future window
  - Single-Shelter Local Baseline: trained only on that shelter's earlier years
  - Pooled 8-Shelter Temporal Model: trained on all 8 shelters' earlier years -> test on future window

Outputs saved to data/review/track2_loso_shelter/ (app/ untouched).
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

from orange_irvine_double_digit import excel_to_datetime, stream_xlsx
from verify_run import DATA

EXT = DATA / 'review/external_extracted'
FIG = DATA / 'review/external_shelters/figshare'
DEST = DATA / 'review/track2_loso_shelter'
DEST.mkdir(parents=True, exist_ok=True)

BREED_RULES = [
    ('domestic_shorthair', ('domestic shorthair', 'dsh', 'domestic short')),
    ('domestic_mediumhair', ('domestic medium', 'dmh')),
    ('domestic_longhair', ('domestic long', 'dlh')),
    ('siamese', ('siamese', 'snowshoe', 'tonkinese')),
    ('pit_bull', ('pit bull', 'pitbull', 'staffordshire', 'american bully', 'am pit')),
    ('chihuahua', ('chihuahua', 'chi ')),
    ('german_shepherd', ('german shepherd', 'gsd', 'malinois')),
    ('labrador', ('labrador', 'lab ')),
    ('husky', ('husky', 'malamute', 'samoyed')),
    ('poodle', ('poodle', 'doodle', 'maltipoo', 'cockapoo')),
    ('terrier', ('terrier', 'schnauzer', 'yorkie', 'yorkshire', 'jack russell')),
    ('retriever', ('retriever', 'golden')),
    ('beagle_hound', ('beagle', 'hound', 'dachshund', 'basset', 'greyhound')),
    ('shepherd_herding', ('shepherd', 'collie', 'corgi', 'australian cattle', 'heeler', 'kelpie')),
    ('boxer_bully', ('boxer', 'bulldog', 'mastiff', 'rottweiler', 'cane corso', 'great dane')),
    ('spaniel_toy', ('spaniel', 'shih tzu', 'maltese', 'pomeranian', 'pug', 'bichon', 'papillon', 'pekinese')),
]

COLOR_RULES = [
    ('tabby', ('tabby', 'torbie', 'lynx')),
    ('calico', ('calico', 'tricolor', 'tri')),
    ('tortie', ('tortie', 'tortoiseshell')),
    ('black_white', ('black/white', 'white/black', 'tuxedo', 'blk/wht')),
    ('black', ('black', 'blk')),
    ('white', ('white', 'wht', 'cream', 'ivory')),
    ('brown', ('brown', 'brn', 'chocolate', 'choc', 'liver', 'brindle')),
    ('tan_fawn', ('tan', 'fawn', 'buff', 'yellow', 'gold', 'apricot', 'blond')),
    ('orange', ('orange', 'ginger', 'red', 'flame')),
    ('gray_blue', ('gray', 'grey', 'blue', 'silver', 'lilac')),
]


def canon_map(series: pd.Series, rules, default='other'):
    s = series.fillna('').astype(str).str.lower().str.strip()
    out = np.full(len(s), default, dtype=object)
    for label, pats in rules:
        m = np.zeros(len(s), dtype=bool)
        for p in pats:
            m |= s.str.contains(p, regex=False).to_numpy()
        out = np.where((out == default) & m, label, out)
    return out


def canon_sex_altered(sex_series: pd.Series, alt_series: pd.Series | None = None):
    s = sex_series.fillna('').astype(str).str.lower().str.strip()
    is_m = s.str.contains('male') & ~s.str.contains('female') | s.isin(['m', 'n', 'nm', 'mn'])
    is_f = s.str.contains('female') | s.isin(['f', 's', 'sf', 'fs'])
    if alt_series is not None:
        a_raw = alt_series.astype(object).fillna(-1)
        altered = np.where(a_raw.astype(str).str.lower().isin(['true', '1', '1.0', 'yes']), 1,
                  np.where(a_raw.astype(str).str.lower().isin(['false', '0', '0.0', 'no']), 0, -1))
    else:
        altered = np.where(s.str.contains('neuter|spay|altered') | s.isin(['n', 's', 'nm', 'sf', 'mn', 'fs']), 1,
                  np.where(s.str.contains('intact') | s.isin(['m', 'f']), 0, -1))
    sex_group = np.where(is_m & (altered == 1), 'neutered_male',
                np.where(is_f & (altered == 1), 'spayed_female',
                np.where(is_m & (altered == 0), 'intact_male',
                np.where(is_f & (altered == 0), 'intact_female',
                np.where(is_m, 'male_unk', np.where(is_f, 'female_unk', 'unknown'))))))
    return sex_group, altered.astype(float)


def canon_intake_type(series: pd.Series):
    s = series.fillna('').astype(str).str.lower().str.strip()
    return np.where(s.str.contains('stray|found|abandon'), 'stray',
           np.where(s.str.contains('owner|surrender|relinquish'), 'owner_surrender',
           np.where(s.str.contains('return|adopt'), 'return',
           np.where(s.str.contains('transfer|rescue'), 'transfer',
           np.where(s.str.contains('confiscat|seiz|quarant|cruelty|bite|welfare|public assist'), 'confiscate_assist',
           np.where(s.str.contains('born'), 'born_in_care', 'other'))))))


def canon_intake_cond(series: pd.Series):
    s = series.fillna('').astype(str).str.lower().str.strip()
    return np.where(s.str.contains('normal|healthy|treatable/manageable') & ~s.str.contains('sick|injur|feral|nursing'), 'normal',
           np.where(s.str.contains('injur|trauma|fractur|wound'), 'injured',
           np.where(s.str.contains('sick|ill|med|treat|uri|parvo|ringworm|diseas'), 'sick',
           np.where(s.str.contains('nurs|neonat|underage|infant|bottle'), 'neonatal',
           np.where(s.str.contains('feral|behav|aggress|fear|shy|wild|fractious'), 'behavior_feral',
           np.where(s.str.contains('aged|geriatric|senior'), 'aged',
           np.where(s.str.contains('pregnan'), 'pregnant', 'other')))))))


def load_all_8_shelters() -> pd.DataFrame:
    cache = DEST / 'unified_8_shelters.parquet'
    if cache.exists():
        df = pd.read_parquet(cache)
        print(f'[cached] {cache.name}: {len(df):,} rows across {df["shelter"].nunique()} shelters', flush=True)
        return df

    frames = []

    # 1-4: Austin, San Jose, Long Beach, Montgomery (stays.parquet)
    stays = pd.read_parquet(EXT / 'kaggle_us_multi_shelter/stays.parquet')
    for sh in stays['shelter'].unique():
        sub = stays[stays['shelter'] == sh].copy()
        sex_g, alt = canon_sex_altered(sub['sex'], sub['altered'])
        frames.append(pd.DataFrame({
            'shelter': sh,
            'species': sub['species'].astype(str).str.lower().str.strip(),
            'sex_group': sex_g,
            'altered': alt,
            'breed': sub['breed'].astype(str),
            'color': sub['color'].astype(str),
            'age_years': pd.to_numeric(sub['age_years_at_intake'], errors='coerce'),
            'has_name': sub['has_name'].fillna(False).astype(int),
            'is_mixed': sub['mixed_breed'].fillna(False).astype(int),
            'intake_type': canon_intake_type(sub['intake_type_raw'].fillna(sub['intake_type'])),
            'intake_cond': canon_intake_cond(sub['intake_condition_raw'].fillna(sub['intake_condition'])),
            'stay_number': pd.to_numeric(sub['stay_number'], errors='coerce').fillna(1.0),
            'intake_date': pd.to_datetime(sub['intake_date'], errors='coerce'),
            'outcome_date': pd.to_datetime(sub['outcome_date'], errors='coerce'),
            'days': pd.to_numeric(sub['days_in_shelter'], errors='coerce'),
            'is_adopted': sub['outcome_type'].astype(str).str.lower().str.contains('adopt').astype(int),
        }))

    # 5: Sonoma County (CA)
    son = pd.read_csv(EXT / 'kaggle_sonoma/Animal_Shelter_Intake_and_Outcome.csv', low_memory=False)
    ind = pd.to_datetime(son['Intake Date'], errors='coerce')
    dob = pd.to_datetime(son['Date Of Birth'], errors='coerce')
    sex_g, alt = canon_sex_altered(son['Sex'])
    frames.append(pd.DataFrame({
        'shelter': 'Sonoma County (CA)',
        'species': son['Type'].astype(str).str.lower().str.strip(),
        'sex_group': sex_g,
        'altered': alt,
        'breed': son['Breed'].astype(str),
        'color': son['Color'].astype(str),
        'age_years': (ind - dob).dt.days / 365.25,
        'has_name': son['Name'].fillna('').astype(str).str.strip().ne('').astype(int),
        'is_mixed': son['Breed'].fillna('').astype(str).str.lower().str.contains('mix|/').astype(int),
        'intake_type': canon_intake_type(son['Intake Type']),
        'intake_cond': canon_intake_cond(son['Intake Condition']),
        'stay_number': son.groupby('Animal ID').cumcount() + 1,
        'intake_date': ind,
        'outcome_date': pd.to_datetime(son['Outcome Date'], errors='coerce'),
        'days': pd.to_numeric(son['Days in Shelter'], errors='coerce'),
        'is_adopted': son['Outcome Type'].astype(str).str.lower().str.contains('adopt').astype(int),
    }))

    # 6: Dallas Animal Services (TX)
    dal = pd.read_csv(EXT / 'kaggle_dallas/shelterdata2017-2021.csv', low_memory=False)
    d_in = pd.to_datetime(dal['Intake_Date'], errors='coerce')
    d_out = pd.to_datetime(dal['Outcome_Date'], errors='coerce')
    frames.append(pd.DataFrame({
        'shelter': 'Dallas Animal Services (TX)',
        'species': dal['Animal_Type'].astype(str).str.lower().str.strip(),
        'sex_group': 'unknown',
        'altered': -1.0,
        'breed': dal['Animal_Breed'].astype(str),
        'color': 'other',
        'age_years': np.nan,
        'has_name': dal['Chip_Status'].fillna('').astype(str).str.lower().str.contains('scan chip').astype(int),
        'is_mixed': dal['Animal_Breed'].fillna('').astype(str).str.lower().str.contains('mix|/').astype(int),
        'intake_type': canon_intake_type(dal['Intake_Type'].astype(str) + ' ' + dal['Intake_Subtype'].fillna('').astype(str)),
        'intake_cond': canon_intake_cond(dal['Intake_Condition'].astype(str) + ' ' + dal['Reason'].fillna('').astype(str)),
        'stay_number': pd.to_numeric(dal['Activity_Sequence'], errors='coerce').fillna(1.0),
        'intake_date': d_in,
        'outcome_date': d_out,
        'days': (d_out - d_in).dt.days,
        'is_adopted': dal['Outcome_Type'].astype(str).str.lower().str.contains('adopt').astype(int),
    }))

    # 7: Orange County (CA) - STRICTLY Day-0 intake columns (no temperament/level/due_out/hold_notify)
    oc = stream_xlsx(
        FIG / 'orange_county/24-5928 Intakes and Outcomes 2018 to 20241020_1.xlsx',
        ['animal_id', 'animal_type', 'sex', 'dob', 'years_old', 'months_old', 'primary_breed',
         'secondary_breed', 'primary_color', 'intake_tot', 'intake_type', 'intake_cond',
         'intake_date', 'outcome_type', 'outcome_date'],
    )
    oc_in = excel_to_datetime(oc['intake_date'])
    oc_out = excel_to_datetime(oc['outcome_date'])
    oc_dob = excel_to_datetime(oc['dob'])
    age_d = (oc_in - oc_dob).dt.days
    yrs = pd.to_numeric(oc['years_old'], errors='coerce')
    mos = pd.to_numeric(oc['months_old'], errors='coerce')
    age_y = np.where(age_d.notna() & (age_d >= 0), age_d / 365.25,
            np.where(yrs.notna() | mos.notna(), yrs.fillna(0) + mos.fillna(0) / 12.0, np.nan))
    sex_g, alt = canon_sex_altered(oc['sex'])
    frames.append(pd.DataFrame({
        'shelter': 'Orange County (CA)',
        'species': oc['animal_type'].astype(str).str.lower().str.strip(),
        'sex_group': sex_g,
        'altered': alt,
        'breed': oc['primary_breed'].astype(str),
        'color': oc['primary_color'].astype(str),
        'age_years': age_y,
        'has_name': 0,
        'is_mixed': (oc['secondary_breed'].fillna('').astype(str).str.strip().ne('') |
                     oc['primary_breed'].fillna('').astype(str).str.lower().str.contains('mix')).astype(int),
        'intake_type': canon_intake_type(oc['intake_type']),
        'intake_cond': canon_intake_cond(oc['intake_cond']),
        'stay_number': pd.to_numeric(oc['intake_tot'], errors='coerce').fillna(1.0),
        'intake_date': oc_in,
        'outcome_date': oc_out,
        'days': (oc_out - oc_in).dt.days,
        'is_adopted': oc['outcome_type'].astype(str).str.strip().str.upper().eq('ADOPTION').astype(int),
    }))

    # 8: Irvine (CA) - STRICTLY Day-0 intake columns (explicitly EXCLUDES `last weigh`!)
    irv = stream_xlsx(
        FIG / 'irvine/Irvine 20251008 Attachment A.xlsx',
        ['animal_id', 'animal_type', 'sex', 'dob', 'primary_color', 'primary_breed',
         'secondary_breed', 'intake_type', 'intake_date', 'intake_cond', 'outcome_type', 'outcome_date'],
        col_overrides={38: 'outcome_date'},
    )
    irv_in = excel_to_datetime(irv['intake_date'])
    irv_out = excel_to_datetime(irv['outcome_date'])
    irv_dob = excel_to_datetime(irv['dob'])
    sex_g, alt = canon_sex_altered(irv['sex'])
    frames.append(pd.DataFrame({
        'shelter': 'Irvine Animal Care (CA)',
        'species': irv['animal_type'].astype(str).str.lower().str.strip(),
        'sex_group': sex_g,
        'altered': alt,
        'breed': irv['primary_breed'].astype(str),
        'color': irv['primary_color'].astype(str),
        'age_years': (irv_in - irv_dob).dt.days / 365.25,
        'has_name': 0,
        'is_mixed': (irv['secondary_breed'].fillna('').astype(str).str.strip().ne('') |
                     irv['primary_breed'].fillna('').astype(str).str.lower().str.contains('mix')).astype(int),
        'intake_type': canon_intake_type(irv['intake_type']),
        'intake_cond': canon_intake_cond(irv['intake_cond']),
        'stay_number': irv.groupby('animal_id').cumcount() + 1,
        'intake_date': irv_in,
        'outcome_date': irv_out,
        'days': (irv_out - irv_in).dt.days,
        'is_adopted': irv['outcome_type'].astype(str).str.strip().str.upper().eq('ADOPTION').astype(int),
    }))

    df = pd.concat(frames, ignore_index=True)
    df = df[df['species'].isin(['dog', 'cat'])].copy()
    df = df[df['intake_date'].notna() & df['days'].notna() & (df['days'] >= 0) & (df['days'] <= 1500)].copy()
    df['age_years'] = df['age_years'].where((df['age_years'] >= 0) & (df['age_years'] <= 25), np.nan)
    df['breed_canon'] = canon_map(df['breed'], BREED_RULES, 'other')
    df['color_canon'] = canon_map(df['color'], COLOR_RULES, 'other')
    df['year'] = df['intake_date'].dt.year.astype(int)
    df['long_stay_30'] = (df['days'] >= 30).astype(int)
    df['not_adopted_30d'] = (~((df['is_adopted'] == 1) & (df['days'] < 30))).astype(int)

    # Add strictly causal, dimensionless shelter-normalized temporal features per shelter
    out_parts = []
    day_ns = int(86400 * 1e9)
    for sh, g in df.groupby('shelter', sort=False):
        g = g.sort_values('intake_date').reset_index(drop=True)
        n = len(g)
        in_ns = g['intake_date'].astype('int64').to_numpy()
        out_ns = g['outcome_date'].fillna(pd.Timestamp('2099-01-01')).astype('int64').to_numpy()
        in_day = (in_ns // day_ns).astype(np.int64)
        out_day = (out_ns // day_ns).astype(np.int64)
        min_d, max_d = int(in_day.min()), int(in_day.max()) + 2

        # Daily active census (dimensionless relative to trailing 365d mean census)
        delta = np.zeros(max_d - min_d + 2, dtype=np.int64)
        np.add.at(delta, in_day - min_d, 1)
        vo = (out_day >= min_d) & (out_day <= max_d)
        np.add.at(delta, out_day[vo] - min_d + 1, -1)
        census_daily = np.cumsum(delta).astype(float)
        cs_c = np.concatenate([[0.0], np.cumsum(census_daily)])
        d_idx = np.clip(in_day - min_d, 0, len(census_daily) - 1)
        active = census_daily[d_idx]
        lo_365 = np.maximum(d_idx - 365, 0)
        mean_365 = (cs_c[d_idx] - cs_c[lo_365]) / np.maximum(d_idx - lo_365, 1)
        congestion_ratio = np.where((d_idx >= 30) & (mean_365 > 1), active / mean_365, 1.0)

        # Intake surge ratio (30d vs 90d/3)
        in_30 = np.arange(n) - np.searchsorted(in_ns, in_ns - 30 * day_ns, side='left')
        in_90 = np.arange(n) - np.searchsorted(in_ns, in_ns - 90 * day_ns, side='left')
        surge_ratio = (in_30 + 1.0) / np.maximum(in_90 / 3.0 + 1.0, 1.0)

        # Same-species share in trailing 30d
        is_dog = (g['species'] == 'dog').to_numpy(float)
        dog_cs = np.concatenate([[0.0], np.cumsum(is_dog)])
        l30 = np.searchsorted(in_ns, in_ns - 30 * day_ns, side='left')
        dog_30 = dog_cs[np.arange(n)] - dog_cs[l30]
        sp_share_30 = np.where(is_dog == 1, (dog_30 + 1.0) / (in_30 + 2.0), (in_30 - dog_30 + 1.0) / (in_30 + 2.0))

        # Strictly causal past-outcome metrics (ONLY outcomes with outcome_date < intake_date)
        ex = g[g['outcome_date'].notna()].sort_values('outcome_date')
        ex_ns = ex['outcome_date'].astype('int64').to_numpy()
        ex_ad_cs = np.concatenate([[0.0], np.cumsum(ex['is_adopted'].to_numpy(float))])
        r_e = np.searchsorted(ex_ns, in_ns, side='left')
        l_e = np.searchsorted(ex_ns, in_ns - 90 * day_ns, side='left')
        c_e = r_e - l_e
        past_adopt_share_90 = np.where(c_e >= 25, (ex_ad_cs[r_e] - ex_ad_cs[l_e]) / np.maximum(c_e, 1), np.nan)

        ad = ex[ex['is_adopted'] == 1]
        ad_ns = ad['outcome_date'].astype('int64').to_numpy()
        ad_l_cs = np.concatenate([[0.0], np.cumsum(ad['long_stay_30'].to_numpy(float))])
        r_a = np.searchsorted(ad_ns, in_ns, side='left')
        l_a = np.searchsorted(ad_ns, in_ns - 90 * day_ns, side='left')
        c_a = r_a - l_a
        past_long_90 = np.where(c_a >= 20, (ad_l_cs[r_a] - ad_l_cs[l_a]) / np.maximum(c_a, 1), np.nan)

        past_sp_long_90 = np.full(n, np.nan)
        for sp in ('dog', 'cat'):
            m_sp = (g['species'] == sp).to_numpy()
            ad_sp = ad[ad['species'] == sp]
            sp_ns = ad_sp['outcome_date'].astype('int64').to_numpy()
            sp_cs = np.concatenate([[0.0], np.cumsum(ad_sp['long_stay_30'].to_numpy(float))])
            rs = np.searchsorted(sp_ns, in_ns[m_sp], side='left')
            ls = np.searchsorted(sp_ns, in_ns[m_sp] - 90 * day_ns, side='left')
            cs = rs - ls
            past_sp_long_90[m_sp] = np.where(cs >= 10, (sp_cs[rs] - sp_cs[ls]) / np.maximum(cs, 1), np.nan)

        doy = g['intake_date'].dt.dayofyear.to_numpy(float)
        g['sin_doy'] = np.sin(2 * np.pi * doy / 365.25)
        g['cos_doy'] = np.cos(2 * np.pi * doy / 365.25)
        g['dow'] = g['intake_date'].dt.dayofweek.astype(float)
        g['is_weekend'] = (g['dow'] >= 5).astype(float)
        g['congestion_ratio'] = np.clip(congestion_ratio, 0.2, 5.0)
        g['surge_ratio'] = np.clip(surge_ratio, 0.2, 5.0)
        g['sp_share_30'] = sp_share_30
        g['past_adopt_share_90'] = past_adopt_share_90
        g['past_long_90'] = past_long_90
        g['past_sp_long_90'] = past_sp_long_90
        g['age_missing'] = g['age_years'].isna().astype(float)
        g['is_baby'] = (g['age_years'] < 0.35).fillna(False).astype(float)
        g['is_senior'] = (g['age_years'] >= 7.0).fillna(False).astype(float)
        g['stay_log'] = np.log1p(np.clip(g['stay_number'], 1, 20))
        out_parts.append(g)

    full = pd.concat(out_parts, ignore_index=True)
    full.to_parquet(cache, index=False)
    print(f'[saved] {cache.name}: {len(full):,} rows across {full["shelter"].nunique()} shelters', flush=True)
    return full


CAT_COLS = ['species', 'sex_group', 'breed_canon', 'color_canon', 'intake_type', 'intake_cond']
NUM_COLS = [
    'altered', 'age_years', 'age_missing', 'is_baby', 'is_senior', 'has_name', 'is_mixed', 'stay_log',
    'sin_doy', 'cos_doy', 'dow', 'is_weekend', 'congestion_ratio', 'surge_ratio',
    'sp_share_30', 'past_adopt_share_90', 'past_long_90', 'past_sp_long_90',
]
ALL_FEATS = NUM_COLS + CAT_COLS


def encode_cats(df: pd.DataFrame, maps=None):
    out = df[ALL_FEATS].copy()
    if maps is None:
        maps = {}
        for c in CAT_COLS:
            cats = sorted(out[c].astype(str).unique())
            maps[c] = {k: i for i, k in enumerate(cats)}
    for c in CAT_COLS:
        out[c] = out[c].astype(str).map(maps[c]).fillna(-1).astype(int)
    return out, maps


def ece_10(y, p):
    edges = np.linspace(0, 1, 11)
    ece, n = 0.0, len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        if m.any():
            ece += (m.sum() / n) * abs(y[m].mean() - p[m].mean())
    return float(ece)


def metrics_card(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    yh = (p >= 0.5).astype(int)
    hi = (p <= 0.25) | (p >= 0.75)
    return {
        'n': int(len(y)),
        'pos_rate': float(y.mean()),
        'roc_auc': float(roc_auc_score(y, p)),
        'pr_auc': float(average_precision_score(y, p)),
        'brier': float(brier_score_loss(y, p)),
        'ece_10': ece_10(y, p),
        'accuracy': float(accuracy_score(y, yh)),
        'precision': float(precision_score(y, yh, zero_division=0)),
        'recall': float(recall_score(y, yh, zero_division=0)),
        'f1': float(f1_score(y, yh, zero_division=0)),
        'sel25_cov': float(hi.mean()),
        'sel25_acc': float(accuracy_score(y[hi], yh[hi])) if hi.any() else None,
    }


def fit_model(X, y, seed=42, sample_weight=None):
    return LGBMClassifier(
        learning_rate=0.04, n_estimators=320, num_leaves=31, min_child_samples=60,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0, n_jobs=4, verbosity=-1, random_state=seed,
    ).fit(X, y, sample_weight=sample_weight, categorical_feature=CAT_COLS)


def balanced_shelter_weights(shelters: pd.Series):
    vc = shelters.value_counts()
    # Square-root inverse frequency so large shelters don't drown out smaller shelters
    w = shelters.map(lambda s: 1.0 / np.sqrt(vc[s])).to_numpy(float)
    return w / w.mean()


def run_loso_for_target(df: pd.DataFrame, target_col: str, adopted_only: bool):
    sub = df[df['is_adopted'] == 1].copy() if adopted_only else df.copy()
    shelters = sorted(sub['shelter'].unique())

    # Pick each shelter's latest complete test year (>= 300 rows)
    test_years = {}
    for sh in shelters:
        g = sub[sub['shelter'] == sh]
        yc = g['year'].value_counts().sort_index()
        # Exclude partial final year if it's <30% of prior year or year==2026
        cand = [yr for yr, cnt in yc.items() if cnt >= 250 and yr < 2026]
        test_years[sh] = int(cand[-1]) if cand else int(yc.index[-1])

    X_all, cat_maps = encode_cats(sub)
    y_all = sub[target_col].to_numpy(int)

    # Pooled temporal model (trained on all 8 shelters' rows strictly BEFORE each shelter's test year)
    is_test_global = sub.apply(lambda r: r['year'] == test_years[r['shelter']], axis=1).to_numpy()
    is_train_global = sub.apply(lambda r: r['year'] < test_years[r['shelter']], axis=1).to_numpy()
    w_pool = balanced_shelter_weights(sub.loc[is_train_global, 'shelter'])
    pooled_clf = fit_model(X_all.loc[is_train_global], y_all[is_train_global], seed=77, sample_weight=w_pool)

    per_shelter = {}
    zs_aucs, fs_aucs, loc_aucs, pool_aucs = [], [], [], []
    for i, sh in enumerate(shelters):
        ty = test_years[sh]
        m_sh = (sub['shelter'] == sh).to_numpy()
        m_te = m_sh & (sub['year'].to_numpy() == ty)
        m_tr_local = m_sh & (sub['year'].to_numpy() < ty)
        m_tr_other = (~m_sh)

        # 1. Zero-shot LOSO (trained ONLY on the other 7 shelters)
        w_other = balanced_shelter_weights(sub.loc[m_tr_other, 'shelter'])
        clf_zs = fit_model(X_all.loc[m_tr_other], y_all[m_tr_other], seed=10 + i, sample_weight=w_other)
        p_zs = clf_zs.predict_proba(X_all.loc[m_te])[:, 1]

        # 2. Few-shot adapted LOSO: adapt using ONLY 500 earliest historical rows of unseen shelter (strictly < test year)
        idx_hist = np.where(m_tr_local)[0]
        idx_few = idx_hist[:500]
        p_zs_few = clf_zs.predict_proba(X_all.iloc[idx_few])[:, 1]
        # Platt recalibration + shallow residual tree on 500 historical rows
        lp_few = logit(np.clip(p_zs_few, 1e-5, 1 - 1e-5))
        lp_te = logit(np.clip(p_zs, 1e-5, 1 - 1e-5))
        cal = LogisticRegression(C=1.0).fit(lp_few[:, None], y_all[idx_few])
        p_fs_platt = cal.predict_proba(lp_te[:, None])[:, 1]
        # Also blend with tiny local LGBM on the 500 rows
        clf_500 = LGBMClassifier(
            learning_rate=0.05, n_estimators=80, num_leaves=11, min_child_samples=25,
            reg_lambda=5.0, n_jobs=4, verbosity=-1, random_state=50 + i
        ).fit(X_all.iloc[idx_few], y_all[idx_few], categorical_feature=CAT_COLS)
        p_500 = clf_500.predict_proba(X_all.loc[m_te])[:, 1]
        p_fs = expit(0.75 * logit(np.clip(p_fs_platt, 1e-5, 1 - 1e-5)) + 0.25 * logit(np.clip(p_500, 1e-5, 1 - 1e-5)))

        # 3. Single-shelter local baseline (all earlier years of sh)
        clf_loc = fit_model(X_all.loc[m_tr_local], y_all[m_tr_local], seed=30 + i)
        p_loc = clf_loc.predict_proba(X_all.loc[m_te])[:, 1]

        # 4. Pooled 8-shelter temporal model
        p_pool = pooled_clf.predict_proba(X_all.loc[m_te])[:, 1]

        y_te = y_all[m_te]
        c_zs = metrics_card(y_te, p_zs)
        c_fs = metrics_card(y_te, p_fs)
        c_loc = metrics_card(y_te, p_loc)
        c_pool = metrics_card(y_te, p_pool)
        per_shelter[sh] = {
            'test_year': ty,
            'local_train_n': int(m_tr_local.sum()),
            'few_shot_n': int(len(idx_few)),
            'zero_shot_loso': c_zs,
            'few_shot_500_adapted': c_fs,
            'single_shelter_local': c_loc,
            'pooled_8_shelter': c_pool,
        }
        zs_aucs.append(c_zs['roc_auc'])
        fs_aucs.append(c_fs['roc_auc'])
        loc_aucs.append(c_loc['roc_auc'])
        pool_aucs.append(c_pool['roc_auc'])
        print(
            f"  [{target_col:15s}] {sh:38s} (yr={ty}, n={c_zs['n']:5d}): "
            f"ZS-LOSO={c_zs['roc_auc']:.4f} (Brier={c_zs['brier']:.4f}) | "
            f"FS-500={c_fs['roc_auc']:.4f} (Brier={c_fs['brier']:.4f}) | "
            f"Local={c_loc['roc_auc']:.4f} | Pooled8={c_pool['roc_auc']:.4f}",
            flush=True,
        )

    summary = {
        'mean_zero_shot_loso_auc': float(np.mean(zs_aucs)),
        'mean_few_shot_500_auc': float(np.mean(fs_aucs)),
        'mean_single_shelter_local_auc': float(np.mean(loc_aucs)),
        'mean_pooled_8_shelter_auc': float(np.mean(pool_aucs)),
        'per_shelter': per_shelter,
    }
    print(
        f"  ==> MEAN ACROSS 8 SHELTERS [{target_col}]: "
        f"Zero-Shot LOSO={summary['mean_zero_shot_loso_auc']:.4f} | "
        f"Few-Shot(500)={summary['mean_few_shot_500_auc']:.4f} | "
        f"Local={summary['mean_single_shelter_local_auc']:.4f} | "
        f"Pooled-8={summary['mean_pooled_8_shelter_auc']:.4f}\n",
        flush=True,
    )
    return summary, pooled_clf, cat_maps


def main():
    t0 = time.time()
    print('=== TRACK 2B: 8-SHELTER LOSO COMPETING-RISK SURVIVAL ENGINE ===', flush=True)
    df = load_all_8_shelters()
    print('Shelter row counts:', df['shelter'].value_counts().to_dict(), flush=True)

    ad_res, ad_model, cat_maps = run_loso_for_target(df, 'long_stay_30', adopted_only=True)
    cr_res, cr_model, _ = run_loso_for_target(df, 'not_adopted_30d', adopted_only=False)

    joblib.dump(
        {'adoption_30d_model': ad_model, 'competing_risk_30d_model': cr_model, 'cat_maps': cat_maps, 'features': ALL_FEATS},
        DEST / 'pooled_8shelter_models.joblib',
        compress=3,
    )
    report = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'total_stays': int(len(df)),
        'total_adoptions': int((df['is_adopted'] == 1).sum()),
        'n_shelters': int(df['shelter'].nunique()),
        'shelter_counts': {k: int(v) for k, v in df['shelter'].value_counts().items()},
        'leakage_guards': [
            'Irvine last weigh explicitly excluded',
            'Orange County temperament, level, due_out, hold_notify explicitly excluded',
            'All past-velocity features use strictly outcome_date < intake_date',
            'Zero-shot LOSO excludes 100% of target shelter rows from training',
            'Few-shot adaptation uses strictly earliest 500 historical rows before test year',
        ],
        'eventual_adoptions_ge_30d': ad_res,
        'all_intakes_competing_risk_not_adopted_30d': cr_res,
        'elapsed_seconds': round(time.time() - t0, 1),
    }
    (DEST / 'loso_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Saved Track 2B report & models -> {DEST} in {report["elapsed_seconds"]}s', flush=True)


if __name__ == '__main__':
    main()
