"""Four-City External Validation & Double-Digit Lever Benchmark (Orange County CA + Irvine CA):
Streams Figshare public-records XLSX workbooks using Python stdlib zipfile + xml.etree.ElementTree
(no openpyxl dependency) and tests progressive strictly-temporal ablations:
  Arm 1: Static demographics only (species, age, sex, breed, color, size)
  Arm 2: + Intake context & medical/surrender severity (intake_type, intake_subtype, intake_cond, os_reason, weight)
  Arm 3: + Intake-time behavioral/temperament & physical traits (Orange County: temperament, level, coat/ears/tail, due_out_days)
  Arm 4: + Exact intake timestamp + strictly past-only shelter congestion & 30d/90d velocity (ZERO future leakage)
  Arm 5: + Right-censored discrete-time survival across ALL intakes (adoptions + censored non-adoption exits)
  Arm 6: Day-7 still-waiting dynamic queue update + Stage-1 high-confidence selective triage (25/75, 20/80)

Never merged with PetFinder.my training data; app/ untouched.
"""
import json
import re
import time
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from priority12_shelter_temporal import (
    add_temporal_and_past_velocity_features,
    eval_binary,
    fit_lgb,
    fit_right_censored_survival,
    prepare_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / 'data/review'
FIG = REVIEW / 'external_shelters/figshare'
DEST = REVIEW / 'double_digit_analysis'

EXCEL_EPOCH = pd.Timestamp('1899-12-30')


def col_idx(ref):
    m = re.match(r'^([A-Z]+)', ref)
    n = 0
    for ch in m.group(1):
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def stream_xlsx(path, keep_cols=None, col_overrides=None):
    """Fast streaming XLSX reader using stdlib zipfile + iterparse (handles 100k+ rows cleanly)."""
    t0 = time.time()
    col_overrides = col_overrides or {}
    with zipfile.ZipFile(path) as z:
        sst = []
        if 'xl/sharedStrings.xml' in z.namelist():
            for _, el in ET.iterparse(z.open('xl/sharedStrings.xml'), events=('end',)):
                if el.tag.endswith('}si'):
                    sst.append(''.join(t.text or '' for t in el.iter() if t.tag.endswith('}t')))
                    el.clear()
        sheet = sorted(n for n in z.namelist() if n.startswith('xl/worksheets/sheet'))[0]
        header_map = None
        keep_idx = None
        records = []
        for _, el in ET.iterparse(z.open(sheet), events=('end',)):
            if not el.tag.endswith('}row'):
                continue
            vals = {}
            for c in el:
                r_attr = c.attrib.get('r')
                if not r_attr:
                    continue
                idx = col_idx(r_attr)
                if keep_idx is not None and idx not in keep_idx:
                    continue
                t = c.attrib.get('t')
                if t == 'inlineStr':
                    v = ''.join(x.text or '' for x in c.iter() if x.tag.endswith('}t'))
                else:
                    v = next((x.text for x in c if x.tag.endswith('}v')), '')
                    if t == 's' and v != '':
                        v = sst[int(v)]
                vals[idx] = v
            el.clear()
            if header_map is None:
                if len(vals) > 5:
                    header_map = {idx: str(name).strip() for idx, name in vals.items() if str(name).strip()}
                    for ov_idx, ov_name in col_overrides.items():
                        header_map = {k: v for k, v in header_map.items() if v != ov_name}
                        header_map[ov_idx] = ov_name
                    if keep_cols is not None:
                        want = set(keep_cols)
                        keep_idx = {idx for idx, name in header_map.items() if name in want}
                    else:
                        keep_idx = set(header_map.keys())
                continue
            if not vals:
                continue
            records.append({header_map[i]: vals.get(i, '') for i in keep_idx})
    df = pd.DataFrame(records)
    print(f'   Loaded {Path(path).name}: {len(df):,} rows x {len(df.columns)} cols in {time.time() - t0:.1f}s', flush=True)
    return df


def excel_to_datetime(series):
    num = pd.to_numeric(series, errors='coerce')
    out = pd.to_datetime(num, unit='D', origin=EXCEL_EPOCH, errors='coerce')
    missing = out.isna() & series.astype(str).str.strip().ne('')
    if missing.any():
        out.loc[missing] = pd.to_datetime(series.loc[missing], errors='coerce')
    return out


def eval_with_selective(y, p, base_p=None):
    m = eval_binary(y, p, base_p)
    p_a = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    pred = (p_a >= 0.5).astype(int)
    for lo in (0.25, 0.20):
        hi = round(1.0 - lo, 2)
        mask = (p_a <= lo) | (p_a >= hi)
        m[f'sel_{int(lo*100)}_{int(hi*100)}_cov'] = float(mask.mean())
        m[f'sel_{int(lo*100)}_{int(hi*100)}_acc'] = float((pred[mask] == y[mask]).mean()) if mask.any() else None
    return m


def run_orange_county():
    path = FIG / 'orange_county/24-5928 Intakes and Outcomes 2018 to 20241020_1.xlsx'
    keep = [
        'animal_id', 'animal_type', 'sex', 'dob', 'years_old', 'months_old',
        'primary_breed', 'secondary_breed', 'primary_color', 'secondary_color',
        'animal_size', 'coat', 'ears', 'nose', 'tail', 'intake_tot', 'litter_no',
        'jurisdiction', 'zip_code', 'intake_type', 'intake_subtype', 'intake_cond',
        'os_reason', 'intake_date', 'due_out', 'hold_notify', 'temperament', 'level',
        'outcome_type', 'outcome_date',
    ]
    df = stream_xlsx(path, keep)
    df['animal_type'] = df['animal_type'].astype(str).str.strip().str.upper()
    df = df[df['animal_type'].isin(['DOG', 'CAT'])].copy()
    df['species'] = df['animal_type'].str.lower()
    df['intake_date'] = excel_to_datetime(df['intake_date'])
    df['outcome_date'] = excel_to_datetime(df['outcome_date'])
    df['dob_dt'] = excel_to_datetime(df['dob'])
    df['due_out_dt'] = excel_to_datetime(df['due_out'])
    df['days'] = (df['outcome_date'] - df['intake_date']).dt.days
    max_obs = df['outcome_date'].max()
    is_open = df['outcome_date'].isna()
    df.loc[is_open, 'days'] = (max_obs - df.loc[is_open, 'intake_date']).dt.days
    df = df[df['intake_date'].notna() & df['days'].notna() & (df['days'] >= 0)].copy()

    # Exact age in days from dob or years_old/months_old
    age_dob = (df['intake_date'] - df['dob_dt']).dt.days
    yrs = pd.to_numeric(df['years_old'], errors='coerce')
    mos = pd.to_numeric(df['months_old'], errors='coerce')
    age_est = yrs.fillna(0) * 365.25 + mos.fillna(0) * 30.4375
    df['age_days'] = np.where(age_dob.notna() & (age_dob >= 0), age_dob, np.where(yrs.notna() | mos.notna(), age_est, np.nan))
    df['due_out_days'] = (df['due_out_dt'] - df['intake_date']).dt.days.clip(lower=0, upper=60)
    df['intake_tot_num'] = pd.to_numeric(df['intake_tot'], errors='coerce').fillna(1.0)
    df['has_litter'] = df['litter_no'].astype(str).str.strip().ne('').astype(int)
    df['is_adoption'] = df['outcome_type'].astype(str).str.strip().str.upper().eq('ADOPTION').astype(int)

    print('   Orange County intake years:', df['intake_date'].dt.year.value_counts().sort_index().to_dict(), flush=True)
    print('   Orange County temperament non-empty:', (df['temperament'].astype(str).str.strip() != '').mean().round(3),
          'top:', df['temperament'].astype(str).str.strip().replace('', np.nan).dropna().value_counts().head(6).to_dict(), flush=True)
    print('   Orange County level non-empty:', (df['level'].astype(str).str.strip() != '').mean().round(3),
          'top:', df['level'].astype(str).str.strip().replace('', np.nan).dropna().value_counts().head(6).to_dict(), flush=True)
    print('   Orange County os_reason non-empty:', (df['os_reason'].astype(str).str.strip() != '').mean().round(3), flush=True)

    df = add_temporal_and_past_velocity_features(df)

    # Strictly Day-0 intake-time columns ONLY!
    # NOTE: due_out, temperament, level, and hold_notify were audited and EXCLUDED from Day-0
    # because shelter staff can update them post-intake during extended stays (leakage risk!).
    c_demo = ['species', 'sex', 'primary_breed', 'secondary_breed', 'primary_color', 'secondary_color', 'animal_size']
    c_intake = ['intake_type', 'intake_subtype', 'intake_cond', 'os_reason', 'jurisdiction']
    all_cats = c_demo + c_intake
    for c in all_cats:
        df[c] = df[c].astype(str).str.strip().replace('', 'unknown')

    arm1_cols = c_demo + ['age_days']
    arm2_cols = arm1_cols + c_intake + ['intake_tot_num', 'has_litter']
    arm4_cols = arm2_cols + [
        'cal_month', 'cal_dow', 'cal_is_weekend', 'cal_sin_doy', 'cal_cos_doy', 'cal_quarter',
        'vel_active_total', 'vel_active_same_sp', 'vel_intakes_30d', 'vel_intakes_90d',
        'vel_intakes_same_sp_30d', 'vel_adopt_share_90d', 'vel_long_stay_90d',
        'vel_mean_los_90d', 'vel_same_sp_long_90d', 'vel_congestion_ratio',
    ]
    d7_cols = arm4_cols + [
        'd7_active_total', 'd7_active_delta', 'd7_week1_intakes_same_sp',
        'd7_week1_adopts_same_sp', 'd7_week1_clearance_ratio',
    ]

    # Strict temporal split: Train 2018-2022 (outcomes < 2023-07-01), Test 2023-07-01 to 2024-06-30 (complete 100d+ follow-up before Oct 2024!)
    tr_all = (df['intake_date'] >= '2018-01-01') & (df['intake_date'] < '2023-01-01') & (df['outcome_date'].isna() | (df['outcome_date'] < '2023-07-01'))
    tr_adopt = tr_all & (df['is_adoption'] == 1)
    va_adopt = (df['intake_date'] >= '2023-07-01') & (df['intake_date'] <= '2024-06-30') & (df['is_adoption'] == 1)
    y_tr = (df.loc[tr_adopt, 'days'].to_numpy() > 30).astype(int)
    y_va = (df.loc[va_adopt, 'days'].to_numpy() > 30).astype(int)

    print(f'\n=== ORANGE COUNTY ANIMAL CARE (CA) [ZERO POST-INTAKE LEAKAGE] | Train 2018-2022: {tr_adopt.sum():,} adoptions / {tr_all.sum():,} intakes | Test Jul23-Jun24: {va_adopt.sum():,} adoptions ===', flush=True)
    X1 = prepare_matrix(df, arm1_cols, all_cats, tr_all)
    X2 = prepare_matrix(df, arm2_cols, all_cats, tr_all)
    X4 = prepare_matrix(df, arm4_cols, all_cats, tr_all)
    Xd7 = prepare_matrix(df, d7_cols, all_cats, tr_all)

    p1 = fit_lgb(X1.loc[tr_adopt], y_tr, X1.loc[va_adopt], all_cats, seed=11)
    p2 = fit_lgb(X2.loc[tr_adopt], y_tr, X2.loc[va_adopt], all_cats, seed=12)
    p4 = fit_lgb(X4.loc[tr_adopt], y_tr, X4.loc[va_adopt], all_cats, seed=14)
    p5_surv, _ = fit_right_censored_survival(
        X4.loc[tr_all], df.loc[tr_all, 'days'].to_numpy(), df.loc[tr_all, 'is_adoption'].to_numpy(),
        X4.loc[va_adopt], all_cats, seed=15
    )
    p5_blend = expit(0.5 * logit(np.clip(p4, 1e-5, 1 - 1e-5)) + 0.5 * logit(np.clip(p5_surv, 1e-5, 1 - 1e-5)))

    # Day-7 active cohort
    tr_d7 = tr_adopt & (df['days'] > 7)
    va_d7 = va_adopt & (df['days'] > 7)
    y_va_d7 = (df.loc[va_d7, 'days'].to_numpy() > 30).astype(int)
    p_d7_static = fit_lgb(X1.loc[tr_adopt], y_tr, X1.loc[va_d7], all_cats, seed=11)
    p_d7_full = fit_lgb(Xd7.loc[tr_d7], (df.loc[tr_d7, 'days'].to_numpy() > 30).astype(int), Xd7.loc[va_d7], all_cats, seed=16)

    arms = {
        'arm1_static_demographics': eval_with_selective(y_va, p1),
        'arm2_plus_intake_medical_reason': eval_with_selective(y_va, p2, p1),
        'arm4_plus_timestamp_past_velocity': eval_with_selective(y_va, p4, p1),
        'arm5_right_censored_survival': eval_with_selective(y_va, p5_surv, p1),
        'arm5b_full_velocity_survival_blend': eval_with_selective(y_va, p5_blend, p1),
    }
    for k, m in arms.items():
        d_str = f" (d={m['delta_auc_vs_static']:+.4f}, CI95=[{m['ci95_delta_auc'][0]:+.4f},{m['ci95_delta_auc'][1]:+.4f}])" if 'delta_auc_vs_static' in m else ''
        print(f"  {k:34s} | AUC={m['roc_auc']:.4f}{d_str} | Brier={m['brier']:.4f} | Acc={m['accuracy']*100:.1f}% | Top20={m['top20_precision']*100:.1f}% | Sel25/75={m['sel_25_75_acc']*100:.1f}%@{m['sel_25_75_cov']*100:.1f}%", flush=True)
    d0 = eval_with_selective(y_va_d7, p_d7_static)
    d7m = eval_with_selective(y_va_d7, p_d7_full, p_d7_static)
    print(f"  [Day-7 Active n={d7m['n']:,}] Static AUC={d0['roc_auc']:.4f} Brier={d0['brier']:.4f} -> Full-Day7 AUC={d7m['roc_auc']:.4f} ({d7m['delta_auc_vs_static']:+.4f}) Brier={d7m['brier']:.4f} Sel25/75={d7m['sel_25_75_acc']*100:.1f}%", flush=True)

    return dict(
        cohort='Orange County Animal Care (CA)',
        train_all_intakes=int(tr_all.sum()),
        train_adoptions=int(tr_adopt.sum()),
        test_adoptions=int(va_adopt.sum()),
        arms=arms,
        day7_cohort=dict(static=d0, full_day7=d7m),
    )


def run_irvine():
    path = FIG / 'irvine/Irvine 20251008 Attachment A.xlsx'
    keep = [
        'animal_id', 'animal_type', 'sex', 'dob', 'primary_color', 'secondary_color',
        'primary_breed', 'secondary_breed', 'animal_size', 'last weigh',
        'intake_type', 'intake_subtype', 'intake_date', 'intake_cond', 'jurisdiction',
        'outcome_type', 'outcome_date',
    ]
    # Merged cell in Irvine XLSX places outcome_date values in column index 38
    df = stream_xlsx(path, keep, col_overrides={38: 'outcome_date'})
    df['animal_type'] = df['animal_type'].astype(str).str.strip().str.upper()
    df = df[df['animal_type'].isin(['DOG', 'CAT'])].copy()
    df['species'] = df['animal_type'].str.lower()
    df['intake_date'] = excel_to_datetime(df['intake_date'])
    df['outcome_date'] = excel_to_datetime(df['outcome_date'])
    df['dob_dt'] = excel_to_datetime(df['dob'])
    df['days'] = (df['outcome_date'] - df['intake_date']).dt.days
    max_obs = df['outcome_date'].max()
    is_open = df['outcome_date'].isna()
    df.loc[is_open, 'days'] = (max_obs - df.loc[is_open, 'intake_date']).dt.days
    df = df[df['intake_date'].notna() & df['days'].notna() & (df['days'] >= 0)].copy()
    df['age_days'] = (df['intake_date'] - df['dob_dt']).dt.days.clip(lower=0)
    df['weight_num'] = pd.to_numeric(df['last weigh'], errors='coerce')
    df['is_adoption'] = df['outcome_type'].astype(str).str.strip().str.upper().eq('ADOPTION').astype(int)
    df = add_temporal_and_past_velocity_features(df)

    c_demo = ['species', 'sex', 'primary_breed', 'secondary_breed', 'primary_color', 'secondary_color', 'animal_size']
    c_intake = ['intake_type', 'intake_subtype', 'intake_cond', 'jurisdiction']
    all_cats = c_demo + c_intake
    for c in all_cats:
        df[c] = df[c].astype(str).str.strip().replace('', 'unknown')

    arm1_cols = c_demo + ['age_days']
    arm2_cols = arm1_cols + c_intake + ['weight_num']
    arm4_cols = arm2_cols + [
        'cal_month', 'cal_dow', 'cal_is_weekend', 'cal_sin_doy', 'cal_cos_doy', 'cal_quarter',
        'vel_active_total', 'vel_active_same_sp', 'vel_intakes_30d', 'vel_intakes_90d',
        'vel_intakes_same_sp_30d', 'vel_adopt_share_90d', 'vel_long_stay_90d',
        'vel_mean_los_90d', 'vel_same_sp_long_90d', 'vel_congestion_ratio',
    ]

    tr_all = (df['intake_date'] >= '2018-01-01') & (df['intake_date'] < '2024-01-01') & (df['outcome_date'].isna() | (df['outcome_date'] < '2024-06-01'))
    tr_adopt = tr_all & (df['is_adoption'] == 1)
    va_adopt = (df['intake_date'] >= '2024-06-01') & (df['intake_date'] <= '2025-06-01') & (df['is_adoption'] == 1)
    y_tr = (df.loc[tr_adopt, 'days'].to_numpy() > 30).astype(int)
    y_va = (df.loc[va_adopt, 'days'].to_numpy() > 30).astype(int)

    print(f'\n=== IRVINE ANIMAL CARE CENTER (CA) | Train 2018-2023: {tr_adopt.sum():,} adoptions / {tr_all.sum():,} intakes | Test Jun24-Jun25: {va_adopt.sum():,} adoptions ===', flush=True)
    X1 = prepare_matrix(df, arm1_cols, all_cats, tr_all)
    X2 = prepare_matrix(df, arm2_cols, all_cats, tr_all)
    X4 = prepare_matrix(df, arm4_cols, all_cats, tr_all)

    p1 = fit_lgb(X1.loc[tr_adopt], y_tr, X1.loc[va_adopt], all_cats, seed=21)
    p2 = fit_lgb(X2.loc[tr_adopt], y_tr, X2.loc[va_adopt], all_cats, seed=22)
    p4 = fit_lgb(X4.loc[tr_adopt], y_tr, X4.loc[va_adopt], all_cats, seed=24)
    p5_surv, _ = fit_right_censored_survival(
        X4.loc[tr_all], df.loc[tr_all, 'days'].to_numpy(), df.loc[tr_all, 'is_adoption'].to_numpy(),
        X4.loc[va_adopt], all_cats, seed=25
    )
    p5_blend = expit(0.5 * logit(np.clip(p4, 1e-5, 1 - 1e-5)) + 0.5 * logit(np.clip(p5_surv, 1e-5, 1 - 1e-5)))

    arms = {
        'arm1_static_demographics': eval_with_selective(y_va, p1),
        'arm2_plus_intake_medical_weight': eval_with_selective(y_va, p2, p1),
        'arm4_plus_timestamp_past_velocity': eval_with_selective(y_va, p4, p1),
        'arm5_right_censored_survival': eval_with_selective(y_va, p5_surv, p1),
        'arm5b_full_velocity_survival_blend': eval_with_selective(y_va, p5_blend, p1),
    }
    for k, m in arms.items():
        d_str = f" (d={m['delta_auc_vs_static']:+.4f}, CI95=[{m['ci95_delta_auc'][0]:+.4f},{m['ci95_delta_auc'][1]:+.4f}])" if 'delta_auc_vs_static' in m else ''
        print(f"  {k:34s} | AUC={m['roc_auc']:.4f}{d_str} | Brier={m['brier']:.4f} | Acc={m['accuracy']*100:.1f}% | Top20={m['top20_precision']*100:.1f}% | Sel25/75={m['sel_25_75_acc']*100:.1f}%@{m['sel_25_75_cov']*100:.1f}%", flush=True)

    return dict(
        cohort='Irvine Animal Care Center (CA)',
        train_all_intakes=int(tr_all.sum()),
        train_adoptions=int(tr_adopt.sum()),
        test_adoptions=int(va_adopt.sum()),
        arms=arms,
    )


def main():
    t0 = time.time()
    DEST.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=3):
        report = dict(
            orange_county=run_orange_county(),
            irvine=run_irvine(),
            elapsed_seconds=round(time.time() - t0, 1),
        )
    (DEST / 'orange_irvine_metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'\nSaved Orange County + Irvine results to {DEST / "orange_irvine_metrics.json"} in {report["elapsed_seconds"]}s', flush=True)


if __name__ == '__main__':
    main()
