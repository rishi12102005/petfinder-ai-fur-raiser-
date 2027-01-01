"""Priority 1 & 2 Validation: Real-World Temporal, Shelter Velocity, Congestion,
Right-Censored Discrete-Time Survival, and Day-7 Dynamic Queue Benchmark
across TWO independent public-domain municipal shelter cohorts:
  1. Austin Animal Center (data/review/austin_benchmark/{wter-evkm,9t4d-g238}.csv)
  2. Long Beach Animal Care Services (data/review/external_shelters/longbeach.csv)

Strictly temporal splits (train on past completed years, test on held-out future year).
Every congestion & velocity feature uses ONLY events strictly prior to each animal's intake_date
(zero future leakage). Never merged with PetFinder.my training data.
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / 'data/review'
DEST = REVIEW / 'priority12_shelter_temporal'


def parse_age_days(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    m = re.match(r'^(-?\d+(?:\.\d+)?)\s*(day|week|month|year)', s)
    if not m:
        return np.nan
    num = float(m.group(1))
    unit = m.group(2)
    mult = {'day': 1.0, 'week': 7.0, 'month': 30.4375, 'year': 365.25}[unit]
    return max(0.0, num * mult)


def ece_10(y, p):
    bins = np.minimum((p * 10).astype(int), 9)
    return float(np.abs(np.bincount(bins, weights=y - p, minlength=10)).sum() / len(y))


def eval_binary(y, p, base_p=None):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    pred = (p >= 0.5).astype(int)
    top_n = max(1, round(len(y) * 0.2))
    top_idx = np.argsort(-p, kind='stable')[:top_n]
    sel = (p <= 0.28) | (p >= 0.72)
    out = dict(
        n=int(len(y)),
        pos_rate=float(y.mean()),
        roc_auc=float(roc_auc_score(y, p)),
        brier=float(brier_score_loss(y, p)),
        ece_10=ece_10(y, p),
        accuracy=float((pred == y).mean()),
        top20_precision=float(y[top_idx].mean()),
        selective_28_72_cov=float(sel.mean()),
        selective_28_72_acc=float((pred[sel] == y[sel]).mean()) if sel.any() else None,
    )
    if base_p is not None:
        rng = np.random.default_rng(42)
        diffs = []
        n = len(y)
        for _ in range(400):
            idx = rng.integers(0, n, size=n)
            if len(np.unique(y[idx])) < 2:
                continue
            diffs.append(roc_auc_score(y[idx], p[idx]) - roc_auc_score(y[idx], base_p[idx]))
        out['delta_auc_vs_static'] = float(out['roc_auc'] - roc_auc_score(y, base_p))
        out['ci95_delta_auc'] = [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]
    return out


def add_temporal_and_past_velocity_features(df):
    """Add calendar timestamp features + strictly past-only shelter congestion & 30d/90d velocity.
    All rolling statistics at day `d` strictly use intakes/outcomes with dates < d (zero future leakage!).
    """
    df = df.sort_values('intake_date').reset_index(drop=True)
    # Calendar features from exact intake timestamp
    doy = df['intake_date'].dt.dayofyear.to_numpy(dtype=float)
    df['cal_month'] = df['intake_date'].dt.month.astype(int)
    df['cal_dow'] = df['intake_date'].dt.dayofweek.astype(int)
    df['cal_is_weekend'] = (df['cal_dow'] >= 5).astype(int)
    df['cal_sin_doy'] = np.sin(2 * np.pi * doy / 365.25)
    df['cal_cos_doy'] = np.cos(2 * np.pi * doy / 365.25)
    df['cal_quarter'] = df['intake_date'].dt.quarter.astype(int)

    # Map dates to integer days since min date for ultra-fast O(D) exact prefix-sum computation
    t0 = df['intake_date'].min()
    in_day = (df['intake_date'] - t0).dt.days.to_numpy(dtype=np.int64)
    out_day = (df['outcome_date'] - t0).dt.days.fillna(10**7).to_numpy(dtype=np.int64)
    max_day = int(in_day.max()) + 15
    is_cat = (df['species'] == 'cat').to_numpy()
    is_dog = ~is_cat
    is_adopt = (df['is_adoption'] == 1).to_numpy()
    los = df['days'].to_numpy(dtype=float)
    is_long = (los > 30).astype(float)

    # Daily event arrays indexed by calendar day (0..max_day)
    # 1. Active shelter occupancy strictly before day d: intakes(<d) - outcomes(<d)
    in_all_d = np.bincount(in_day, minlength=max_day + 1)
    in_cat_d = np.bincount(in_day[is_cat], minlength=max_day + 1)
    in_dog_d = np.bincount(in_day[is_dog], minlength=max_day + 1)

    valid_out = out_day <= max_day
    out_all_d = np.bincount(out_day[valid_out], minlength=max_day + 1)
    out_cat_d = np.bincount(out_day[valid_out & is_cat], minlength=max_day + 1)
    out_dog_d = np.bincount(out_day[valid_out & is_dog], minlength=max_day + 1)

    # Adoptions completed strictly on day d (known on day d+1!)
    adopt_out = valid_out & is_adopt
    ad_all_d = np.bincount(out_day[adopt_out], minlength=max_day + 1)
    ad_long_d = np.bincount(out_day[adopt_out], weights=is_long[adopt_out], minlength=max_day + 1)
    ad_los_d = np.bincount(out_day[adopt_out], weights=np.minimum(los[adopt_out], 180.0), minlength=max_day + 1)

    ad_cat_d = np.bincount(out_day[adopt_out & is_cat], minlength=max_day + 1)
    ad_cat_long_d = np.bincount(out_day[adopt_out & is_cat], weights=is_long[adopt_out & is_cat], minlength=max_day + 1)
    ad_dog_d = np.bincount(out_day[adopt_out & is_dog], minlength=max_day + 1)
    ad_dog_long_d = np.bincount(out_day[adopt_out & is_dog], weights=is_long[adopt_out & is_dog], minlength=max_day + 1)

    # Exclusive prefix sums: pref[d] = sum_{k < d} arr[k]
    def pref(arr):
        p = np.zeros(len(arr) + 1, dtype=np.float64)
        p[1:] = np.cumsum(arr)
        return p

    p_in_all, p_in_cat, p_in_dog = pref(in_all_d), pref(in_cat_d), pref(in_dog_d)
    p_out_all, p_out_cat, p_out_dog = pref(out_all_d), pref(out_cat_d), pref(out_dog_d)
    p_ad_all, p_ad_long, p_ad_los = pref(ad_all_d), pref(ad_long_d), pref(ad_los_d)
    p_ad_cat, p_ad_cat_long = pref(ad_cat_d), pref(ad_cat_long_d)
    p_ad_dog, p_ad_dog_long = pref(ad_dog_d), pref(ad_dog_long_d)

    def window_sum(p, days_idx, w):
        lo = np.maximum(0, days_idx - w)
        return p[days_idx] - p[lo]

    # Day-0 strictly past-only congestion & velocity
    df['vel_active_total'] = np.maximum(0.0, p_in_all[in_day] - p_out_all[in_day])
    df['vel_active_same_sp'] = np.where(
        is_cat,
        np.maximum(0.0, p_in_cat[in_day] - p_out_cat[in_day]),
        np.maximum(0.0, p_in_dog[in_day] - p_out_dog[in_day]),
    )
    df['vel_intakes_30d'] = window_sum(p_in_all, in_day, 30)
    df['vel_intakes_90d'] = window_sum(p_in_all, in_day, 90)
    df['vel_intakes_same_sp_30d'] = np.where(
        is_cat, window_sum(p_in_cat, in_day, 30), window_sum(p_in_dog, in_day, 30)
    )
    ad90 = window_sum(p_ad_all, in_day, 90)
    out90 = window_sum(p_out_all, in_day, 90)
    df['vel_adopt_share_90d'] = (ad90 + 5.0) / (out90 + 10.0)
    df['vel_long_stay_90d'] = (window_sum(p_ad_long, in_day, 90) + 2.0) / (ad90 + 5.0)
    df['vel_mean_los_90d'] = (window_sum(p_ad_los, in_day, 90) + 60.0) / (ad90 + 3.0)
    ad_sp_90 = np.where(is_cat, window_sum(p_ad_cat, in_day, 90), window_sum(p_ad_dog, in_day, 90))
    ad_sp_long_90 = np.where(is_cat, window_sum(p_ad_cat_long, in_day, 90), window_sum(p_ad_dog_long, in_day, 90))
    df['vel_same_sp_long_90d'] = (ad_sp_long_90 + 2.0) / (ad_sp_90 + 5.0)
    df['vel_congestion_ratio'] = (df['vel_intakes_30d'] + 1.0) / (window_sum(p_out_all, in_day, 30) + 1.0)

    # Day-7 dynamic queue features (observed strictly during Days 0..6 for pets still waiting on Day 7!)
    d7 = np.minimum(in_day + 7, max_day)
    df['d7_active_total'] = np.maximum(0.0, p_in_all[d7] - p_out_all[d7])
    df['d7_active_delta'] = df['d7_active_total'] - df['vel_active_total']
    df['d7_week1_intakes_same_sp'] = np.where(
        is_cat, p_in_cat[d7] - p_in_cat[in_day], p_in_dog[d7] - p_in_dog[in_day]
    )
    df['d7_week1_adopts_same_sp'] = np.where(
        is_cat, p_ad_cat[d7] - p_ad_cat[in_day], p_ad_dog[d7] - p_ad_dog[in_day]
    )
    df['d7_week1_clearance_ratio'] = (df['d7_week1_adopts_same_sp'] + 1.0) / (df['d7_week1_intakes_same_sp'] + 1.0)
    return df


def load_austin():
    a = pd.read_csv(REVIEW / 'austin_benchmark/wter-evkm.csv')
    b = pd.read_csv(REVIEW / 'austin_benchmark/9t4d-g238.csv')
    a = a[a.animal_id.notna() & ~a.animal_id.duplicated(keep=False)]
    b = b[b.animal_id.notna() & ~b.animal_id.duplicated(keep=False)]
    df = a.merge(b, on='animal_id', validate='1:1')
    df = df[df.animal_type.isin(['Cat', 'Dog'])].copy()
    df['intake_date'] = pd.to_datetime(df.datetime_x.str[:10], format='%Y-%m-%d', errors='coerce')
    df['outcome_date'] = pd.to_datetime(df.datetime_y.str[:10], format='%Y-%m-%d', errors='coerce')
    df['days'] = (df['outcome_date'] - df['intake_date']).dt.days
    df = df[df['intake_date'].notna() & df['outcome_date'].notna() & (df['days'] >= 0)].copy()
    df['species'] = df['animal_type'].str.lower()
    df['age_days'] = df['age_upon_intake'].map(parse_age_days)
    df['is_adoption'] = (df['outcome_type'] == 'Adoption').astype(int)
    df['cat_intake_type'] = df['intake_type'].fillna('unknown').astype(str)
    df['cat_intake_cond'] = df['intake_cond' if 'intake_cond' in df else 'intake_condition'].fillna('unknown').astype(str)
    df['cat_sex'] = df['sex_upon_intake'].fillna('unknown').astype(str)
    df['cat_breed'] = df['breed'].fillna('unknown').astype(str)
    df['cat_color'] = df['color'].fillna('unknown').astype(str)
    return df, (2016, 2021), 2023


def load_longbeach():
    df = pd.read_csv(REVIEW / 'external_shelters/longbeach.csv', low_memory=False)
    df = df[df.animal_type.isin(['CAT', 'DOG'])].copy()
    df['intake_date'] = pd.to_datetime(df['intake_date'], errors='coerce')
    df['outcome_date'] = pd.to_datetime(df['outcome_date'], errors='coerce')
    df['dob_dt'] = pd.to_datetime(df['dob'], errors='coerce')
    df['days'] = (df['outcome_date'] - df['intake_date']).dt.days
    # Keep animals with valid intake date and either valid nonnegative outcome or still active (outcome NaT -> right-censored)
    max_obs = df['outcome_date'].max()
    is_open = df['outcome_date'].isna()
    df.loc[is_open, 'days'] = (max_obs - df.loc[is_open, 'intake_date']).dt.days
    df = df[df['intake_date'].notna() & df['days'].notna() & (df['days'] >= 0)].copy()
    df['species'] = df['animal_type'].str.lower()
    df['age_days'] = (df['intake_date'] - df['dob_dt']).dt.days.clip(lower=0)
    df['is_adoption'] = (df['outcome_type'] == 'ADOPTION').astype(int)
    df['cat_intake_type'] = df['intake_type'].fillna('unknown').astype(str)
    df['cat_intake_cond'] = df['intake_cond'].fillna('unknown').astype(str)
    df['cat_sex'] = df['sex'].fillna('unknown').astype(str)
    df['cat_breed'] = df['jurisdiction'].fillna('unknown').astype(str) + '|' + df['intake_subtype'].fillna('unknown').astype(str)
    df['cat_color'] = df['primary_color'].fillna('unknown').astype(str) + '|' + df['secondary_color'].fillna('none').astype(str)
    return df, (2018, 2022), 2024


def prepare_matrix(df, cols, cat_cols, train_mask):
    X = df[cols].copy()
    for c in cat_cols:
        if c not in X.columns:
            continue
        vc = X.loc[train_mask, c].value_counts()
        keep = set(vc[vc >= 15].index)
        mapped = X[c].where(X[c].isin(keep), '__RARE__')
        cats = sorted(mapped.loc[train_mask].unique().tolist())
        cat_map = {k: i for i, k in enumerate(cats)}
        X[c] = mapped.map(cat_map).fillna(-1).astype(int)
    return X


def fit_lgb(X_tr, y_tr, X_va, cat_cols, seed=42):
    cats = [c for c in cat_cols if c in X_tr.columns]
    clf = LGBMClassifier(
        learning_rate=0.04, n_estimators=260, num_leaves=23,
        min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=2.0, n_jobs=3, verbosity=-1, random_state=seed,
    )
    clf.fit(X_tr, y_tr, categorical_feature=cats)
    return clf.predict_proba(X_va)[:, 1]


def fit_right_censored_survival(X_tr, days_tr, adopt_tr, X_va, cat_cols, seed=42):
    """Discrete-time right-censored survival model for adoption hazard over intervals:
    (0-3d, 4-7d, 8-14d, 15-30d). Non-adoption exits (transfer, RTO, foster, active) are
    properly right-censored at their exit day rather than dropped or mislabeled!
    Returns P(not adopted by day 30 | animal profile + temporal/velocity features),
    plus P(not adopted by day 30 | still in shelter at day 7).
    """
    cuts = [(0, 3), (4, 7), (8, 14), (15, 30)]
    surv_to_30 = np.ones(len(X_va), dtype=np.float64)
    surv_to_7 = np.ones(len(X_va), dtype=np.float64)
    cats = [c for c in cat_cols if c in X_tr.columns]
    for idx, (lo, hi) in enumerate(cuts):
        # At risk at start of interval [lo, hi]:
        # Either survived past hi, OR was adopted in [lo, hi], OR censored after hi
        # (Censored strictly inside [lo, hi] without adoption -> exclude from this interval's denominator)
        adopted_in_bin = (adopt_tr == 1) & (days_tr >= lo) & (days_tr <= hi)
        survived_past_bin = days_tr > hi
        eligible = adopted_in_bin | survived_past_bin
        y_not_adopted = survived_past_bin[eligible].astype(int)
        clf = LGBMClassifier(
            learning_rate=0.04, n_estimators=220, num_leaves=23,
            min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=2.0, n_jobs=3, verbosity=-1, random_state=seed + idx,
        )
        clf.fit(X_tr.iloc[np.where(eligible)[0]], y_not_adopted, categorical_feature=cats)
        p_surv_bin = np.clip(clf.predict_proba(X_va)[:, 1], 1e-4, 1.0 - 1e-4)
        surv_to_30 *= p_surv_bin
        if hi <= 7:
            surv_to_7 *= p_surv_bin
    cond_after_7 = np.clip(surv_to_30 / np.maximum(surv_to_7, 1e-4), 0.0, 1.0)
    return surv_to_30, cond_after_7


def benchmark_city(name, df, train_years, test_year):
    df = add_temporal_and_past_velocity_features(df)
    cat_cols = ['species', 'cat_intake_type', 'cat_intake_cond', 'cat_sex', 'cat_breed', 'cat_color']
    static_cols = cat_cols + ['age_days']
    cal_cols = static_cols + ['cal_month', 'cal_dow', 'cal_is_weekend', 'cal_sin_doy', 'cal_cos_doy', 'cal_quarter']
    vel_cols = cal_cols + [
        'vel_active_total', 'vel_active_same_sp', 'vel_intakes_30d', 'vel_intakes_90d',
        'vel_intakes_same_sp_30d', 'vel_adopt_share_90d', 'vel_long_stay_90d',
        'vel_mean_los_90d', 'vel_same_sp_long_90d', 'vel_congestion_ratio',
    ]
    d7_cols = vel_cols + [
        'd7_active_total', 'd7_active_delta', 'd7_week1_intakes_same_sp',
        'd7_week1_adopts_same_sp', 'd7_week1_clearance_ratio',
    ]

    # Strict temporal split with 1-year gap so ZERO future outcomes leak into training!
    y_cutoff = pd.Timestamp(f'{test_year}-01-01')
    tr_all = df['intake_date'].dt.year.between(train_years[0], train_years[1]) & (
        df['outcome_date'].isna() | (df['outcome_date'] < y_cutoff)
    )
    tr_adopt = tr_all & (df['is_adoption'] == 1)
    va_adopt = (df['intake_date'].dt.year == test_year) & (df['is_adoption'] == 1)
    y_va = (df.loc[va_adopt, 'days'].to_numpy() > 30).astype(int)

    print(f'\n=== {name.upper()} (Train {train_years[0]}-{train_years[1]}: {tr_adopt.sum():,} adoptions / {tr_all.sum():,} all intakes | Test {test_year}: {va_adopt.sum():,} adoptions) ===')
    X_static = prepare_matrix(df, static_cols, cat_cols, tr_all)
    X_cal = prepare_matrix(df, cal_cols, cat_cols, tr_all)
    X_vel = prepare_matrix(df, vel_cols, cat_cols, tr_all)
    X_d7 = prepare_matrix(df, d7_cols, cat_cols, tr_all)

    y_tr_adopt = (df.loc[tr_adopt, 'days'].to_numpy() > 30).astype(int)
    p_static = fit_lgb(X_static.loc[tr_adopt], y_tr_adopt, X_static.loc[va_adopt], cat_cols, seed=1)
    p_cal = fit_lgb(X_cal.loc[tr_adopt], y_tr_adopt, X_cal.loc[va_adopt], cat_cols, seed=2)
    p_vel = fit_lgb(X_vel.loc[tr_adopt], y_tr_adopt, X_vel.loc[va_adopt], cat_cols, seed=3)

    # Right-censored discrete-time survival trained on ALL intakes (adoptions + censored transfers/RTO/active)
    p_surv30, p_surv_after7 = fit_right_censored_survival(
        X_vel.loc[tr_all], df.loc[tr_all, 'days'].to_numpy(), df.loc[tr_all, 'is_adoption'].to_numpy(),
        X_vel.loc[va_adopt], cat_cols, seed=4
    )
    # Blend direct + right-censored survival (calibrated logit average)
    p_vel_surv_blend = expit(0.5 * logit(np.clip(p_vel, 1e-5, 1 - 1e-5)) + 0.5 * logit(np.clip(p_surv30, 1e-5, 1 - 1e-5)))

    # Day-7 cohort: animals still waiting after Day 7 (days > 7)
    tr_d7 = tr_adopt & (df['days'] > 7)
    va_d7 = va_adopt & (df['days'] > 7)
    y_va_d7 = (df.loc[va_d7, 'days'].to_numpy() > 30).astype(int)
    p_d7_static = fit_lgb(X_static.loc[tr_adopt], y_tr_adopt, X_static.loc[va_d7], cat_cols, seed=1)
    p_d7_dynamic = fit_lgb(X_d7.loc[tr_d7], (df.loc[tr_d7, 'days'].to_numpy() > 30).astype(int), X_d7.loc[va_d7], cat_cols, seed=5)

    res = dict(
        cohort=name,
        train_years=list(train_years),
        test_year=int(test_year),
        train_all_intakes=int(tr_all.sum()),
        train_adoptions=int(tr_adopt.sum()),
        test_adoptions=int(va_adopt.sum()),
        test_still_waiting_day7=int(va_d7.sum()),
        arms=dict(
            arm1_static_profile=eval_binary(y_va, p_static),
            arm2_plus_timestamps=eval_binary(y_va, p_cal, p_static),
            arm3_plus_past_velocity=eval_binary(y_va, p_vel, p_static),
            arm4_right_censored_survival=eval_binary(y_va, p_surv30, p_static),
            arm4b_velocity_plus_survival=eval_binary(y_va, p_vel_surv_blend, p_static),
        ),
        day7_cohort=dict(
            day0_static_on_active7=eval_binary(y_va_d7, p_d7_static),
            day7_dynamic_queue_model=eval_binary(y_va_d7, p_d7_dynamic, p_d7_static),
        ),
    )

    for k, m in res['arms'].items():
        d_str = f" (d={m['delta_auc_vs_static']:+.4f}, CI95=[{m['ci95_delta_auc'][0]:+.4f},{m['ci95_delta_auc'][1]:+.4f}])" if 'delta_auc_vs_static' in m else ''
        print(f"  {k:30s} | AUC={m['roc_auc']:.4f}{d_str} | Brier={m['brier']:.4f} | Acc={m['accuracy']*100:.1f}% | Top20={m['top20_precision']*100:.1f}%")
    d0 = res['day7_cohort']['day0_static_on_active7']
    d7m = res['day7_cohort']['day7_dynamic_queue_model']
    print(f"  [Day-7 Active n={d7m['n']:,}] Day0-Static AUC={d0['roc_auc']:.4f} Brier={d0['brier']:.4f} -> Day7-Dynamic AUC={d7m['roc_auc']:.4f} ({d7m['delta_auc_vs_static']:+.4f}) Brier={d7m['brier']:.4f}")
    return res


def main():
    t0 = time.time()
    DEST.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=3):
        austin_df, a_tr, a_te = load_austin()
        lb_df, l_tr, l_te = load_longbeach()
        report = dict(
            austin=benchmark_city('Austin Animal Center (TX)', austin_df, a_tr, a_te),
            longbeach=benchmark_city('Long Beach Animal Care (CA)', lb_df, l_tr, l_te),
            elapsed_seconds=round(time.time() - t0, 1),
        )
    (DEST / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'\nSaved Priority 1 & 2 report to {DEST / "metrics.json"} in {report["elapsed_seconds"]}s')


if __name__ == '__main__':
    main()
