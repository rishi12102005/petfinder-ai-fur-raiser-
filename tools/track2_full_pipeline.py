"""Unified Track 2 Full-Priorities Pipeline (Priorities 1-4 End-to-End).

Executes all four post-launch high-impact modeling priorities on real Malaysian
shelter partner cohorts (strictly separate from the static competition app/):
  1. Strictly past-only rolling rescuer velocity & shelter occupancy (zero future leakage)
  2. Right-censored discrete-time survival (0-7d, 8-30d, 31+d; withdrawn/stale censored)
  3. Two-Stage Day-0 -> Day-7 engagement orchestrator + Day-21 kitten advisory (>= 0.35)
  4. Optional Position-Debiased Photo CTR / Quality SVR evaluation + Quarterly Recalibration

Usage:
  python tools/track2_full_pipeline.py \\
      --day0 docs/partner_pilot/DAY0_LISTING_TEMPLATE.csv \\
      --day7 docs/partner_pilot/DAY7_ENGAGEMENT_TEMPLATE.csv \\
      --outcomes docs/partner_pilot/DAY30_OUTCOMES_TEMPLATE.csv \\
      --cutoff 2027-02-01T00:00:00+08:00 \\
      --out data/review/track2_readiness_report.json
"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .photo_ctr_and_quality_pipeline import evaluate_ctr_feature_matrix
    from .recalibrate_and_monitor import ece_10, evaluate_recalibration
except ImportError:
    from photo_ctr_and_quality_pipeline import evaluate_ctr_feature_matrix
    from recalibrate_and_monitor import ece_10, evaluate_recalibration

CLIP_EPS = 1e-6
MALAY_RE = re.compile(
    r'\b(?:kucing|anjing|comel|manja|tolong|bantu|selangor|klang|percuma|makan|rumah|sakit|anak)\b',
    re.IGNORECASE,
)
INTAKE_MAP = {'stray': 0.0, 'owner_surrender': 1.0, 'confiscated': 2.0, 'transfer': 3.0}
TEMP_MAP = {'friendly': 0.0, 'playful': 0.25, 'calm': 0.5, 'unknown': 0.5, 'shy': 0.75, 'timid': 0.85, 'reactive': 1.0}


def parse_ts(val) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)) or str(val).strip() == '':
        return np.nan
    return datetime.fromisoformat(str(val).strip().replace('Z', '+00:00')).timestamp()


def compute_past_only_velocity(records, prior_strength=5.0, default_rate=0.50):
    """Compute strictly past-only rolling rescuer 30d long-stay rate & active shelter occupancy.

    Leakage guarantee: For listing i published at t_i, ONLY resolved listings j with
    resolved_ts_j < t_i are used for rescuer velocity, and ONLY listings j with
    pub_ts_j < t_i <= end_ts_j are counted in active shelter occupancy.
    """
    n = len(records)
    pub = np.array([parse_ts(r['published']) for r in records], dtype=np.float64)
    out_ts = np.array([parse_ts(r.get('outcome_at') or r.get('event_at')) for r in records], dtype=np.float64)
    last_active = np.array([parse_ts(r.get('last_confirmed_active_at') or r.get('observed') or r['published']) for r in records], dtype=np.float64)
    status = [str(r.get('status') or r.get('outcome_status') or 'active').strip().lower() for r in records]
    rescuers = [str(r['RescuerID']) for r in records]

    # Exact resolved binary outcome (> 30 days) for uncensored rows only
    resolved_long = np.full(n, np.nan, dtype=np.float64)
    resolved_at = np.full(n, np.nan, dtype=np.float64)
    active_end = np.where(np.isfinite(out_ts), out_ts, last_active)
    for i in range(n):
        if status[i] == 'adopted' and np.isfinite(out_ts[i]):
            days = (out_ts[i] - pub[i]) / 86400.0
            resolved_long[i] = 1.0 if days > 30.0 else 0.0
            # Binary >30d label is known on day 30 for long stays, or at adoption for <=30d stays
            resolved_at[i] = (pub[i] + 30.0 * 86400.0) if days > 30.0 else out_ts[i]
        elif np.isfinite(active_end[i]):
            days = (active_end[i] - pub[i]) / 86400.0
            if days > 30.0:
                resolved_long[i] = 1.0
                resolved_at[i] = pub[i] + 30.0 * 86400.0

    rescuer_rate = np.full(n, default_rate, dtype=np.float64)
    rescuer_prior_n = np.zeros(n, dtype=np.float64)
    shelter_occupancy = np.zeros(n, dtype=np.float64)
    rolling_90d_rate = np.full(n, default_rate, dtype=np.float64)

    rescuer_map = {}
    rescuer_ids = np.empty(n, dtype=np.int32)
    for i, r_str in enumerate(rescuers):
        rid = rescuer_map.get(r_str)
        if rid is None:
            rid = len(rescuer_map)
            rescuer_map[r_str] = rid
        rescuer_ids[i] = rid

    mature_at = pub + 30.0 * 86400.0
    valid_res = np.isfinite(resolved_at)

    for i in range(n):
        t_i = pub[i]
        # Mature-cohort guard (prevents right-truncation bias): only include prior listings
        # whose full 30-day window matured strictly before t_i (pub_j + 30d <= t_i)
        past_resolved = valid_res & (resolved_at < t_i) & (mature_at <= t_i)
        global_rate = float(np.mean(resolved_long[past_resolved])) if past_resolved.any() else default_rate
        # Recent 90-day mature window for seasonal / year-over-year base-rate tracking
        recent_res = past_resolved & (pub >= (t_i - 120.0 * 86400.0))
        if int(recent_res.sum()) >= 15:
            rolling_90d_rate[i] = float(np.mean(resolved_long[recent_res]))
        else:
            rolling_90d_rate[i] = global_rate

        same_r = rescuer_ids == rescuer_ids[i]
        r_past = past_resolved & same_r
        cnt = int(r_past.sum())
        rescuer_prior_n[i] = float(cnt)
        if cnt > 0:
            pos = float(resolved_long[r_past].sum())
            rescuer_rate[i] = (pos + prior_strength * global_rate) / (cnt + prior_strength)
        else:
            rescuer_rate[i] = global_rate

        # Active shelter occupancy at t_i (listings published before t_i and still active at t_i)
        occ = same_r & (pub < t_i) & (active_end >= t_i)
        shelter_occupancy[i] = float(occ.sum())

    return {
        'rescuer_30d_rate': rescuer_rate,
        'rescuer_prior_n': rescuer_prior_n,
        'shelter_occupancy': shelter_occupancy,
        'rolling_90d_rate': rolling_90d_rate,
    }


def build_right_censored_intervals(records):
    """Map shelter outcomes into right-censored discrete-time intervals (0-7d, 8-30d, >30d).

    Rows that are withdrawn, transferred, fostered, or deceased before day 30 are marked
    right-censored (NEVER mislabeled as Speed 4 / >30d).
    """
    n = len(records)
    duration_days = np.zeros(n, dtype=np.float64)
    adopted = np.zeros(n, dtype=bool)
    censored_before_30 = np.zeros(n, dtype=bool)
    y_over_30 = np.full(n, -1, dtype=int)  # -1 means right-censored before day 30

    for i, r in enumerate(records):
        t0 = parse_ts(r['published'])
        st = str(r.get('status') or r.get('outcome_status') or 'active').strip().lower()
        t_out = parse_ts(r.get('outcome_at') or r.get('event_at'))
        t_obs = parse_ts(r.get('last_confirmed_active_at') or r.get('observed'))
        t_end = t_out if np.isfinite(t_out) else t_obs
        days = max(0.0, (t_end - t0) / 86400.0) if np.isfinite(t_end) else 0.0
        duration_days[i] = days

        if st == 'adopted' and np.isfinite(t_out):
            adopted[i] = True
            y_over_30[i] = 1 if days > 30.0 else 0
        elif st == 'active' and days > 30.0:
            y_over_30[i] = 1
        else:
            # Withdrawn, fostered, transferred, deceased, or active < 30d -> right-censored
            if days > 30.0:
                y_over_30[i] = 1
            else:
                censored_before_30[i] = True
                y_over_30[i] = -1

    return {
        'duration_days': duration_days,
        'adopted': adopted,
        'censored_before_30': censored_before_30,
        'y_over_30': y_over_30,
    }


def build_day0_feature_matrix(records, velocity):
    """Build nonlinear species-aware Day-0 feature matrix (profile, intake, interactions, seasonality, velocity)."""
    rows = []
    roll90 = velocity.get('rolling_90d_rate', velocity['rescuer_30d_rate'])
    for i, r in enumerate(records):
        p0 = float(np.clip(float(r['frozen_day0_prob']), CLIP_EPS, 1.0 - CLIP_EPS))
        intake = INTAKE_MAP.get(str(r.get('intake_type', 'stray')).strip().lower(), 0.0)
        temp = TEMP_MAP.get(str(r.get('temperament_tag', 'unknown')).strip().lower(), 0.5)
        weight = float(r.get('weight_kg') if r.get('weight_kg') not in (None, '') else 5.0)
        vet_tier = float(r.get('vet_severity_tier') or 0.0)
        age = float(r.get('Age') if r.get('Age') is not None else r.get('age_months', 12))
        qty = float(r.get('Quantity') if r.get('Quantity') is not None else r.get('quantity', 1))
        species = float(r.get('Type') if r.get('Type') is not None else r.get('species', 1))
        is_cat = 1.0 if species == 2.0 else 0.0
        log_age = float(np.log1p(max(0.0, age)))
        is_kitten = 1.0 if (is_cat == 1.0 and age < 4.0) else 0.0
        is_puppy = 1.0 if (is_cat == 0.0 and age < 4.0) else 0.0
        is_senior = 1.0 if age >= 84.0 else 0.0

        # Seasonality (kitten season / holiday waves)
        pub_s = str(r.get('published', '')).strip().replace('Z', '+00:00')
        try:
            doy = datetime.fromisoformat(pub_s).timetuple().tm_yday
        except Exception:
            doy = 180
        ang = 2.0 * np.pi * (doy / 365.25)

        is_altered = float(r.get('is_altered')) if r.get('is_altered') not in (None, '') else 0.5
        is_black = float(r.get('is_black')) if r.get('is_black') not in (None, '') else 0.5
        has_name = float(r.get('has_name')) if r.get('has_name') not in (None, '') else 0.5
        breed_risk = float(r.get('breed_prior_logit')) if r.get('breed_prior_logit') not in (None, '') else 0.0

        rows.append([
            logit(p0),
            intake,
            temp,
            np.log1p(max(0.0, weight)),
            vet_tier,
            log_age,
            np.log1p(max(1.0, qty)),
            is_cat,
            is_kitten,
            is_puppy,
            is_senior,
            is_cat * log_age,
            is_cat * vet_tier,
            is_cat * intake,
            np.sin(ang),
            np.cos(ang),
            is_altered,
            is_black,
            has_name,
            breed_risk,
            logit(np.clip(velocity['rescuer_30d_rate'][i], 0.02, 0.98)),
            logit(np.clip(roll90[i], 0.02, 0.98)),
            np.log1p(velocity['shelter_occupancy'][i]),
        ])
    return np.asarray(rows, dtype=np.float64)


def _fit_hazard_ensemble(X_fit, y_fit, X_tr, X_va):
    """Fit regularized HistGradientBoosting + LogisticRegression hazard head (falls back to LR if small)."""
    if len(np.unique(y_fit)) < 2:
        rate = float(y_fit.mean()) if len(y_fit) else 0.2
        return np.full(len(X_tr), rate), np.full(len(X_va), rate)

    lr_c = 0.5 if len(y_fit) >= 1000 else 0.03
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=lr_c, max_iter=500)).fit(X_fit, y_fit)
    p_tr_lr = lr.predict_proba(X_tr)[:, 1]
    p_va_lr = lr.predict_proba(X_va)[:, 1]

    if len(y_fit) >= 1000 and min(int(y_fit.sum()), int((1 - y_fit).sum())) >= 60:
        hgb = HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.05,
            max_iter=160,
            min_samples_leaf=25,
            l2_regularization=3.0,
            random_state=42,
        ).fit(X_fit, y_fit)
        p_tr_gb = hgb.predict_proba(X_tr)[:, 1]
        p_va_gb = hgb.predict_proba(X_va)[:, 1]
        return 0.65 * p_tr_gb + 0.35 * p_tr_lr, 0.65 * p_va_gb + 0.35 * p_va_lr
    return p_tr_lr, p_va_lr


def fit_right_censored_survival_components(X_tr, surv_tr, X_va):
    """Fit 2-interval right-censored nonlinear discrete-time hazard models (0-7d, 8-30d)
    with strictly pre-cutoff competing-risks & species-aware calibration.

    Returns (p_tr, p_va, h0_tr, h0_va, h1_tr, h1_va) where:
      P(wait > 30d | Day 0) = calibrated((1 - h0) * (1 - h1))
      P(wait > 30d | alive at Day 7) = 1 - h1
    Censored rows contribute cleanly to every interval they survived in full.
    """
    days = surv_tr['duration_days']
    adopted = surv_tr['adopted']
    y_over_30 = surv_tr['y_over_30']

    # Interval 0 (0-7d): eligible if adopted <=7d OR observed alive past day 7
    m0 = (adopted & (days <= 7.0)) | (days > 7.0)
    y0 = (adopted[m0] & (days[m0] <= 7.0)).astype(int)
    h0_tr, h0_va = _fit_hazard_ensemble(X_tr[m0], y0, X_tr, X_va)

    # Interval 1 (8-30d): at risk only if alive > 7d, and either adopted in (7, 30] or observed alive > 30d
    m1 = (days > 7.0) & ((adopted & (days <= 30.0)) | (days > 30.0))
    y1 = (adopted[m1] & (days[m1] <= 30.0)).astype(int)
    h1_tr, h1_va = _fit_hazard_ensemble(X_tr[m1], y1, X_tr, X_va)

    p_tr_raw = np.clip((1.0 - h0_tr) * (1.0 - h1_tr), CLIP_EPS, 1.0 - CLIP_EPS)
    p_va_raw = np.clip((1.0 - h0_va) * (1.0 - h1_va), CLIP_EPS, 1.0 - CLIP_EPS)

    # Competing-risks & species-aware calibration strictly on pre-cutoff uncensored tail
    # (prevents non-adoption transfers/RTO/euthanasia from shifting P(>30d) upward!)
    unc_idx = np.where(y_over_30 >= 0)[0]
    if len(unc_idx) >= 300 and len(X_tr) >= 500:
        split = int(len(X_tr) * 0.72)
        sub_days = days[:split]
        sub_ad = adopted[:split]
        sm0 = (sub_ad & (sub_days <= 7.0)) | (sub_days > 7.0)
        sy0 = (sub_ad[sm0] & (sub_days[sm0] <= 7.0)).astype(int)
        sm1 = (sub_days > 7.0) & ((sub_ad & (sub_days <= 30.0)) | (sub_days > 30.0))
        sy1 = (sub_ad[sm1] & (sub_days[sm1] <= 30.0)).astype(int)
        cal_mask = (np.arange(len(X_tr)) >= split) & (y_over_30 >= 0)
        if int(cal_mask.sum()) >= 80 and len(np.unique(y_over_30[cal_mask])) == 2:
            _, h0_cal = _fit_hazard_ensemble(X_tr[:split][sm0], sy0, X_tr[:split], X_tr[cal_mask])
            _, h1_cal = _fit_hazard_ensemble(X_tr[:split][sm1], sy1, X_tr[:split], X_tr[cal_mask])
            p_cal_raw = np.clip((1.0 - h0_cal) * (1.0 - h1_cal), CLIP_EPS, 1.0 - CLIP_EPS)
            # Species + puppy/kitten offsets alongside raw survival logit (cols 7=is_cat, 8=is_kitten, 9=is_puppy)
            def _cal_mat(p_vec, X_mat):
                return np.column_stack([logit(p_vec), X_mat[:, 7], X_mat[:, 8], X_mat[:, 9]])
            cal_lr = LogisticRegression(C=2.0, max_iter=500).fit(_cal_mat(p_cal_raw, X_tr[cal_mask]), y_over_30[cal_mask])
            p_tr = np.clip(cal_lr.predict_proba(_cal_mat(p_tr_raw, X_tr))[:, 1], CLIP_EPS, 1.0 - CLIP_EPS)
            p_va = np.clip(cal_lr.predict_proba(_cal_mat(p_va_raw, X_va))[:, 1], CLIP_EPS, 1.0 - CLIP_EPS)
            return p_tr, p_va, h0_tr, h0_va, h1_tr, h1_va

    return p_tr_raw, p_va_raw, h0_tr, h0_va, h1_tr, h1_va


def fit_right_censored_survival(X_tr, surv_tr, X_va):
    """Convenience wrapper returning (p_tr, p_va) for P(wait > 30d | Day 0)."""
    p_tr, p_va, _, _, _, _ = fit_right_censored_survival_components(X_tr, surv_tr, X_va)
    return p_tr, p_va


def full_classification_metrics(y, p, *, records=None):
    """Compute all 10 core metrics (ROC-AUC, PR-AUC, Acc, Prec, Rec, F1, Spec, Brier, ECE, Kitten@35%)."""
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), CLIP_EPS, 1.0 - CLIP_EPS)
    yhat = (p >= 0.50).astype(int)
    neg = (y == 0)
    spec = float((yhat[neg] == 0).mean()) if neg.any() else None
    out = dict(
        n=int(len(y)),
        roc_auc=float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        pr_auc=float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
        accuracy=float(accuracy_score(y, yhat)),
        precision=float(precision_score(y, yhat, zero_division=0)),
        recall=float(recall_score(y, yhat, zero_division=0)),
        f1=float(f1_score(y, yhat, zero_division=0)),
        specificity=spec,
        brier=float(brier_score_loss(y, p)),
        ece_10=ece_10(y, p),
    )
    if records is not None:
        kit = np.array([
            (int(r.get('Type', r.get('species', 1))) == 2)
            and (int(r.get('Quantity', r.get('quantity', 1))) == 1)
            and (float(r.get('Age', r.get('age_months', 12))) < 4.0)
            for r in records
        ], dtype=bool)
        kit_pos = kit & (y == 1)
        if kit_pos.any():
            out['single_kitten_recall_50'] = float((p[kit_pos] >= 0.50).mean())
            out['single_kitten_recall_35_day21'] = float((p[kit_pos] >= 0.35).mean())
            out['single_kitten_long_n'] = int(kit_pos.sum())
    return out


def build_day7_matrix(records, p_day0):
    """Build Stage-2 Day-7 engagement design matrix (base logit + log counts + inquiry/reply rates)."""
    rows = []
    for i, r in enumerate(records):
        imp = max(0, int(r.get('impressions_7d', 0)))
        views = max(0, int(r.get('views_7d', 0)))
        uniq = min(views, max(0, int(r.get('unique_visitors_7d', 0))))
        inq = max(0, int(r.get('inquiries_7d', 0)))
        rep = max(0, int(r.get('replies_7d', 0)))
        reply_h = float(r.get('median_reply_hours') if r.get('median_reply_hours') not in (None, '') else 24.0)
        rows.append([
            logit(np.clip(p_day0[i], CLIP_EPS, 1.0 - CLIP_EPS)),
            np.log1p(imp),
            np.log1p(views),
            np.log1p(uniq),
            np.log1p(inq),
            np.log1p(rep),
            inq / (uniq + 1.0),
            rep / (inq + 1.0),
            np.log1p(max(0.0, reply_h)),
        ])
    return np.asarray(rows, dtype=np.float64)


def evaluate_track2_cohort(records, cutoff_iso, *, photo_ctr_df=None, photo_features=None):
    """Run all 4 Track 2 priorities end-to-end on a chronologically split cohort."""
    cutoff = parse_ts(cutoff_iso)
    records = sorted(records, key=lambda r: parse_ts(r['published']))
    velocity = compute_past_only_velocity(records)
    surv = build_right_censored_intervals(records)
    X_day0 = build_day0_feature_matrix(records, velocity)
    pub = np.array([parse_ts(r['published']) for r in records], dtype=np.float64)

    # Embargo unresolved windows rather than using outcomes not yet known at fit time.
    tr_mask = pub + 30 * 86400 < cutoff
    va_mask = (pub >= cutoff) & (surv['y_over_30'] >= 0)  # evaluate on uncensored future outcomes
    if not tr_mask.any() or not va_mask.any():
        raise ValueError('Both pre-cutoff training and post-cutoff uncensored evaluation rows are required.')

    surv_tr = {k: v[tr_mask] for k, v in surv.items()}
    p_tr_surv, p_va_surv, h0_tr, h0_va, h1_tr, h1_va = fit_right_censored_survival_components(
        X_day0[tr_mask], surv_tr, X_day0[va_mask]
    )

    y_va = surv['y_over_30'][va_mask]
    va_records = [records[i] for i in np.where(va_mask)[0]]
    tr_records = [records[i] for i in np.where(tr_mask)[0]]
    p_va_static = np.array([float(r['frozen_day0_prob']) for r in va_records], dtype=np.float64)

    # Fit Stage-2 Day-7 engagement model strictly on pre-cutoff rows alive past day 7 with known outcomes
    # Fit directly on the original inputs to avoid an in-sample hazard as a training feature.
    tr_d7 = (surv['y_over_30'][tr_mask] >= 0) & (surv['duration_days'][tr_mask] > 7.0)
    X_d7_tr = build_day7_matrix([tr_records[i] for i in np.where(tr_d7)[0]], 1.0 - h1_tr[tr_d7])
    y_d7_tr = surv['y_over_30'][tr_mask][tr_d7]
    X_d7_va = build_day7_matrix(va_records, 1.0 - h1_va)

    has_d7_signal = (len(X_d7_tr) >= 10 and len(np.unique(y_d7_tr)) == 2
                     and float(np.ptp(X_d7_tr[:, 1:], axis=0).max()) > 0.0)
    if has_d7_signal:
        X_d7_tr = np.column_stack([X_day0[tr_mask][tr_d7], X_d7_tr[:,1:]])
        X_d7_va = np.column_stack([X_day0[va_mask], X_d7_va[:,1:]])
        d7_clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500)).fit(X_d7_tr, y_d7_tr)
        p_va_d7_cond = np.clip(d7_clf.predict_proba(X_d7_va)[:, 1], CLIP_EPS, 1.0 - CLIP_EPS)
        # Survival through day seven has already been observed.
        p_va_d7_joint = p_va_d7_cond
    else:
        p_va_d7_cond = np.clip(1.0 - h1_va, CLIP_EPS, 1.0 - CLIP_EPS)
        p_va_d7_joint = p_va_surv.copy()

    # Two-Stage Triage:
    #   - Stage-1 high-conf (<=0.25 / >=0.75) acts immediately on Day 0
    #   - Borderline (0.25-0.75) listings still active at Day 7 update with Day-7 engagement when logged
    hi_conf = (p_va_surv <= 0.25) | (p_va_surv >= 0.75)
    va_alive_7 = surv['duration_days'][va_mask] > 7.0
    p_va_two_stage = np.where((~hi_conf) & va_alive_7, p_va_d7_joint, p_va_surv)
    borderline_d7 = (~hi_conf) & va_alive_7

    # Quarterly rolling recalibration & subgroup drift check (chronological split on evaluation period)
    mid = len(y_va) // 2
    times = pub[va_mask]
    mature = times + 30 * 86400 < times[mid]
    if not mature.any() or len(np.unique(y_va[mature])) < 2:
        raise ValueError('Need mature calibration outcomes of both classes before evaluation')
    subgroups_eval = {
        'kittens': np.array([int(r.get('Type', r.get('species', 1))) == 2 and float(r.get('Age', r.get('age_months', 12))) < 4 for r in va_records[mid:]]),
        'puppies': np.array([int(r.get('Type', r.get('species', 1))) == 1 and float(r.get('Age', r.get('age_months', 12))) < 4 for r in va_records[mid:]]),
        'seniors': np.array([float(r.get('Age', r.get('age_months', 12))) >= 84 for r in va_records[mid:]]),
        'litters': np.array([int(r.get('Quantity', r.get('quantity', 1))) > 1 for r in va_records[mid:]]),
        'malay_text': np.array([bool(MALAY_RE.search(str(r.get('Description', '')))) for r in va_records[mid:]]),
    }
    recal = evaluate_recalibration(
        y_va[mature], p_va_two_stage[mature], y_va[mid:], p_va_two_stage[mid:],
        subgroups=subgroups_eval, ece_limit=0.03, bias_limit=0.05,
    )

    m_static = full_classification_metrics(y_va, p_va_static, records=va_records)
    m_surv = full_classification_metrics(y_va, p_va_surv, records=va_records)
    m_two_stage = full_classification_metrics(y_va, p_va_two_stage, records=va_records)
    m_stage1 = full_classification_metrics(y_va[hi_conf], p_va_surv[hi_conf]) if hi_conf.sum() >= 5 else None
    m_borderline_d0 = full_classification_metrics(y_va[borderline_d7], 1.0 - h1_va[borderline_d7]) if borderline_d7.sum() >= 5 else None
    m_borderline_d7 = full_classification_metrics(y_va[borderline_d7], p_va_d7_cond[borderline_d7]) if borderline_d7.sum() >= 5 else None
    sp_arr = np.array([int(r.get('Type', r.get('species', 1))) for r in va_records])
    by_species = {}
    for sp_name, sp_code in (('dog', 1), ('cat', 2)):
        sm = sp_arr == sp_code
        if int(sm.sum()) >= 10:
            by_species[sp_name] = full_classification_metrics(y_va[sm], p_va_two_stage[sm])

    photo_report = None
    if photo_ctr_df is not None and len(photo_ctr_df) >= 10:
        if photo_features is None:
            lap = photo_ctr_df['lap_sharpness'].fillna(0.0).to_numpy(dtype=np.float64)
            photo_features = np.column_stack([np.log1p(np.maximum(lap, 0.0)), np.log1p(photo_ctr_df['impressions'].to_numpy(dtype=np.float64))])
        mos = photo_ctr_df['quality_mos_optional'].to_numpy(dtype=np.float64) if 'quality_mos_optional' in photo_ctr_df.columns else None
        photo_report = evaluate_ctr_feature_matrix(
            photo_features,
            photo_ctr_df['impressions'].to_numpy(),
            photo_ctr_df['clicks'].to_numpy(),
            photo_ctr_df['feed_position'].to_numpy(),
            quality_mos=mos,
        )

    auc_gain = (m_two_stage['roc_auc'] - m_static['roc_auc']) if (m_two_stage['roc_auc'] is not None and m_static['roc_auc'] is not None) else 0.0
    gates = {
        'auc_gain_ge_002': bool(auc_gain >= 0.02),
        'brier_not_worse': bool(m_two_stage['brier'] <= m_static['brier']),
        'ece_le_003': bool(recal['selected_metrics']['ece_10'] <= 0.03),
        'stage1_acc_ge_80': bool(m_stage1 is not None and m_stage1['accuracy'] >= 0.80),
        'recalibration_healthy': bool(recal['healthy']),
    }

    return dict(
        n_total=int(len(records)),
        n_train=int(tr_mask.sum()),
        embargoed=int(((pub < cutoff) & ~tr_mask).sum()),
        day7_engagement_available=bool(has_d7_signal),
        n_eval_uncensored=int(va_mask.sum()),
        n_censored_before_30=int(surv['censored_before_30'].sum()),
        stage1_coverage=float(hi_conf.mean()),
        metrics={
            'day0_static': m_static,
            'day0_structured_survival_velocity': m_surv,
            'stage1_high_confidence': m_stage1,
            'stage2_borderline_day0_baseline': m_borderline_d0,
            'stage2_borderline_day7': m_borderline_d7,
            'two_stage_day7_full': m_two_stage,
            'by_species': by_species,
        },
        photo_ctr_quality=photo_report,
        recalibration=recal,
        promotion_gates=gates,
        approved_for_production=all(gates.values()),
    )


def load_partner_csv_bundle(day0_csv: Path, day7_csv: Path, outcomes_csv: Path):
    """Merge partner Day-0, Day-7 event log, and Day-30+ outcomes CSVs into Track 2 records."""
    d0 = pd.read_csv(day0_csv, dtype={'PetID':str},keep_default_na=False)
    d7 = pd.read_csv(day7_csv, dtype={'PetID':str,'event_id':str}) if day7_csv and day7_csv.exists() else pd.DataFrame(columns=['PetID', 'kind', 'visitor'])
    d30 = pd.read_csv(outcomes_csv, dtype={'PetID':str},keep_default_na=False)
    if d0.PetID.duplicated().any() or d30.PetID.duplicated().any():
        raise ValueError('Each listing and outcome must have a unique PetID')

    # Aggregate verified Day-7 engagement events per PetID
    eng = {}
    if len(d7):
        if d7.event_id.isna().any() or d7.duplicated(['PetID','event_id']).any():
            raise ValueError('Missing or duplicate event ID')
        start = pd.to_datetime(d7.PetID.map(d0.set_index('PetID').published),utc=True)
        when = pd.to_datetime(d7['at'],utc=True)
        verified = d7.verified.astype(str).str.strip().str.lower().isin(['true','1','yes'])
        d7 = d7[verified & (when >= start) & (when < start + pd.Timedelta(days=7))]
        for pid, g in d7.groupby('PetID'):
            kinds = g['kind'].astype(str).str.lower()
            visits = g[kinds == 'visit']
            eng[str(pid)] = dict(
                impressions_7d=int((kinds == 'impression').sum()),
                views_7d=int(len(visits)),
                unique_visitors_7d=int(visits['visitor'].dropna().nunique()),
                inquiries_7d=int((kinds == 'inquiry').sum()),
                replies_7d=int((kinds == 'reply').sum()),
            )
    out_map = {str(r['PetID']): r.to_dict() for _, r in d30.iterrows()}

    records = []
    for _, row in d0.iterrows():
        rec = row.to_dict()
        pid = str(rec['PetID'])
        rec.setdefault('frozen_day0_prob', 0.50)
        rec.update(eng.get(pid, dict(impressions_7d=0, views_7d=0, unique_visitors_7d=0, inquiries_7d=0, replies_7d=0)))
        if pid in out_map:
            rec['observed'] = out_map[pid].get('observed')
            rec['status'] = out_map[pid].get('status')
            rec['event_at'] = out_map[pid].get('event_at')
        records.append(rec)
    return records


def main():
    ap = argparse.ArgumentParser(description='Run full Track 2 Priorities 1-4 pipeline on partner CSV bundle.')
    ap.add_argument('--day0', type=Path, required=True)
    ap.add_argument('--day7', type=Path, required=True)
    ap.add_argument('--outcomes', type=Path, required=True)
    ap.add_argument('--cutoff', required=True, help='ISO-8601 chronological train/eval split timestamp')
    ap.add_argument('--photo-ctr', type=Path, help='Optional PHOTO_CTR_LOG_TEMPLATE.csv')
    ap.add_argument('--out', type=Path, help='Optional JSON output report path')
    args = ap.parse_args()

    records = load_partner_csv_bundle(args.day0, args.day7, args.outcomes)
    ctr_df = pd.read_csv(args.photo_ctr) if args.photo_ctr else None
    report = evaluate_track2_cohort(records, args.cutoff, photo_ctr_df=ctr_df)
    txt = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding='utf-8')
    print(txt)


if __name__ == '__main__':
    main()
