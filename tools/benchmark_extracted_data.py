"""Preprocess and strictly benchmark all newly extracted public datasets (Dec 29, 2026).

Runs 3 strictly leak-free experiments and saves all preprocessed tables + JSON metrics
under data/review/external_extracted/analysis/. Never touches app/ or the 15% locked holdout.

Experiments:
  A. PetFinder.my Day-0 (strictly nested 0-leak connected-component 5-fold CV, n=12,760):
     Tests whether newly extracted Malaysia breed traits (MalaysiaProhibitedDog,
     MalaysiaGuardedDog, MalaysiaPopularity, AvgPrice, weight, intelligence, lap-cat),
     Malaysia state economics (gdp_per_capita, population, density), and MIT-licensed
     HuggingFace shelter-dogs text-to-temperament extractors (49k dogs -> house_trained,
     special_needs, env_children/dogs/cats) improve PetFinder.my Day-0 over:
       (1) Pure tabular LGBM baseline
       (2) Verified nested 52 MB browser stack (0.71858)
       (3) Verified nested 5-backbone ceiling (0.72709)
  B. Protopopova et al. (Zenodo 5013284, CC0-1.0, n=289 shelter dogs):
     Strict dog-level 5-fold CV using ONLY each dog's first intake observation (zero
     observation-count leakage) to measure exact lift of structured in-kennel behavior
     over demographics alone for predicting Length of Stay (>= 30 days & continuous log-LOS).
  C. Multi-Shelter Real Temporal Benchmarks (6 municipal shelters, up to 2026):
     San Jose (CA), Montgomery County (MD), Sonoma County (CA), Dallas (TX),
     plus updated Austin (TX, thru 2025) and Long Beach (CA, thru 2025).
     Strict future-year holdout comparing:
       Arm 1: Static demographics (PetFinder-like Day-0 fields)
       Arm 2: + Intake type, intake condition, repeat stay_number (available at intake)
       Arm 3: + Intake timestamp + causal past-only shelter/breed velocity & congestion
       Arm 4: + Right-censored discrete survival hazard (all intakes incl. transfers/RTO)
     Evaluated BOTH on eventual adoptions AND on all-intake competing-risk outcomes.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

from clean_slate_survival import build_connected_components
from evaluate_risk_ensemble import CATEGORICAL_COLS, build_base_features, common_breeds
from verify_run import DATA, development_rows

EXT = DATA / 'review/external_extracted'
OUT = EXT / 'analysis'
OUT.mkdir(parents=True, exist_ok=True)


def safe_logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return logit(p)


def ece_10(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        if m.any():
            ece += (m.sum() / n) * abs(y[m].mean() - p[m].mean())
    return float(ece)


def component_bootstrap_ci(y, p_new, p_ref, comp, n_boot=600, seed=42):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(comp, return_inverse=True)
    by_c = [[] for _ in range(len(uniq))]
    for i, c in enumerate(inv):
        by_c[c].append(i)
    by_c = [np.asarray(v, dtype=np.int64) for v in by_c]
    n_c = len(by_c)
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([by_c[c] for c in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], p_new[idx]) - roc_auc_score(y[idx], p_ref[idx]))
    lo, hi = np.quantile(diffs, [0.005, 0.995])
    return [float(lo), float(hi)]


def bootstrap_ci_95(y, p_new, p_ref, n_boot=400, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], p_new[idx]) - roc_auc_score(y[idx], p_ref[idx]))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return [float(lo), float(hi)]


# =============================================================================
# EXPERIMENT A: PetFinder.my Day-0 with newly extracted Malaysia traits & HF temperament
# =============================================================================
def build_petfinder_extracted_features(rows: pd.DataFrame):
    """Build clean external feature matrix for PetFinder.my dev rows from:
    1) Malaysia state economics (cjermain/malaysian-states + States-of-Malaysia.csv)
    2) Malaysia dog/cat breed traits (takaishikawa/tak-petfinder-externals)
    3) HuggingFace meganariley/shelter-dogs (MIT, 49k dogs) text-to-temperament classifiers
    """
    # 1. State economics
    mal_json = json.loads((EXT / 'kaggle_malaysian_states/malaysia.json').read_text(encoding='utf-8'))
    st_rows = {}
    for k, v in mal_json.items():
        area = max(float(v.get('total_area_km2', 1.0)), 1.0)
        pop = float(v.get('population', 0.0))
        st_rows[int(k)] = {
            'st_gdp': float(v.get('gdp', 0.0)),
            'st_gdp_pc': float(v.get('gdp_per_capita', 0.0)),
            'st_pop': pop,
            'st_area': area,
            'st_density': pop / area,
            'st_east_my': 1.0 if v.get('region') == 'East Malaysia' else 0.0,
        }
    st_df = pd.DataFrame([st_rows.get(int(s), {k: np.nan for k in next(iter(st_rows.values()))}) for s in rows.State])

    # 2. Breed traits (joined via BreedLabels.csv)
    bl = pd.read_csv(DATA / 'petfinder-adoption-prediction/BreedLabels.csv')
    bid_to_name = dict(zip(bl.BreedID.astype(int), bl.BreedName.astype(str)))

    dogs = pd.read_csv(EXT / 'kaggle_malaysia_breed_traits/pet-breed-characteristics/dog_breed_characteristics.csv')
    cats = pd.read_csv(EXT / 'kaggle_malaysia_breed_traits/pet-breed-characteristics/cat_breed_characteristics.csv')

    def norm_name(s):
        return ' '.join(str(s or '').lower().replace('-', ' ').replace('/', ' ').split())

    dog_map = {}
    for r in dogs.itertuples():
        rec = {
            'wt_kg': float(r.MaleWtKg) if pd.notna(r.MaleWtKg) else np.nan,
            'avg_price': float(r.AvgPupPrice) if pd.notna(r.AvgPupPrice) else np.nan,
            'intel': float(r.Intelligence) if pd.notna(r.Intelligence) else np.nan,
            'watchdog': float(r.Watchdog) if pd.notna(r.Watchdog) else np.nan,
            'my_guarded': 1.0 if pd.notna(r.MalaysiaGuardedDog) and str(r.MalaysiaGuardedDog).strip() not in ('', '0', 'No', 'no') else 0.0,
            'my_prohibited': 1.0 if pd.notna(r.MalaysiaProhibitedDog) and str(r.MalaysiaProhibitedDog).strip() not in ('', '0', 'No', 'no') else 0.0,
            'my_pop': float(r.MalaysiaPopularity) if pd.notna(r.MalaysiaPopularity) else np.nan,
            'us_pop': float(r.PopularityUS2017) if pd.notna(r.PopularityUS2017) else np.nan,
            'lap_cat': 0.0,
            'trait_matched': 1.0,
        }
        dog_map[norm_name(r.BreedName)] = rec
        if pd.notna(r.AltBreedName):
            for alt in str(r.AltBreedName).split(','):
                if norm_name(alt):
                    dog_map[norm_name(alt)] = rec

    cat_map = {}
    for r in cats.itertuples():
        rec = {
            'wt_kg': float(r.MaleWtKg) if pd.notna(r.MaleWtKg) else np.nan,
            'avg_price': float(r.AvgKittenPrice) if pd.notna(r.AvgKittenPrice) else np.nan,
            'intel': np.nan,
            'watchdog': 0.0,
            'my_guarded': 0.0,
            'my_prohibited': 0.0,
            'my_pop': float(r.MalaysiaPopularity) if pd.notna(r.MalaysiaPopularity) else np.nan,
            'us_pop': float(r.PopularityUS2017) if pd.notna(r.PopularityUS2017) else np.nan,
            'lap_cat': 1.0 if str(r.LapCat).strip().lower() == 'lap' else 0.0,
            'trait_matched': 1.0,
        }
        cat_map[norm_name(r.BreedName)] = rec
        if pd.notna(r.AltBreedName):
            for alt in str(r.AltBreedName).split(','):
                if norm_name(alt):
                    cat_map[norm_name(alt)] = rec

    empty_rec = {
        'wt_kg': np.nan, 'avg_price': np.nan, 'intel': np.nan, 'watchdog': np.nan,
        'my_guarded': 0.0, 'my_prohibited': 0.0, 'my_pop': np.nan, 'us_pop': np.nan,
        'lap_cat': np.nan, 'trait_matched': 0.0,
    }
    breed_feats = []
    for r in rows.itertuples():
        mp = dog_map if int(r.Type) == 1 else cat_map
        b1 = norm_name(bid_to_name.get(int(r.Breed1), ''))
        b2 = norm_name(bid_to_name.get(int(r.Breed2), ''))
        rec1 = mp.get(b1, empty_rec)
        rec2 = mp.get(b2, empty_rec)
        breed_feats.append({
            'b1_wt_kg': rec1['wt_kg'],
            'b1_avg_price': rec1['avg_price'],
            'b1_intel': rec1['intel'],
            'b1_watchdog': rec1['watchdog'],
            'b_my_guarded': max(rec1['my_guarded'], rec2['my_guarded']),
            'b_my_prohibited': max(rec1['my_prohibited'], rec2['my_prohibited']),
            'b1_my_pop': rec1['my_pop'],
            'b1_us_pop': rec1['us_pop'],
            'b1_lap_cat': rec1['lap_cat'],
            'b1_matched': rec1['trait_matched'],
            'b2_matched': rec2['trait_matched'],
        })
    br_df = pd.DataFrame(breed_feats)

    # 3. HuggingFace meganariley/shelter-dogs (MIT) text-to-temperament models
    print('  Training MIT HF shelter-dogs text-to-temperament extractors (49,036 dogs)...', flush=True)
    hf = pd.read_parquet(EXT / 'hf_shelter_dogs/train.parquet', columns=[
        'description', 'house_trained', 'special_needs', 'shots_current', 'fixed',
        'env_children', 'env_dogs', 'env_cats',
    ])
    hf_text = hf['description'].fillna('').astype(str)
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    X_hf = vec.fit_transform(hf_text)
    X_pf = vec.transform(rows.Description.fillna('').astype(str))

    hf_targets = {
        'hf_house_trained': (hf['house_trained'] == True).to_numpy(int),
        'hf_special_needs': (hf['special_needs'] == True).to_numpy(int),
        'hf_shots_current': (hf['shots_current'] == True).to_numpy(int),
        'hf_fixed': (hf['fixed'] == True).to_numpy(int),
        'hf_good_kids': (hf['env_children'] == 'yes').to_numpy(int),
        'hf_no_kids': (hf['env_children'] == 'no').to_numpy(int),
        'hf_good_dogs': (hf['env_dogs'] == 'yes').to_numpy(int),
        'hf_no_dogs': (hf['env_dogs'] == 'no').to_numpy(int),
        'hf_good_cats': (hf['env_cats'] == 'yes').to_numpy(int),
        'hf_no_cats': (hf['env_cats'] == 'no').to_numpy(int),
    }
    hf_feats = {}
    hf_cv_aucs = {}
    # Quick 20% holdout validation on HF itself to verify the text extractors actually work
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(hf))
    n_tr = int(0.8 * len(hf))
    tr_i, va_i = perm[:n_tr], perm[n_tr:]
    for name, y_hf in hf_targets.items():
        clf_v = LogisticRegression(C=1.5, max_iter=300).fit(X_hf[tr_i], y_hf[tr_i])
        hf_cv_aucs[name] = float(roc_auc_score(y_hf[va_i], clf_v.predict_proba(X_hf[va_i])[:, 1]))
        clf_full = LogisticRegression(C=1.5, max_iter=300).fit(X_hf, y_hf)
        hf_feats[name] = safe_logit(clf_full.predict_proba(X_pf)[:, 1])
    hf_df = pd.DataFrame(hf_feats)

    ext_df = pd.concat([st_df, br_df, hf_df], axis=1)
    ext_df.to_parquet(OUT / 'petfinder_extracted_features.parquet', index=False)
    stats = {
        'n_rows': len(ext_df),
        'n_features': ext_df.shape[1],
        'breed1_matched_rate': float(br_df['b1_matched'].mean()),
        'my_guarded_count': int(br_df['b_my_guarded'].sum()),
        'my_prohibited_count': int(br_df['b_my_prohibited'].sum()),
        'hf_extractor_holdout_aucs': hf_cv_aucs,
    }
    return ext_df, stats


def run_experiment_a():
    print('\n=== EXPERIMENT A: PETFINDER.MY DAY-0 (STRICT 0-LEAK CONNECTED-COMPONENT CV) ===', flush=True)
    rows = development_rows().reset_index(drop=True)
    speed = rows.AdoptionSpeed.to_numpy(dtype=np.int64)
    y = (speed >= 3).astype(int)
    with np.load(DATA / 'review/priority3_nested/oof.npz') as z:
        np.testing.assert_array_equal(z['pet'], rows.PetID.to_numpy(str))
        folds = z['folds'].astype(np.int64)
        p_52 = (z['nested_browser_52mb_4bit'][:, 3] + z['nested_browser_52mb_4bit'][:, 4]).astype(float)
        p_98 = (z['nested_browser_98mb_8bit'][:, 3] + z['nested_browser_98mb_8bit'][:, 4]).astype(float)
        p_5bb = (z['nested_full_research_ceiling'][:, 3] + z['nested_full_research_ceiling'][:, 4]).astype(float)
    comp, folds_chk, _ = build_connected_components(rows)
    np.testing.assert_array_equal(folds, folds_chk)

    ext_df, feat_stats = build_petfinder_extracted_features(rows)
    print(f"  Matched Breed1 traits: {feat_stats['breed1_matched_rate']*100:.1f}% | "
          f"MY guarded: {feat_stats['my_guarded_count']} | MY prohibited: {feat_stats['my_prohibited_count']}", flush=True)
    print('  HF text extractor holdout AUCs:', {k: round(v, 3) for k, v in feat_stats['hf_extractor_holdout_aucs'].items()}, flush=True)

    # 1. Pure tabular LGBM baseline vs Tabular + New Extracted Features (5-fold 0-leak CV)
    oof_tab_base = np.zeros(len(rows))
    oof_tab_ext = np.zeros(len(rows))
    oof_ext_only = np.zeros(len(rows))
    ext_num = ext_df.fillna(ext_df.median(numeric_only=True)).to_numpy(dtype=np.float64)

    for f in range(5):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        breed = common_breeds(rows.iloc[tr])
        x_tr = build_base_features(rows.iloc[tr], breed)
        x_va = build_base_features(rows.iloc[va], breed)
        for col in CATEGORICAL_COLS:
            codes = {k: i for i, k in enumerate(sorted(x_tr[col].unique()))}
            x_tr[col] = x_tr[col].map(codes).fillna(-1).astype(int)
            x_va[col] = x_va[col].map(codes).fillna(-1).astype(int)

        clf0 = LGBMClassifier(
            learning_rate=0.04, n_estimators=200, num_leaves=12, min_child_samples=45,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=3, verbosity=-1, random_state=42 + f
        ).fit(x_tr, y[tr], categorical_feature=CATEGORICAL_COLS)
        oof_tab_base[va] = clf0.predict_proba(x_va)[:, 1]

        x_tr_e = pd.concat([x_tr.reset_index(drop=True), ext_df.iloc[tr].reset_index(drop=True)], axis=1)
        x_va_e = pd.concat([x_va.reset_index(drop=True), ext_df.iloc[va].reset_index(drop=True)], axis=1)
        clf1 = LGBMClassifier(
            learning_rate=0.04, n_estimators=200, num_leaves=12, min_child_samples=45,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=3, verbosity=-1, random_state=42 + f
        ).fit(x_tr_e, y[tr], categorical_feature=CATEGORICAL_COLS)
        oof_tab_ext[va] = clf1.predict_proba(x_va_e)[:, 1]

        sc = StandardScaler().fit(ext_num[tr])
        lr_e = LogisticRegression(C=0.05, max_iter=400).fit(sc.transform(ext_num[tr]), y[tr])
        oof_ext_only[va] = lr_e.predict_proba(sc.transform(ext_num[va]))[:, 1]

    # 2. Strictly out-of-fold addition on top of verified nested 52MB, 98MB, and 5BB stacks
    def stack_add(base_p):
        lp = safe_logit(base_p)
        out = np.zeros(len(rows))
        for f in range(5):
            tr = np.where(folds != f)[0]
            va = np.where(folds == f)[0]
            sc = StandardScaler().fit(ext_num[tr])
            Xtr = np.column_stack([lp[tr], sc.transform(ext_num[tr])])
            Xva = np.column_stack([lp[va], sc.transform(ext_num[va])])
            fit = LogisticRegression(C=0.01, max_iter=400).fit(Xtr, y[tr])
            out[va] = fit.predict_proba(Xva)[:, 1]
        return out

    p_52_ext = stack_add(p_52)
    p_98_ext = stack_add(p_98)
    p_5bb_ext = stack_add(p_5bb)

    def summarize(name, p, ref=None):
        res = {
            'roc_auc': float(roc_auc_score(y, p)),
            'brier': float(brier_score_loss(y, p)),
            'ece_10': ece_10(y, p),
            'accuracy': float(accuracy_score(y, p >= 0.5)),
        }
        if ref is not None:
            res['delta_auc'] = float(res['roc_auc'] - roc_auc_score(y, ref))
            res['ci99_delta_auc'] = component_bootstrap_ci(y, p, ref, comp)
        print(f"  {name:34s} | AUC={res['roc_auc']:.5f}"
              + (f" (d={res['delta_auc']:+.5f}, CI99=[{res['ci99_delta_auc'][0]:+.5f}, {res['ci99_delta_auc'][1]:+.5f}])" if ref is not None else '')
              + f" | Brier={res['brier']:.5f} | Acc={res['accuracy']*100:.2f}%", flush=True)
        return res

    results = {
        'feature_stats': feat_stats,
        'extracted_features_only_lr': summarize('Extracted features only (LR)', oof_ext_only),
        'tabular_baseline': summarize('Tabular LGBM baseline', oof_tab_base),
        'tabular_plus_extracted': summarize('Tabular + MY traits + HF temp', oof_tab_ext, oof_tab_base),
        'nested_52mb_baseline': summarize('Nested 52MB baseline', p_52),
        'nested_52mb_plus_extracted': summarize('Nested 52MB + extracted', p_52_ext, p_52),
        'nested_98mb_baseline': summarize('Nested 98MB baseline', p_98),
        'nested_98mb_plus_extracted': summarize('Nested 98MB + extracted', p_98_ext, p_98),
        'nested_5bb_baseline': summarize('Nested 5BB ceiling baseline', p_5bb),
        'nested_5bb_plus_extracted': summarize('Nested 5BB + extracted', p_5bb_ext, p_5bb),
    }
    return results


# =============================================================================
# EXPERIMENT B: Protopopova et al. (CC0) In-Kennel Behavior -> Length of Stay
# =============================================================================
def run_experiment_b():
    print('\n=== EXPERIMENT B: PROTOPOPOVA (ZENODO CC0) IN-KENNEL BEHAVIOR -> LOS ===', flush=True)
    df = pd.read_excel(EXT / 'protopopova_behavior_los/InKennelBxPredictsStay.xlsx')
    df = df.sort_values(['id', 'day', 'date']).reset_index(drop=True)

    demo_cols = ['male', 'age', 'dogtype', 'size', 'shorthair', 'color', 'intake']
    beh_cols = [c for c in df.columns if c not in ['id', 'lengthofstay', 'breed', 'date', 'day', 'two'] + demo_cols]

    # STRICT LEAK-FREE: use ONLY each dog's FIRST observation (early intake) so observation count cannot leak LOS
    first_obs = df.groupby('id', as_index=False).first()
    # Also test <= day 3 mean (still strictly early; exclude dogs adopted before day 3 only if evaluating day-3 cohort)
    early3 = df[df['day'] <= 3].groupby('id', as_index=False)[beh_cols].mean()
    early3 = first_obs[['id', 'lengthofstay'] + demo_cols].merge(early3, on='id', how='inner')

    def eval_proto(frame, label):
        y_los = frame['lengthofstay'].to_numpy(float)
        y_log = np.log1p(y_los)
        y_bin30 = (y_los >= 30).astype(int)
        y_bin14 = (y_los >= 14).astype(int)

        X_demo = pd.get_dummies(frame[demo_cols].fillna(-1), drop_first=False).astype(float).to_numpy()
        X_beh = frame[beh_cols].fillna(0.0).to_numpy(float)
        X_both = np.hstack([X_demo, X_beh])

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        out = {}
        for target_name, y_bin in [('los_ge_30d', y_bin30), ('los_ge_14d', y_bin14)]:
            p_d = np.zeros(len(frame))
            p_b = np.zeros(len(frame))
            p_db = np.zeros(len(frame))
            for tr, va in skf.split(X_demo, y_bin):
                for Xm, arr in [(X_demo, p_d), (X_beh, p_b), (X_both, p_db)]:
                    sc = StandardScaler().fit(Xm[tr])
                    clf = LogisticRegression(C=0.2, max_iter=500).fit(sc.transform(Xm[tr]), y_bin[tr])
                    arr[va] = clf.predict_proba(sc.transform(Xm[va]))[:, 1]
            out[target_name] = {
                'n': int(len(frame)),
                'pos_rate': float(y_bin.mean()),
                'demo_only_auc': float(roc_auc_score(y_bin, p_d)),
                'behavior_only_auc': float(roc_auc_score(y_bin, p_b)),
                'demo_plus_behavior_auc': float(roc_auc_score(y_bin, p_db)),
                'delta_auc': float(roc_auc_score(y_bin, p_db) - roc_auc_score(y_bin, p_d)),
                'ci95_delta_auc': bootstrap_ci_95(y_bin, p_db, p_d),
            }
            r = out[target_name]
            print(f"  [{label}] {target_name} (n={r['n']}, pos={r['pos_rate']*100:.1f}%): "
                  f"demo={r['demo_only_auc']:.4f} | beh_only={r['behavior_only_auc']:.4f} | "
                  f"demo+beh={r['demo_plus_behavior_auc']:.4f} (d={r['delta_auc']:+.4f}, CI95=[{r['ci95_delta_auc'][0]:+.4f},{r['ci95_delta_auc'][1]:+.4f}])", flush=True)

        # Continuous log(1+LOS) Spearman
        r_d = np.zeros(len(frame))
        r_db = np.zeros(len(frame))
        for tr, va in skf.split(X_demo, y_bin14):
            for Xm, arr in [(X_demo, r_d), (X_both, r_db)]:
                sc = StandardScaler().fit(Xm[tr])
                reg = Ridge(alpha=50.0).fit(sc.transform(Xm[tr]), y_log[tr])
                arr[va] = reg.predict(sc.transform(Xm[va]))
        out['log_los_spearman'] = {
            'demo_only': float(spearmanr(y_los, r_d).statistic),
            'demo_plus_behavior': float(spearmanr(y_los, r_db).statistic),
        }
        return out

    return {
        'n_dogs': int(len(first_obs)),
        'n_obs_rows': int(len(df)),
        'n_behavior_features': len(beh_cols),
        'first_observation_only': eval_proto(first_obs, 'first_obs'),
        'early_day1_to_3_mean': eval_proto(early3, 'day<=3'),
    }


# =============================================================================
# EXPERIMENT C: 6 Real Municipal Shelters (Temporal + Intake + Velocity + Competing-Risk)
# =============================================================================
def benchmark_shelter_cohort(name: str, df: pd.DataFrame, train_max_year: int, test_year: int):
    """Run strictly causal temporal holdout on one municipal shelter.
    Required standardized columns:
      species, sex, breed, color, age_years, intake_date, outcome_date,
      days_in_shelter, intake_type, intake_condition, outcome_type, stay_number
    """
    df = df.copy()
    df['intake_date'] = pd.to_datetime(df['intake_date'], errors='coerce')
    df['outcome_date'] = pd.to_datetime(df['outcome_date'], errors='coerce')
    df = df.dropna(subset=['intake_date', 'days_in_shelter']).copy()
    df['days_in_shelter'] = pd.to_numeric(df['days_in_shelter'], errors='coerce')
    df = df[(df['days_in_shelter'] >= 0) & (df['days_in_shelter'] <= 1500)].copy()
    df['species_clean'] = df['species'].astype(str).str.lower().str.strip()
    df = df[df['species_clean'].isin(['dog', 'cat'])].copy()
    df = df.sort_values('intake_date').reset_index(drop=True)

    df['year'] = df['intake_date'].dt.year
    df['month'] = df['intake_date'].dt.month
    df['dow'] = df['intake_date'].dt.dayofweek
    df['is_adopted'] = df['outcome_type'].astype(str).str.lower().str.contains('adopt').astype(int)
    df['long_stay_30'] = (df['days_in_shelter'] >= 30).astype(int)
    # Competing-risk target across ALL intakes: 1 if NOT adopted within 30 days (either stayed >=30d OR exited non-adoption)
    df['not_adopted_30d'] = (~((df['is_adopted'] == 1) & (df['days_in_shelter'] < 30))).astype(int)

    # Strictly causal rolling 30-day shelter congestion & 90-day past adoption-rate/LOS features
    intake_ns = df['intake_date'].astype('int64').to_numpy()
    outcome_ns = df['outcome_date'].fillna(pd.Timestamp('2099-01-01')).astype('int64').to_numpy()
    day_ns = int(86400 * 1e9)
    n = len(df)
    in_30d = np.zeros(n, dtype=float)
    active_cnt = np.zeros(n, dtype=float)
    past_long_rate_90d = np.full(n, np.nan)
    past_sp_long_rate_90d = np.full(n, np.nan)

    # Vectorized searchsorted for intake volume in [t-30d, t)
    left30 = np.searchsorted(intake_ns, intake_ns - 30 * day_ns, side='left')
    in_30d = np.arange(n) - left30

    # Active shelter census at intake t (animals admitted before t and not yet exited before t)
    # Approximate cleanly via daily bin counts (exact to the day, O(N))
    in_day = (intake_ns // day_ns).astype(np.int64)
    out_day = (outcome_ns // day_ns).astype(np.int64)
    min_d = int(in_day.min())
    max_d = int(in_day.max()) + 2
    delta = np.zeros(max_d - min_d + 2, dtype=np.int64)
    np.add.at(delta, in_day - min_d, 1)
    valid_out = (out_day >= min_d) & (out_day <= max_d)
    np.add.at(delta, out_day[valid_out] - min_d + 1, -1)
    census = np.cumsum(delta)
    active_cnt = census[np.clip(in_day - min_d, 0, len(census) - 1)].astype(float)

    # Strictly causal past-outcome long-stay rate: only outcomes with outcome_date < intake_date!
    # Sort exited adoptions by outcome_date and use searchsorted on outcome_date
    ad_mask = (df['is_adopted'] == 1) & df['outcome_date'].notna()
    ad_df = df.loc[ad_mask, ['outcome_date', 'long_stay_30', 'species_clean']].sort_values('outcome_date')
    ad_out_ns = ad_df['outcome_date'].astype('int64').to_numpy()
    ad_long_cs = np.concatenate([[0.0], np.cumsum(ad_df['long_stay_30'].to_numpy(float))])
    r_idx = np.searchsorted(ad_out_ns, intake_ns, side='left')
    l_idx = np.searchsorted(ad_out_ns, intake_ns - 90 * day_ns, side='left')
    cnt90 = r_idx - l_idx
    past_long_rate_90d = np.where(cnt90 >= 20, (ad_long_cs[r_idx] - ad_long_cs[l_idx]) / np.maximum(cnt90, 1), np.nan)

    for sp in ('dog', 'cat'):
        m_sp = (df['species_clean'] == sp).to_numpy()
        ad_sp = ad_df[ad_df['species_clean'] == sp]
        sp_out_ns = ad_sp['outcome_date'].astype('int64').to_numpy()
        sp_cs = np.concatenate([[0.0], np.cumsum(ad_sp['long_stay_30'].to_numpy(float))])
        r_s = np.searchsorted(sp_out_ns, intake_ns[m_sp], side='left')
        l_s = np.searchsorted(sp_out_ns, intake_ns[m_sp] - 90 * day_ns, side='left')
        c_s = r_s - l_s
        past_sp_long_rate_90d[m_sp] = np.where(c_s >= 10, (sp_cs[r_s] - sp_cs[l_s]) / np.maximum(c_s, 1), np.nan)

    df['in_30d'] = in_30d
    df['active_census'] = active_cnt
    df['past_long_rate_90d'] = past_long_rate_90d
    df['past_sp_long_rate_90d'] = past_sp_long_rate_90d
    df['has_name'] = df['name'].fillna('').astype(str).str.strip().ne('').astype(int)
    df['is_mixed'] = df['breed'].fillna('').astype(str).str.lower().str.contains('mix|/').astype(int)

    # Train/test temporal split
    tr_all = df[df['year'] <= train_max_year].copy()
    te_all = df[df['year'] == test_year].copy()
    tr_ad = tr_all[tr_all['is_adopted'] == 1].copy()
    te_ad = te_all[te_all['is_adopted'] == 1].copy()

    if len(tr_ad) < 500 or len(te_ad) < 200:
        return {'error': f'Insufficient rows: tr_ad={len(tr_ad)}, te_ad={len(te_ad)}'}

    cat_static = ['species_clean', 'sex', 'breed_top', 'color_top']
    cat_intake = ['intake_type', 'intake_condition']

    top_breeds = set(tr_all['breed'].astype(str).value_counts().head(60).index)
    top_colors = set(tr_all['color'].astype(str).value_counts().head(35).index)
    for dsub in (tr_all, te_all, tr_ad, te_ad):
        dsub['breed_top'] = dsub['breed'].astype(str).where(dsub['breed'].astype(str).isin(top_breeds), 'OTHER')
        dsub['color_top'] = dsub['color'].astype(str).where(dsub['color'].astype(str).isin(top_colors), 'OTHER')
        dsub['age_years'] = pd.to_numeric(dsub['age_years'], errors='coerce')
        dsub['stay_number'] = pd.to_numeric(dsub['stay_number'], errors='coerce').fillna(1.0)

    def prep_xy(tr_df, te_df, num_cols, cat_cols):
        Xtr = tr_df[num_cols + cat_cols].copy()
        Xte = te_df[num_cols + cat_cols].copy()
        for c in cat_cols:
            codes = {k: i for i, k in enumerate(sorted(Xtr[c].astype(str).unique()))}
            Xtr[c] = Xtr[c].astype(str).map(codes).fillna(-1).astype(int)
            Xte[c] = Xte[c].astype(str).map(codes).fillna(-1).astype(int)
        return Xtr, Xte

    def fit_eval(tr_df, te_df, y_col, num_cols, cat_cols, seed=42):
        Xtr, Xte = prep_xy(tr_df, te_df, num_cols, cat_cols)
        ytr = tr_df[y_col].to_numpy(int)
        yte = te_df[y_col].to_numpy(int)
        clf = LGBMClassifier(
            learning_rate=0.04, n_estimators=280, num_leaves=23, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=3, verbosity=-1, random_state=seed
        ).fit(Xtr, ytr, categorical_feature=cat_cols)
        p = clf.predict_proba(Xte)[:, 1]
        return p, {
            'n': int(len(yte)),
            'pos_rate': float(yte.mean()),
            'roc_auc': float(roc_auc_score(yte, p)),
            'brier': float(brier_score_loss(yte, p)),
            'ece_10': ece_10(yte, p),
            'accuracy': float(accuracy_score(yte, p >= 0.5)),
        }

    # Right-censored discrete survival hazard trained on ALL intakes (adopted = event, other exit = censored)
    def fit_survival_all_intakes(tr_df, te_df, num_cols, cat_cols):
        bins = [(0, 3), (3, 7), (7, 14), (14, 30)]
        Xtr, Xte = prep_xy(tr_df, te_df, num_cols, cat_cols)
        days = tr_df['days_in_shelter'].to_numpy(float)
        ad = tr_df['is_adopted'].to_numpy(int)
        surv_30 = np.ones(len(te_df), dtype=float)
        for bi, (lo, hi) in enumerate(bins):
            at_risk = days >= lo
            event = (ad == 1) & (days >= lo) & (days < hi)
            clf = LGBMClassifier(
                learning_rate=0.04, n_estimators=220, num_leaves=19, min_child_samples=50,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=3, verbosity=-1, random_state=100 + bi
            ).fit(Xtr.iloc[at_risk], event[at_risk].astype(int), categorical_feature=cat_cols)
            h = np.clip(clf.predict_proba(Xte)[:, 1], 1e-5, 1.0 - 1e-5)
            surv_30 *= (1.0 - h)
        return surv_30

    num_static = ['age_years', 'has_name', 'is_mixed']
    num_intake = num_static + ['stay_number']
    num_temp = num_intake + ['month', 'dow', 'in_30d', 'active_census', 'past_long_rate_90d', 'past_sp_long_rate_90d']

    # --- Evaluation 1: Eventual adoptions (long_stay_30) ---
    p1, m1 = fit_eval(tr_ad, te_ad, 'long_stay_30', num_static, cat_static, seed=1)
    p2, m2 = fit_eval(tr_ad, te_ad, 'long_stay_30', num_intake, cat_static + cat_intake, seed=2)
    p3, m3 = fit_eval(tr_ad, te_ad, 'long_stay_30', num_temp, cat_static + cat_intake, seed=3)
    p4_surv = fit_survival_all_intakes(tr_all, te_ad, num_temp, cat_static + cat_intake)
    yte_ad = te_ad['long_stay_30'].to_numpy(int)
    m4 = {
        'n': int(len(yte_ad)), 'pos_rate': float(yte_ad.mean()),
        'roc_auc': float(roc_auc_score(yte_ad, p4_surv)),
        'brier': float(brier_score_loss(yte_ad, p4_surv)),
        'ece_10': ece_10(yte_ad, p4_surv),
        'accuracy': float(accuracy_score(yte_ad, p4_surv >= 0.5)),
    }
    p_blend = 0.5 * p3 + 0.5 * p4_surv
    m4b = {
        'n': int(len(yte_ad)), 'pos_rate': float(yte_ad.mean()),
        'roc_auc': float(roc_auc_score(yte_ad, p_blend)),
        'brier': float(brier_score_loss(yte_ad, p_blend)),
        'ece_10': ece_10(yte_ad, p_blend),
        'accuracy': float(accuracy_score(yte_ad, p_blend >= 0.5)),
    }
    for m, p in [(m2, p2), (m3, p3), (m4, p4_surv), (m4b, p_blend)]:
        m['delta_auc_vs_static'] = float(m['roc_auc'] - m1['roc_auc'])
        m['ci95_delta_auc'] = bootstrap_ci_95(yte_ad, p, p1)

    # --- Evaluation 2: Competing-risk ALL intakes (not_adopted_30d) ---
    pa1, ma1 = fit_eval(tr_all, te_all, 'not_adopted_30d', num_static, cat_static, seed=11)
    pa2, ma2 = fit_eval(tr_all, te_all, 'not_adopted_30d', num_intake, cat_static + cat_intake, seed=12)
    pa3, ma3 = fit_eval(tr_all, te_all, 'not_adopted_30d', num_temp, cat_static + cat_intake, seed=13)
    yte_all = te_all['not_adopted_30d'].to_numpy(int)
    for m, p in [(ma2, pa2), (ma3, pa3)]:
        m['delta_auc_vs_static'] = float(m['roc_auc'] - ma1['roc_auc'])
        m['ci95_delta_auc'] = bootstrap_ci_95(yte_all, p, pa1)

    print(f"  [{name}] (train<={train_max_year}, test={test_year}) "
          f"ADOPT(n={m1['n']}): static={m1['roc_auc']:.4f} -> +intake={m2['roc_auc']:.4f} -> "
          f"+temp/vel={m3['roc_auc']:.4f} -> surv={m4['roc_auc']:.4f} -> blend={m4b['roc_auc']:.4f} "
          f"(best d={max(m2['delta_auc_vs_static'], m3['delta_auc_vs_static'], m4['delta_auc_vs_static'], m4b['delta_auc_vs_static']):+.4f}) | "
          f"ALL-INTAKE(n={ma1['n']}): static={ma1['roc_auc']:.4f} -> +intake={ma2['roc_auc']:.4f} -> +temp={ma3['roc_auc']:.4f} "
          f"(d={ma3['delta_auc_vs_static']:+.4f})", flush=True)

    return {
        'shelter': name,
        'train_max_year': train_max_year,
        'test_year': test_year,
        'train_all_intakes': int(len(tr_all)),
        'train_adoptions': int(len(tr_ad)),
        'test_all_intakes': int(len(te_all)),
        'test_adoptions': int(len(te_ad)),
        'eventual_adoptions_30d': {
            'arm1_static': m1,
            'arm2_plus_intake_cond': m2,
            'arm3_plus_timestamps_velocity': m3,
            'arm4_right_censored_survival': m4,
            'arm4b_blend': m4b,
        },
        'all_intakes_competing_risk_not_adopted_30d': {
            'arm1_static': ma1,
            'arm2_plus_intake_cond': ma2,
            'arm3_plus_timestamps_velocity': ma3,
        },
    }


def run_experiment_c():
    print('\n=== EXPERIMENT C: 6 REAL MUNICIPAL SHELTERS (TEMPORAL + INTAKE + COMPETING-RISK) ===', flush=True)
    out = {}

    # 1. Multi-shelter stays.parquet (Austin TX, San Jose CA, Long Beach CA, Montgomery MD)
    stays = pd.read_parquet(EXT / 'kaggle_us_multi_shelter/stays.parquet')
    stays_std = stays.rename(columns={'age_years_at_intake': 'age_years'})
    for sh_name, tr_max, te_yr in [
        ('San Jose Animal Care Center (CA)', 2024, 2025),
        ('Montgomery County Animal Services (MD)', 2024, 2025),
        ('Austin Animal Center (TX)', 2024, 2025),
        ('Long Beach Animal Care Services (CA)', 2024, 2025),
    ]:
        sub = stays_std[stays_std['shelter'] == sh_name]
        out[sh_name] = benchmark_shelter_cohort(sh_name, sub, tr_max, te_yr)

    # 2. Sonoma County (CA)
    son = pd.read_csv(EXT / 'kaggle_sonoma/Animal_Shelter_Intake_and_Outcome.csv', low_memory=False)
    dob = pd.to_datetime(son['Date Of Birth'], errors='coerce')
    ind = pd.to_datetime(son['Intake Date'], errors='coerce')
    son_std = pd.DataFrame({
        'species': son['Type'],
        'sex': son['Sex'],
        'breed': son['Breed'],
        'color': son['Color'],
        'name': son['Name'],
        'age_years': (ind - dob).dt.days / 365.25,
        'intake_date': son['Intake Date'],
        'outcome_date': son['Outcome Date'],
        'days_in_shelter': son['Days in Shelter'],
        'intake_type': son['Intake Type'],
        'intake_condition': son['Intake Condition'],
        'outcome_type': son['Outcome Type'],
        'stay_number': son.groupby('Animal ID').cumcount() + 1,
    })
    out['Sonoma County Animal Services (CA)'] = benchmark_shelter_cohort(
        'Sonoma County Animal Services (CA)', son_std, 2021, 2022
    )

    # 3. Dallas Animal Services (TX)
    dal = pd.read_csv(EXT / 'kaggle_dallas/shelterdata2017-2021.csv', low_memory=False)
    d_in = pd.to_datetime(dal['Intake_Date'], errors='coerce')
    d_out = pd.to_datetime(dal['Outcome_Date'], errors='coerce')
    dal_std = pd.DataFrame({
        'species': dal['Animal_Type'],
        'sex': 'Unknown',
        'breed': dal['Animal_Breed'],
        'color': dal['Animal_Origin'].fillna('Unknown'),
        'name': dal['Chip_Status'].fillna(''),
        'age_years': np.nan,
        'intake_date': d_in,
        'outcome_date': d_out,
        'days_in_shelter': (d_out - d_in).dt.days,
        'intake_type': dal['Intake_Type'].astype(str) + '|' + dal['Intake_Subtype'].fillna('').astype(str),
        'intake_condition': dal['Intake_Condition'].astype(str) + '|' + dal['Reason'].fillna('').astype(str),
        'outcome_type': dal['Outcome_Type'],
        'stay_number': pd.to_numeric(dal['Activity_Sequence'], errors='coerce').fillna(1.0),
    })
    out['Dallas Animal Services (TX)'] = benchmark_shelter_cohort(
        'Dallas Animal Services (TX)', dal_std, 2020, 2021
    )
    return out


def main():
    t0 = time.time()
    report = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'app_modified': False,
        'holdout_touched': False,
        'experiment_a_petfinder_day0_extracted_features': run_experiment_a(),
        'experiment_b_protopopova_behavior_los': run_experiment_b(),
        'experiment_c_six_municipal_shelters_temporal_and_competing_risk': run_experiment_c(),
    }
    report['elapsed_seconds'] = round(time.time() - t0, 1)
    out_path = OUT / 'extracted_data_benchmarks.json'
    out_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'\nSaved full benchmark report -> {out_path} in {report["elapsed_seconds"]}s', flush=True)


if __name__ == '__main__':
    main()
