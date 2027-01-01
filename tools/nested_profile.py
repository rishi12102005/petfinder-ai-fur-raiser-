"""Nested rescuer-group screen of compact tabular alternatives on development data."""
import json
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from evaluate_risk_ensemble import (build_base_features, common_breeds, CATEGORICAL_COLS,
                                   LGB_PARAMS, add_interaction_features)
from screen_calibration import evaluate
from verify_run import development_rows, DATA


def fit(df, y, tr, va, recipe):
    train, valid = df.iloc[tr], df.iloc[va]
    breeds = common_breeds(train)
    def features(rows):
        x = build_base_features(rows, breeds)
        if recipe in ('age', 'gallery', 'specialist'):
            x['young_segment'] = (rows.Type * 2 + (rows.Quantity > 1)).where(rows.Age < 4, 0)
            for key in ('Age', 'Fee', 'PhotoAmt', 'Quantity', 'Vaccinated'):
                x['young_cat_'+key] = rows[key].where((rows.Age < 4) & (rows.Type == 2), -1)
            if recipe == 'gallery':
                for col in ('aspect_mean', 'aspect_range', 'pixels_mean'):
                    x[col] = rows[col]
            return x
        if recipe == 'compact':
            return x
        x = add_interaction_features(x, rows)
        x['no_story'] = (x.desc_len == 0).astype(int)
        x['unknown_health'] = (x.Health == 0).astype(int)
        x['photo_gap'] = (x.PhotoAmt == 0) * np.log1p(x.desc_len)
        return x
    params = dict(LGB_PARAMS, n_jobs=1, random_state=1224)
    if recipe == 'regularized':
        params.update(num_leaves=8, reg_lambda=12, min_child_samples=100)
    model = LGBMClassifier(**params)
    weights = np.where(train.Age < 4, 3., 1.) if recipe == "specialist" else None
    model.fit(features(train), y[tr], sample_weight=weights, categorical_feature=CATEGORICAL_COLS)
    return model.predict_proba(features(valid))[:, 1]


def main():
    df = development_rows()
    y = (df.AdoptionSpeed >= 3).to_numpy(int)
    groups = df.RescuerID.to_numpy()
    out = np.full(len(y), np.nan)
    choices = []
    for tr, va in GroupKFold(5).split(df, y, groups):
        assert not set(groups[tr]).intersection(groups[va])
        scores = {}
        for recipe in ('compact', 'interactions', 'regularized'):
            pred = np.full(len(tr), np.nan)
            for a, b in GroupKFold(3).split(tr, y[tr], groups[tr]):
                pred[b] = fit(df, y, tr[a], tr[b], recipe)
            scores[recipe] = roc_auc_score(y[tr], pred)
        best = max(scores, key=scores.get)
        choices.append(dict(selected=best, inner_auc=scores))
        out[va] = fit(df, y, tr, va, best)
    with np.load(DATA/'review/student_run/risk_oof.npz') as ref:
        baseline = ref['LightGBM']
        shipped = ref['LightGBM + Text Blend']
    # Paired resampling keeps every rescuer's listings together.
    rng = np.random.default_rng(1224)
    ids, index = np.unique(groups, return_inverse=True)
    gaps = []
    for _ in range(1000):
        w = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))[index]
        gaps.append(roc_auc_score(y,out,sample_weight=w)-roc_auc_score(y,shipped,sample_weight=w))
    report = dict(folds=choices, tabular=evaluate(y,baseline), deployed=evaluate(y,shipped),
                  nested=evaluate(y,out), auc_delta_ci=np.quantile(gaps,[.025,.975]).tolist())
    dest = DATA/'review/nested_profile_1224'
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/'predictions.npz', nested=out)
    (dest/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False), encoding='utf8')
    print(report['nested'],report['auc_delta_ci'])


if __name__ == '__main__':
    main()
