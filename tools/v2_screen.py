"""Nested development experiment for joint visual features and conditional adoption times."""
import json
import warnings
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from audit_routes import routes, development_rows, evaluate
from ceiling_test import OUT, base_scores, text_vectors, LGBMClassifier, LGB_PARAMS
from evaluate_risk_ensemble import build_base_features, common_breeds, CATEGORICAL_COLS


def timing(rows, tr, va):
    speed = rows.AdoptionSpeed.to_numpy()
    train, valid = rows.iloc[tr], rows.iloc[va]
    breed = common_breeds(train)
    a, b = build_base_features(train, breed), build_base_features(valid, breed)
    survival = np.ones(len(va))
    for band in range(4):
        at_risk = speed[tr] >= band
        params = dict(LGB_PARAMS, num_leaves=8, n_estimators=140, n_jobs=3, random_state=42)
        model = LGBMClassifier(**params)
        model.fit(a.iloc[at_risk], (speed[tr][at_risk] > band).astype(int),
                  categorical_feature=CATEGORICAL_COLS)
        survival *= model.predict_proba(b)[:, 1]
        if band == 2:
            month = survival.copy()
    assert np.all(survival <= month)
    return np.column_stack([month, survival])


def main(distill=False, confirm=False, first=False, isolate=False):
    warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    owners, groups = np.unique(rows.RescuerID, return_inverse=True)
    has = rows.PhotoAmt.to_numpy() > 0
    predictions = routes(rows)
    dest = OUT.parent / ('v2_confirm' if confirm else 'v2_student' if distill else 'v2')
    splits = list(GroupKFold(5).split(rows,y,groups))
    if confirm:
        with np.load(OUT.parent/'confirm/splits.npz') as saved:
            np.testing.assert_array_equal(saved['pet_id'].astype(str), rows.PetID.to_numpy(str))
            fold_ids = saved['adopt_fold']
            predictions = dict(profile=saved['profile'])
        splits = [(np.flatnonzero(fold_ids!=i),np.flatnonzero(fold_ids==i)) for i in range(5)]
        from screen_encoders import join
        predictions['closer'] = join(np.load(OUT.parent/'encoders/pe_browser.npy'), rows,y,
                                     logit(predictions['profile']),splits)
    if first and not isolate:
        from confirm_splits import notebook_basics
        _, nb = notebook_basics()
        nb['LGB_PARAMS']['n_jobs'] = 3
        dest = dest.with_name(dest.name+'_first')
    if isolate:
        dest = dest.with_name(dest.name+'_first_only')
    dest.mkdir(exist_ok=True)
    with np.load(OUT/('image_features_first.npz' if first else 'image_features.npz')) as images:
        np.testing.assert_array_equal(images['pet'], rows.PetID.to_numpy(str))
        vectors = dict(text=text_vectors(rows), dino=images['dino'], siglip=images['siglip'])

    def fit(tr, va):
        assert not np.intersect1d(groups[tr], groups[va]).size
        base = base_scores(rows, y, vectors, tr, va)
        if first and not isolate:
            base[:,0] = nb['fit_blend'](rows.iloc[tr],y[tr],42)(rows.iloc[va])
        return np.column_stack([base, logit(np.clip(timing(rows,tr,va),1e-6,1-1e-6))])

    for name in ('timing','fusion','joint'):
        predictions[name] = np.full(len(y), np.nan)
    if distill:
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        enc = OUT.parent/'encoders'
        small, = (enc/'int4_block128').rglob('pe_browser.npy')
        students = {name: np.load(path, mmap_mode='r') for name,path in
                    [('student4',small),('student8',enc/'pe_browser.npy')]}
        for name, features in students.items():
            np.testing.assert_array_equal(np.any(features != 0,axis=1),has)
            predictions[name] = predictions['profile'].copy()
        if confirm:
            predictions['hybrid4'] = predictions['profile'].copy()
    for fold, (tr, va) in enumerate(splits):
        inner = np.full((len(tr),6), np.nan)
        for a,b in GroupKFold(4).split(tr,y[tr],groups[tr]):
            inner[b] = fit(tr[a],tr[b])
        outer = fit(tr,va)
        predictions['timing'][va] = expit(outer[:,4])
        for label, width in [('fusion',4),('joint',6)]:
            blend = LogisticRegression(max_iter=1000).fit(inner[:,:width],y[tr])
            p = blend.predict_proba(outer[:,:width])[:,1]
            predictions[label][va] = np.where(has[va],p,predictions['profile'][va])
        if distill:
            # Only inner predictions teach the student. Outer labels stay unseen.
            active = has[tr]
            target = blend.decision_function(inner[active])
            profile = inner[active,0]
            for name, features in students.items():
                scaler = StandardScaler()
                x = scaler.fit_transform(features[tr[active]])
                # Preserve the profile term under ridge regularization.
                model = Ridge(alpha=1500).fit(np.column_stack([profile*30,x]),target)
                test = va[has[va]]
                design = np.column_stack([outer[has[va],0]*30,scaler.transform(features[test])])
                predictions[name][test] = expit(model.predict(design))
                if confirm and name=='student4':
                    # Use the deployment profile and retain some direct label supervision.
                    mixed = .75*target + .25*(4*y[tr[active]]-2)
                    model.fit(np.column_stack([profile*30,x]),mixed)
                    design[:,0] = 30*logit(predictions['profile'][test])
                    predictions['hybrid4'][test] = expit(model.predict(design))
        print('Completed fold',fold+1,flush=True)
    assert all(np.isfinite(p).all() for p in predictions.values())
    np.savez_compressed(dest/'oof.npz', pet=rows.PetID.to_numpy(str), **predictions)
    young = rows.Age < 4
    groups_to_check = dict(all=rows.Age.notna(), young=young,
        kittens=young & (rows.Quantity==1) & (rows.Type==2),
        puppies=young & (rows.Quantity==1) & (rows.Type==1),
        boundary=rows.AdoptionSpeed.isin([2,3]))
    report = {}
    for name, mask in groups_to_check.items():
        report[name] = {}
        for model, p in predictions.items():
            target, scores = y[mask], p[mask]
            stats = evaluate(target,scores)
            top = np.argsort(-scores,kind='stable')[:round(len(scores)*.2)]
            stats.update(ap=average_precision_score(target,scores),
                         recall_at_20=target[top].sum()/target.sum())
            report[name][model] = stats
    rng = np.random.default_rng(1224)
    deltas = []
    candidates = ['fusion','joint'] + (list(students) if distill else [])
    if confirm:
        candidates.append('hybrid4')
    for _ in range(1000):
        w = np.bincount(rng.integers(len(owners),size=len(owners)),minlength=len(owners))[groups]
        ref = roc_auc_score(y,predictions['closer'],sample_weight=w)
        deltas.append([roc_auc_score(y,predictions[k],sample_weight=w)-ref for k in candidates])
    report['auc_delta_vs_closer_99'] = dict(zip(candidates,np.quantile(deltas,[.005,.995],axis=0).T.tolist()))
    (dest/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['auc_delta_vs_closer_99'])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--distill',action='store_true')
    parser.add_argument('--confirm',action='store_true')
    parser.add_argument('--first',action='store_true')
    parser.add_argument('--first-only',action='store_true',
                        help='Change only the photo count, keeping the original profile recipe')
    args = parser.parse_args()
    with threadpool_limits(limits=1,user_api='blas'):
        main(args.distill or args.confirm or args.first or args.first_only,
             args.confirm,args.first or args.first_only,args.first_only)
