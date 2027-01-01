"""Compare profile models with identical text heads and held-out rescuers."""
import json
import numpy as np
from lightgbm import LGBMClassifier
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from evaluate_risk_ensemble import (LGB_PARAMS, CATEGORICAL_COLS, common_breeds,
    build_base_features, fit_text_logit, TEXT_ALPHA)
from verify_run import DATA, development_rows
from screen_calibration import evaluate


def style(rows, base):
    x = base.copy()
    story = rows.Description.fillna('').str.replace('\r\n', '\n', regex=False)
    length = story.str.len().clip(lower=1)
    for key, pattern in dict(capitals='[A-Z]', digits='[0-9]', breaks='\n',
                             emphasis='[!?]', cjk='[一-鿿]', spaces=r'\s').items():
        x[key] = story.str.count(pattern) / length
    x['word_length'] = length / base.desc_words.clip(lower=1)
    x['lexical_diversity'] = story.str.lower().str.split().map(lambda v: len(set(v))/max(1,len(v)))
    x['no_story'] = story.str.strip().eq('').astype(int)
    return x


def run():
    df = development_rows()
    y = (df.AdoptionSpeed >= 3).to_numpy(int)
    ids, groups = np.unique(df.RescuerID, return_inverse=True)
    candidates = {k: np.zeros(len(y)) for k in ('control', 'style', 'style_ensemble')}
    for fold, (tr, va) in enumerate(GroupKFold(5).split(df,y,groups)):
        train, valid = df.iloc[tr], df.iloc[va]
        breeds = common_breeds(train)
        a,b = (build_base_features(rows,breeds) for rows in (train,valid))
        _, text = fit_text_logit(train,valid,y[tr])
        def predict(x,z,seed):
            model = LGBMClassifier(**LGB_PARAMS,n_jobs=4,random_state=seed+fold)
            model.fit(x,y[tr],categorical_feature=CATEGORICAL_COLS)
            return model.predict(z,raw_score=True)
        control = predict(a,b,42)
        a,b = style(train,a),style(valid,b)
        added = [predict(a,b,k) for k in (42,224,917)]
        for name,score in [('control',control),('style',added[0]),
                           ('style_ensemble',np.mean([control,*added],axis=0))]:
            candidates[name][va] = expit(score+TEXT_ALPHA*text)
    with np.load(DATA/'review/student_run/risk_oof.npz') as saved:
        ref = saved['LightGBM + Text Blend']
    report = {k:evaluate(y,v) for k,v in dict(candidates,shipped=ref).items()}
    rng = np.random.default_rng(1224)
    deltas = {k:[] for k in candidates}
    for _ in range(1000):
        weights = np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids))[groups]
        base = roc_auc_score(y,ref,sample_weight=weights)
        for k,p in candidates.items():
            deltas[k].append(roc_auc_score(y,p,sample_weight=weights)-base)
    for k,v in deltas.items():
        report[k]['delta_interval'] = np.quantile(v,[.0125,.9875]).tolist()
    dest = DATA/'review/profile_language_screen'
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/'predictions.npz',**candidates)
    (dest/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print({k:(v['auc'],v['brier'],v.get('delta_interval')) for k,v in report.items()})


if __name__ == '__main__':
    with threadpool_limits(limits=1,user_api='blas'):
        run()
