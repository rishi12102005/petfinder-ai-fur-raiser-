"""Rescuer-disjoint multimodal kernel challenger and decision-policy audit."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from threadpoolctl import threadpool_limits
from verify_run import development_rows
from evaluate_risk_ensemble import build_base_features, CATEGORICAL_COLS

ROOT = Path(__file__).resolve().parents[1] / "data/review"


def kernel(x, landmarks):
    x = np.asarray(x, dtype=np.float32)
    norms = (x*x).sum(axis=1)
    d = x @ x[landmarks].T
    d *= -2
    d += norms[:, None]
    d += norms[landmarks]
    scale = max(float(np.median(d[landmarks])), 1e-6)
    np.maximum(d, 0, out=d)
    return np.exp(d / -scale, out=d)


def metrics(y, p, cut=.5):
    tn, fp, fn, tp = confusion_matrix(y, p >= cut, labels=[0, 1]).ravel().tolist()
    return dict(n=len(y), auc=roc_auc_score(y, p), accuracy=(tp+tn)/len(y),
                precision=tp/max(tp+fp,1), recall=tp/(tp+fn), fp=fp, tp=tp,
                brier=np.mean((y-p)**2))


def main():
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    ids = rows.PetID.to_numpy(str)

    def load(file, names):
        with np.load(ROOT / file) as data:
            np.testing.assert_array_equal(data['pet'], ids)
            return [data[k] for k in names]

    profile, closer, joint = load('v2_student/oof.npz', ['profile','closer','joint'])
    text, = load('ceiling/text_features.npz', ['text'])
    images = load('ceiling/image_features.npz', ['dino','siglip'])
    pred = np.full(len(y), np.nan)
    groups, index = np.unique(rows.RescuerID, return_inverse=True)
    rng = np.random.default_rng(20261227)
    for tr, va in GroupKFold(5).split(rows,y,index):
        assert not np.intersect1d(index[tr],index[va]).size
        anchors = rng.choice(tr, 1024, replace=False)
        features = build_base_features(rows, rows.iloc[tr].Breed1.unique().tolist())
        cat = features[CATEGORICAL_COLS]
        enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(cat.iloc[tr])
        num = features.drop(columns=CATEGORICAL_COLS)
        numeric = StandardScaler().fit(num.iloc[tr]).transform(num).clip(-3,3)
        tab = kernel(np.column_stack([numeric, 2*enc.transform(cat)]), anchors)
        visual = sum(kernel(x, anchors) for x in images) / len(images)
        language = kernel(text, anchors)
        # Include agreement between nonlinear modality similarities.
        x = 2*tab + visual + language + tab*(visual + language)
        model = LogisticRegression(C=.045, max_iter=800).fit(x[tr], y[tr])
        pred[va] = model.predict_proba(x[va])[:,1]
    assert np.isfinite(pred).all()
    blend = .75*joint + .25*pred
    # Exploratory guard selected after observing puppy regression. Validate
    # independently before promotion. Preserve the no-photo fallback too.
    single_young = (rows.Age < 4) & (rows.Quantity == 1)
    puppies = (single_young & (rows.Type == 1)).to_numpy()
    fallback = puppies | (rows.PhotoAmt.to_numpy() == 0)
    guarded = np.where(fallback, closer, blend)
    np.testing.assert_array_equal(guarded[fallback], closer[fallback])
    models = dict(profile=profile, closer=closer, joint=joint, kernel=pred,
                  blend=blend, guarded=guarded)
    result = {}
    for name,p in models.items():
        confident = (p < .35) | (p >= .65)
        result[name] = dict(full=metrics(y,p), confident=metrics(y[confident],p[confident]),
                            deferred=metrics(y[~confident],p[~confident]))
    kittens = ((rows.Age < 4) & (rows.Quantity == 1) & (rows.Type == 2)).to_numpy()
    for name,p in models.items():
        for label,mask in [('kittens',kittens),('puppies', puppies),
                           ('boundary', rows.AdoptionSpeed.isin([2,3]).to_numpy()),
                           ('all',np.ones(len(y),bool))]:
            result[name][label] = {str(c):metrics(y[mask],p[mask],c) for c in (.4,.5,.65)}
    # Paired accuracy differences, with each rescuer sampled as a unit.
    for name,p in models.items():
        delta = ((p>=.5)==y).astype(int) - ((closer>=.5)==y).astype(int)
        totals = np.bincount(index, weights=delta)
        sizes = np.bincount(index)
        samples = []
        for _ in range(2000):
            draw = rng.integers(len(groups),size=len(groups))
            samples.append(totals[draw].sum()/sizes[draw].sum())
        result[name]['accuracy_gain_vs_closer_99'] = np.quantile(samples,[.005,.995]).tolist()
    dest = ROOT / 'kernel_screen'
    dest.mkdir(exist_ok=True)
    (dest/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    np.savez_compressed(dest/'oof.npz',pet=ids,**models)
    for name,r in result.items():
        print(name, r['full'], r['accuracy_gain_vs_closer_99'])


if __name__ == '__main__':
    with threadpool_limits(limits=3):
        main()
