"""Check the effect of fold membership and text vocabulary size. No exports or downloads."""
import os
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import nbformat
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.chdir(ROOT / 'notebooks')
    cells = nbformat.read('petfinder_fundraising_model.ipynb', as_version=4).cells
    code = [cell.source for cell in cells if cell.cell_type == 'code']
    ctx = {}
    for block in code[:3]:
        exec(block, ctx)
    exec(code[3].split('names = [')[0], ctx)
    params = dict(ctx['LGB_PARAMS'], n_jobs=3)
    df, y = ctx['adopt_df'], ctx['y_adopt']
    groups = ctx['groups']
    for seed in [None, 2026, 2027]:
        folds = ctx['GroupKFold'](n_splits=5, shuffle=seed is not None, random_state=seed)
        preds = np.zeros((3, len(df)))
        for k, (tr, va) in enumerate(folds.split(df, y, groups)):
            assert not set(groups[tr]).intersection(groups[va])
            a, b = df.iloc[tr], df.iloc[va]
            breeds = ctx['common_breeds'](a)
            xt, xv = [ctx['build_adoption_features'](x, breeds=breeds, text=False)[0] for x in (a, b)]
            model = ctx['lgb'].LGBMClassifier(**params, random_state=ctx['SEED'] + k)
            model.fit(xt, y[tr], categorical_feature=ctx['CATEGORICAL_COLS'])
            z = model.predict(xv, raw_score=True)
            desc_a, desc_b = [x.Description.fillna('').map(ctx['normalize_text']) for x in (a, b)]
            preds[0, va] = 1 / (1 + np.exp(-z))
            for j, limit in enumerate((2000, 5000)):
                vec = ctx['TfidfVectorizer']
                txt = ctx['make_pipeline'](ctx['FeatureUnion']([
                    ('w', vec(max_features=limit, ngram_range=(1, 2), sublinear_tf=True,
                              token_pattern=ctx['TOKEN_PATTERN'])),
                    ('c', vec(max_features=limit, analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True))
                ]), ctx['LogisticRegression'](C=0.5, max_iter=1000))
                txt.fit(desc_a, y[tr])
                preds[j+1, va] = 1 / (1 + np.exp(-(z + ctx['TEXT_ALPHA'] * txt.decision_function(desc_b))))
        for name, pred in zip(['trees', '2000', '5000'], preds):
            bins = np.minimum((pred * 10).astype(int), 9)
            ece = np.abs(np.bincount(bins, weights=y-pred)).sum() / len(pred)
            metrics = (ctx['roc_auc_score'](y, pred), ctx['brier_score_loss'](y, pred), ece,
                       y[np.argsort(-pred, kind='stable')[:len(pred)//10]].mean())
            print(seed, name, 'AUC Brier ECE Top10', *(round(float(x), 6) for x in metrics), flush=True)


if __name__ == '__main__':
    main()
