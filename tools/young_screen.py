"""Fixed candidates on grouped development folds. No test or holdout tuning."""
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from nested_profile import fit
from audit_routes import development_rows, DATA, routes


def gallery(row):
    sizes = []
    for i in range(1, min(int(row.PhotoAmt), 3)+1):
        path = DATA/'petfinder-adoption-prediction/train_images'/f'{row.PetID}-{i}.jpg'
        with Image.open(path) as image:
            sizes.append(image.size)
    if not sizes:
        return [np.nan]*3
    w, h = np.array(sizes).T
    return [np.mean(w/h), np.ptp(w/h), np.mean(w*h)]


def main():
    df = development_rows()
    scores = routes(df)
    df[['aspect_mean','aspect_range','pixels_mean']] = np.array([gallery(r) for r in df.itertuples()])
    y = (df.AdoptionSpeed >= 3).to_numpy(int)
    groups = df.RescuerID.to_numpy()
    for recipe in ('compact','age','specialist','gallery'):
        pred = np.full(len(df), np.nan)
        for tr, va in GroupKFold(5).split(df, y, groups):
            assert not set(groups[tr]).intersection(groups[va])
            pred[va] = fit(df, y, tr, va, recipe)
        scores[recipe] = pred
    young = df.Age < 4
    print('group model auc AP Brier recall_at_20pct_review observed_by_score_quintile_minus_prediction')
    for label, mask in [('all',df.Age.notna()), ('young',young),
                        ('kittens',young & (df.Type==2) & (df.Quantity==1)),
                        ('puppies',young & (df.Type==1) & (df.Quantity==1))]:
        for name, pred in scores.items():
            t, p = y[mask], pred[mask]
            bins = np.array_split(np.argsort(-p, kind='stable'), 5)
            print(label, name, *[round(x,5) for x in (roc_auc_score(t,p),
                  average_precision_score(t,p), brier_score_loss(t,p),
                  t[bins[0]].sum()/t.sum(), *[(t[b]-p[b]).mean() for b in bins])])


if __name__ == '__main__':
    main()
