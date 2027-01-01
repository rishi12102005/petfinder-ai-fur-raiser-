"""Report what the app displays with and without a usable first photo."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from screen_calibration import evaluate
from verify_run import DATA, development_rows


def routes(rows):
    review = DATA / 'review'
    has = rows.PhotoAmt.to_numpy() > 0
    with np.load(review / 'student_run/photo_risk.npz') as small, np.load(review / 'encoders/photo_risk.npz') as large:
        profile = small['profile']
        np.testing.assert_array_equal(profile, large['profile'])
        return dict(profile=profile, standard=np.where(has, small['with_photo'], profile),
                    closer=np.where(has, large['with_photo'], profile))


def main():
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    groups = rows.RescuerID.to_numpy()
    scores = routes(rows)
    young = rows.Age < 4
    masks = {'All': np.ones(len(y),bool), 'Under four months': young, 'At least four months': ~young,
             'No photo':rows.PhotoAmt==0, 'Has photo':rows.PhotoAmt>0, 'Litter':rows.Quantity>1,
             'Injury or illness': rows.Health>1, 'Age 60+ months':rows.Age>=60}
    for species, name in [(1,'Dog'),(2,'Cat')]:
        masks[name] = rows.Type == species
        for count, size in [(rows.Quantity==1,'single'),(rows.Quantity>1,'litter')]:
            masks['Under four months '+name+' '+size] = young & masks[name] & count
    records = []
    for group, m in masks.items():
        for key, p in scores.items():
            z = p[m]
            stats = evaluate(y[m], z)
            stats.update(dict(zip(('tn','fp','fn','tp'),stats.pop('confusion'))))
            stats.update({f'precision_top_{k}':v for k,v in stats.pop('top_precision').items()})
            records.append(dict(group=group,model=key,rescuers=len(np.unique(groups[m])),
                                observed=y[m].mean(),predicted=z.mean(),**stats))
    dest = DATA/'review/route_audit'
    dest.mkdir(exist_ok=True)
    table = pd.DataFrame(records)
    table.to_csv(dest/'metrics.csv',index=False)
    rng = np.random.default_rng(1224)
    ids, idx = np.unique(groups,return_inverse=True)
    deltas = []
    for _ in range(1000):
        w = np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids))[idx]
        auc = [roc_auc_score(y,p,sample_weight=w) for p in scores.values()]
        deltas.append(np.diff(auc))
    interval = np.quantile(deltas,[.005,.995],axis=0).T.tolist()
    result = dict(standard_minus_profile=interval[0],closer_minus_standard=interval[1])
    (dest/'intervals.json').write_text(json.dumps(result,indent=2))
    print(table.loc[table.group=='All',['model','auc','accuracy','recall','precision','brier','ece','f1']])
    print(result)


if __name__ == '__main__':
    main()
