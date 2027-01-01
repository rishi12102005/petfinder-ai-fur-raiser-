"""Local per-label error audit on rescuer-grouped development predictions."""
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from audit_routes import DATA, development_rows, routes


def main():
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    p = routes(rows)['closer']
    root = Path(__file__).resolve().parents[1]/'docs/breed_research'
    records = []
    for file in sorted(root.glob('*.json')):
        if file.stem not in ('dogs_a','dogs_b','cats'):
            continue
        species = 2 if file.stem=='cats' else 1
        for item in json.loads(file.read_bytes()):
            mask = (rows.Type==species) & (rows.Breed1==item['id'])
            t, z = y[mask],p[mask]
            records.append(dict(species=species,name=item['name'],id=item['id'],primary=len(t),
                secondary=int(((rows.Type==species)&(rows.Breed2==item['id'])).sum()),
                rescuers=rows.loc[mask,'RescuerID'].nunique(),positives=int(t.sum()),
                missed=int(((z<.5)&(t==1)).sum()),false_alerts=int(((z>=.5)&(t==0)).sum()),
                observed=t.mean() if len(t) else None,predicted=z.mean() if len(t) else None,
                auc=roc_auc_score(t,z) if 0<t.sum()<len(t) else None,
                brier=brier_score_loss(t,z) if len(t) else None))
    table=pd.DataFrame(records)
    table.to_csv(DATA/'review/breed_errors.csv',index=False)
    print('labels, <30 primary, zero primary',len(table),(table.primary<30).sum(),(table.primary==0).sum())
    counts=rows.groupby(['Type','Breed1']).Breed1.transform('size')
    for m in (counts<30,(counts>=30)&(counts<200),counts>=200):
        print('n, auc, brier, misses',m.sum(),roc_auc_score(y[m],p[m]),brier_score_loss(y[m],p[m]),
              ((y[m]==1)&(p[m]<.5)).sum())
    print(table.nlargest(6,'missed')[['name','primary','positives','missed','false_alerts']])


if __name__ == '__main__':
    main()
