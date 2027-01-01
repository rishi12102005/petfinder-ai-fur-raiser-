"""Descriptive review of saved development predictions. No model selection."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from audit_routes import development_rows, routes


def main():
    rows = development_rows()
    y = (rows.AdoptionSpeed >= 3).to_numpy()
    scores = routes(rows)
    young = (rows.Age < 4).to_numpy()
    kitten = young & (rows.Type == 2).to_numpy() & (rows.Quantity == 1).to_numpy()
    print('group route n positives mean_score auc avg_precision median_positive median_negative misses_at_half')
    for group, mask in [('kitten', kitten), ('other_young', young & ~kitten),
                        ('older', ~young), ('kitten_photo', kitten & (rows.PhotoAmt > 0))]:
        for name, p in scores.items():
            t, s = y[mask], p[mask]
            print(group, name, len(t), t.sum(), *[round(x, 4) for x in (
                s.mean(), roc_auc_score(t, s), average_precision_score(t, s),
                np.median(s[t]), np.median(s[~t]))], (t & (s < .5)).sum())
    print('kitten route cutoff tp fp fn precision recall')
    for name, p in scores.items():
        for cut in (.3, .4, .5, .65):
            flagged = kitten & (p >= cut)
            hits = (flagged & y).sum()
            total = (kitten & y).sum()
            print(name, cut, hits, flagged.sum()-hits, total-hits,
                  round(hits/flagged.sum(), 4), round(hits/total, 4))
    print('profile months group n positives mean_score observed')
    months = np.searchsorted([.39, .515, .63], scores['profile']) + 1
    for group, mask in [('kitten', kitten), ('other_young', young & ~kitten), ('older', ~young)]:
        for count in range(1, 5):
            m = mask & (months == count)
            if m.any():
                print(count, group, m.sum(), y[m].sum(), round(scores['profile'][m].mean(),4),
                      round(y[m].mean(),4))


if __name__ == '__main__':
    main()
