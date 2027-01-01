"""Compare ranking across adoption-speed bands and within rescuers on development rows."""
from sklearn.metrics import roc_auc_score
from audit_routes import development_rows, routes


def main():
    rows = development_rows()
    rows['score'] = routes(rows)['closer']
    rows['long'] = (rows.AdoptionSpeed >= 3).astype(int)
    single = (rows.Age < 4) & (rows.Quantity == 1)
    for label, frame in [('all', rows), ('kittens', rows[single & (rows.Type == 2)]),
                         ('puppies', rows[single & (rows.Type == 1)])]:
        print(label, len(frame))
        print(frame.groupby('AdoptionSpeed').score.agg(
            ['size', 'mean', lambda s: (s >= .5).sum()]))
        for a, b in [(2, 3), (1, 4), (2, 4)]:
            part = frame[frame.AdoptionSpeed.isin([a, b])]
            print(a, b, roc_auc_score(part.long, part.score))
        # Mann-Whitney wins with half credit for ties, pooled across comparable pairs.
        group = frame.groupby('RescuerID')
        positives = group.long.transform('sum')
        negatives = group.long.transform('size') - positives
        wins = ((group.score.rank() - (positives + 1) / 2) * frame.long).sum()
        pairs = (negatives * frame.long).sum()
        print('same rescuer', pairs, wins / pairs if pairs else None)
        top = frame.nlargest(round(.2 * len(frame)), 'score')
        print('top fifth', len(top), top.long.sum(), top.long.mean(), top.long.sum()/frame.long.sum())


if __name__ == '__main__':
    main()
