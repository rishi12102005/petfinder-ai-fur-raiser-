"""Compare a separate puppy review queue with automatic 50% flags on development scores."""
import json
import numpy as np
from audit_routes import DATA, development_rows, evaluate


def main():
    rows = development_rows()
    dest = DATA/'review/v2_student'
    puppy = ((rows.Type == 1) & (rows.Quantity == 1) & (rows.Age < 4)).to_numpy()
    kitten = ((rows.Type == 2) & (rows.Quantity == 1) & (rows.Age < 4)).to_numpy()
    y = (rows.AdoptionSpeed >= 3).to_numpy(int)
    report = {}
    with np.load(dest/'oof.npz') as f:
        np.testing.assert_array_equal(f['pet'], rows.PetID.to_numpy(str))
        scores = {k:f[k] for k in ['closer','student4','student8','standard','joint']}
    # All inputs to these two candidate blends fit the standard + 4-bit workflow.
    scores['puppy_mean'] = np.where(puppy,(scores['student4']+scores['standard'])/2,scores['student4'])
    scores['puppy_standard'] = np.where(puppy,scores['standard'],scores['student4'])
    for weight in (.25,.75):
        scores[f'standard_{weight}'] = np.where(puppy,
            weight*scores['standard']+(1-weight)*scores['student4'],scores['student4'])
    capacity = int((puppy & (scores['closer'] >= .5)).sum())
    for name,p in scores.items():
        order = np.flatnonzero(puppy)[np.argsort(-p[puppy],kind='stable')]
        hits = int(y[order[:capacity]].sum())
        result = dict(overall=evaluate(y,p), puppies=evaluate(y[puppy],p[puppy]),
                      kittens=evaluate(y[kitten],p[kitten]), capacity=capacity, hits=hits)
        result['review'] = {}
        for cutoff in (.50,.49,.48,.47,.46,.45):
            alerts = puppy & (p>=cutoff)
            baseline = puppy & (scores['closer']>=.5)
            tp = int(y[alerts].sum())
            result['review'][str(cutoff)] = dict(alerts=int(alerts.sum()),tp=tp,
                lost=int(y[baseline & ~alerts].sum()), gained=int(y[alerts & ~baseline].sum()),
                fp=int(alerts.sum())-tp,precision=tp/int(alerts.sum()),recall=tp/int(y[puppy].sum()))
        report[name]=result
        print(name,capacity,hits,result['review']['0.49'])
    (dest/'puppy_review.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
