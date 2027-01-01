# V4 offline decision

Keep the app unchanged. Run `python -m tools.v4_repairs` from the root and `python -m pytest tests/test_v4_repairs.py -q -p no:cacheprovider`. Private outputs are under `data/review/v4_repairs`. All 18 V3 manifest hashes matched. Three targeted tests passed.

## Coaching

On 2,644 previously evaluated photos the missing-face classifier recovered 57/151 positives at 57/66 precision versus 45/151 at 45/52 for V3. Recall gained 7.95 percentage points at the cost of two more false alerts and AP declining from .6854 to .6767. This is an operating-point tradeoff. Compare V3 at equal alert volume on new animals before replacement. Blur AP was .6937 and no threshold qualified, so coverage is zero and precision undefined. Thresholds use validation with at least 20 alerts and a one-sided Wilson lower bound of .80. Scanning thresholds and correlated images prevent treating that bound as a guarantee.

The saved not_Face.npz replay passed on INT8 test embeddings. Use ten times the unit embedding followed by standardized native features clipped to ±5, then logistic scoring. Validation used floating-point embeddings. Test actual browser parity before deployment. Two training-only queues contain 150 uncertain images each. Have two reviewers independently mark visibility and subject blur, resolve disagreements, and add representative random examples before retraining. These queues cannot measure population performance.

## Pawpularity

Frozen V3 groups and reservations remain intact. The blind queue contains 3,154 SigLIP-only links inside the two largest groups. Review duplicate and same-animal identity separately, keep uncertain links quarantined and version the graph before changing folds. No human adjudication has occurred.

Ridge on concatenated normalized SigLIP2 and PE-Core four-view features selected alpha 1 on validation and refit on train plus validation. Pooled RMSE changed from 15.6525 to 15.6439, equal-component RMSE from 18.1046 to 18.1028 and reserved RMSE from 17.3341 to 17.2938. The 2,000 paired component bootstrap interval for pooled change spans −0.304 to +0.221. Two huge groups make this unstable. The heavier offline encoders have no demonstrated advantage.

## Adoption

Four development folds only, 10,208 rows. Each rescuer stays in one fold. Fold zero remains excluded. The simplified control blends profile trees and logistic regression with first-photo features. Weighting reduces influence above 25 listings. Ranking uses up to 32 opposite-label pairs per training rescuer and contributes 15% of the logit.

| Model | AUC | Within rescuer | 100+ listings | Brier | F1 |
|---|---:|---:|---:|---:|---:|
| Saved V3 | .7355 | .7052 | .7212 | .2082 | .6663 |
| Control | .7240 | .6964 | .7074 | .2131 | .6578 |
| Weighted | .7236 | .6950 | .7090 | .2131 | .6581 |
| Ranking | .7266 | .7101 | .7245 | .2123 | .6594 |
| Both | .7264 | .7072 | .7222 | .2123 | .6613 |

Only 245 rows support the high-volume comparison. Try ranking inside the full V3 stack with nested recalibration and a later independent rescuer cohort. Keep kitten overrides disabled. Human photo ratings and rolling mature shelter comparisons remain outstanding. No new evidence on those tasks.

## Full-stack follow-up

Run `python -m tools.v4_nested_rank` and `python -c "from tools.v4_repairs import face_budget; print(face_budget())"`. Four targeted tests passed, including invariance of ranking features to outer-fold labels. Fold zero was excluded. The fourth calibration input uses same-rescuer pair differences on rich tabular and pooled photo features, fitted separately inside each outer training split and cross-fitted for its calibration rows. Browser export is blocked for this experimental input.

| Development metric | Saved V3 | Full stack plus ranking |
|---|---:|---:|
| AUC | .735481 | .735572 |
| Within-rescuer AUC | .70518 | .70953 |
| Accuracy | 67.36% | 67.44% |
| Precision | 67.90% | 67.93% |
| Recall | 65.41% | 65.63% |
| F1 | .66633 | .66760 |
| Brier | .208249 | .208211 |
| ECE | .00981 | .01123 |

Eight additional correct decisions across 10,208 development listings do not establish a generalizable improvement. Ranking helped more within rescuers than overall and calibration error increased. Retain the existing route. Require later rescuer data before promotion. For face coaching both systems detected 45/151 at 52 alerts on the same reused photos. The earlier recall difference disappears at matched alert volume. This comparison uses a fixed review budget, not a production cutoff.

## Corrected training and calibration

The earlier comparison used a profile combiner that scored its own training rows and reused first-stage predictions influenced by the inner calibration fold. The outer development folds were separate. The corrected pipeline cross-fits the combiner and rebuilds both stages excluding each calibration fold. Internal calibrator selection remains a tuning diagnostic. Only outer predictions count here.

Run `python -m tools.v4_nested_rank` for the corrected comparison in `data/review/v4_repairs/nested_rank_fixed.json`. Seven targeted tests passed with a writable workspace pytest base directory. The loader now validates unique identifiers, order, presence flags, shapes, finite values, missing-photo zeros and embedding norms. All 38,280 flags matched the image folder. Existing arrays lack identifiers, so their order relies on the archived listing index and flags. Those checks cannot detect swaps between animals with identical presence patterns. New caches include identifiers.

| Metric | Archived V3 | Corrected ranking |
|---|---:|---:|
| AUC | .735481 | .736663 |
| Within-rescuer AUC | .705180 | .708940 |
| Accuracy | .673589 | .676528 |
| Precision | .678980 | .679911 |
| Recall | .654149 | .662800 |
| F1 | .666333 | .671247 |
| Brier | .208249 | .207850 |
| ECE | .009809 | .005470 |

30 more correct decisions on 10,208 development rows. Paired connected-component bootstrap AUC delta interval +.00043 to +.00200 (95%, 1,000 draws, seed 15, fixed predictions). This excludes training variation and repeated development choices. No claim of independent confirmation. Fold zero stayed excluded. No browser export or deployment. The experiment evaluates adoption only.
