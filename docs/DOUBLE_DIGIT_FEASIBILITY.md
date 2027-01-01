# Where a large improvement could come from

## Correct the comparison first

The previous Gold comparison overstated the evidence. The older 17.95 Pawpularity RMSE is a cross-validation score. Gold's 17.247 is an INT8 replay on 1,466 cached test images. They cannot establish a paired improvement. Score both exports on identical photos with identical preprocessing and report paired uncertainty. The test set has already influenced model comparisons. Reserve fresh data for confirmation.

V9 with the full gallery scored .73128 AUC and 67.40% accuracy. With a single image the retrained route scored .72737 and 67.26%. Gold's single-view report shows .72144 and 66.43% before quantization. Recheck identical IDs, image availability, fold membership, thresholds and actual exported inference before choosing a replacement. The public static app has its own baseline.

## What ten points would require

| Measure | Current reference | Absolute improvement target |
|---|---:|---:|
| Gallery ROC AUC | .73128 | .83128 |
| Average precision | .72525 | .82525 |
| Accuracy | 67.40% | 77.40% |
| Precision | 67.89% | 77.89% |
| Recall | 65.60% | 75.60% |
| Specificity | 69.18% | 79.18% |
| F1 | 66.73% | 76.73% |
| Gold INT8 photo RMSE | 17.247 | 7.247 |
| Gold INT8 photo MAE | 12.652 | 2.652 |
| Gold INT8 Spearman correlation | .521 | .621 |

On 12,760 adoption listings, ten accuracy points require 1,276 net corrections. Even an oracle global threshold recovers only 17. Of 4,160 errors, 2,689 occur in the two bins around day 30. Those bins are identifiable after the outcome only. Routing predictions by the true bin would invalidate evaluation.

Reducing Gold RMSE by ten requires eliminating about 82.3% of squared error. On the same 1,466 photos the offline teacher's 133 scores with true popularity of at least 70 account for 34.8% of squared error. It underpredicts them by 30.4 points on average. Even perfect predictions for those cases alone would leave teacher RMSE near 13.69. This diagnosis applies to the teacher. The exported model needs its own residual analysis.

## Priority order

1. Establish paired baselines on existing data. Save per-image errors privately, audit duplicates and verify scoring on the actual browser path. Use the same review volume and full listing coverage. Compare by species, age, language, missing photos, shelter and period. Report confusion counts and rescuer-grouped intervals. Avoid selecting more models on the same test results.
2. Audit the 200 blinded cases against authorized records. Verify listing start, actual availability, adoption dates, withdrawals, relistings and partial litter placements. Preserve unknown outcomes as unknown. Fit a time-to-event model with competing exits only when those observations exist.
3. At publication test location-specific supply, season, verified restrictions, promotion assignment and prior rescuer history available before prediction. Evaluate returning and unseen rescuers separately. For a separate day-seven model measure exposure, unique visitors, verified inquiries and response times. Compare only still-active listings at equal workload. Never count early adoptions as day-seven successes.
4. For popularity, test a distributional model with an upper-tail component and validation-only calibration. Measure error above and below 70 and overall. Obtain authorized exposure and placement logs if possible. A forecast using later traffic is a separate product from photo-only prediction. Keep the original target scale and do not infer genuine gains from rescaling or synthetic labels.
5. Evaluate the full ensemble before compressing it. Then benchmark quantization loss, download bytes, cold and warm latency, peak memory and failure rate on the same devices. Set separate lower-is-better targets. A 10% relative reduction in V9 calibration error means .01202 to .01082. A ten-percentage-point decrease is impossible. Model weights and hyperparameters are tuning choices, not measures to maximize.

No experiment so far establishes simultaneous double-digit gains. Prioritize matched evaluation and verified new signals over another architecture search. For competition use, check commercial-use rights and equal access before incorporating any new source. Do not query live PetFinder systems. No new training or deployment was performed for this assessment.
