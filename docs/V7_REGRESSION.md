# Why V7 stalled

Run `python -m tools.v7_regression` using the two nested_rank_fixed.npz files. The older v7/oof.npz and metrics.json refer to a different 12,760-row experiment. The current comparison matches IDs and folds across 10,122 development listings. A positive is a wait beyond 30 days.

## Recall regression

At 0.50, true positives dropped from 3,314 to 3,308 while false positives dropped from 1,579 to 1,570. This gained three correct decisions but lost six long-wait cases. All six net lost detections were dogs. Fold 1 lost 15 and the other folds gained nine in total. Of 261 flips, 246 started within 0.05 of the cutoff. The average predicted risk remained 49.78% against 49.74% observed. The increase in binned calibration error from .00646 to .00686 does not indicate a large global bias.

The 2,527 rows where the compared breed or text feature values changed gained 24 true positives and seven false positives. The other 7,595 lost 30 true positives and avoided 16 false positives. Refitting changed the decision function across the population. This comparison cannot attribute the loss to any one feature. The paired AUC change interval of −.00104 to +.00149 includes zero.

## Ranking bottleneck

On the 4,664 speed-2 and speed-3 listings straddling 30 days, AUC moved from .58464 to .58480. On the other 5,458 it moved from .84328 to .84376. The boundary cases contribute 2,035 of 3,297 errors. These retrospective groups use outcomes and cannot route live predictions. Threshold changes can trade recall for false alerts but cannot improve ranking. Compare models at the same review budget using inner-fold cutoffs. Prioritize dated availability, local demand, exposure and inquiries on an independent cohort. Use post-listing engagement only for predictions made after it arrives.

## Photo bottleneck

On 797 strict photos, 61 actual scores of at least 70 contributed 32.0% of squared error. Their average prediction was 52.79 against 85.87 actual. This alone does not justify increasing high predictions. The 80 highest predictions averaged 62.41 against 55.85 actual, while the lowest 80 averaged 23.49 against 23.46. The fitted diagnostic slope was .875. Test shrinkage using validation data only and confirm on independent photos. Nine kernel settings selected the previous default. Exposure and rating variability remain hypotheses until measured.

No training or deployment changes were made during this diagnostic.
