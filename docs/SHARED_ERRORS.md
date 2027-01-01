# Shared errors and next model decision

The five saved development predictions are profile, advanced photo, guarded, V3 combined and V4. The audit aligned PetID arrays against the same 12,760 rescuer-grouped development rows. At the 0.5 threshold, 3,084 listings were wrong for every model, including 2,055 in categories 2 and 3. Even choosing a correct answer whenever any one model was right gives 9,676 / 12,760 or 75.83%. This bound applies only to choices among these fixed binary decisions. New features, continuous scores or other thresholds can produce different decisions.

| AdoptionSpeed | Listings | V4 mistakes | Mean V4 long-wait probability |
|---|---:|---:|---:|
| 0 | 355 | 104 | .398 |
| 1 | 2,617 | 589 | .381 |
| 2 | 3,430 | 1,260 | .451 |
| 3 | 2,781 | 1,437 | .500 |
| 4 | 3,577 | 764 | .635 |

Category 3 alone contributes 1,437 false negatives. The score distribution near the cutoff needs investigation, especially for single kittens. See DEC27_REVIEW.md for the conditional timing model, matched frozen encoders, threshold experiment and duplicate audit. The observed overlap supports weak discrimination near 30 days. It cannot establish whether exposure, listing edits, demand or recording errors explain any particular case.

1. Use the frozen cohort protocol in PROSPECTIVE.md. Audit listing history for the 3,084 shared errors if source records become available. Check dates, duplicate listings, withdrawals and missing outcome reports before changing labels.
2. Capture exposure, distinct visitors, verified inquiries and replies over seven days. Compare the recalibrated baseline and engagement model only among listings still active on day seven. Use a later publication cohort and separate rescuers. Evaluate specificity and long waits found at fixed review capacity alongside recall.
3. For publication-time prediction, obtain time-stamped regional demand and comparable local supply computed exclusively from earlier records. Evaluate these additions against V4 on the same prospective cases before another architecture search. Measure calibration and errors by subgroup, model download size and inference latency. Distill only a candidate that improves the intended outcome.
4. Preserve the existing release until new evidence supports a replacement. The browser artwork and adoption predictors have separate inputs. A change in fur or anatomy cannot change predicted adoption outcomes.
