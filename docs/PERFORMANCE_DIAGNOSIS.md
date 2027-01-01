# Performance diagnosis

## 30-day adoption

I recomputed metrics from saved out-of-fold probabilities using tools/canonical_metrics.py and independently joined the V9 and V7 fold IDs by PetID. The script aligns rows but its description overstates fold alignment. Every V9 fold spans all four V7 folds. V9 scores .7376 versus V7 .7357 on the 10,122 shared rows. Training populations and partitions differ, so the .0019 difference cannot establish the stronger architecture. V9 scores .7068 on the 2,638 omitted rows. The 100-day target answers a separate question.

Across all 12,760 development listings, the optional shipped photo route scores .7192 AUC, .6581 accuracy, .6430 recall and .0070 calibration error. Offline V9 scores .7313, .6740, .6560 and .0120 respectively. V9 makes 203 fewer errors but has higher calibration error. V9 gallery training and inference scores .7313 compared with .7274 for first-photo training and inference. More photos alone supplied a small gain.

| Population | Listings | Shipped optional AUC | V9 AUC | V9 errors |
|---|---:|---:|---:|---:|
| Speed 2 or 3 | 6,211 | .5792 | .5818 | 2,689 |
| Other speeds | 6,549 | .8325 | .8492 | 1,471 |
| No photos | 291 | .6477 | .6859 | 85 |
| One photo | 2,513 | .6977 | .7088 | 865 |
| Multiple photos | 9,956 | .7220 | .7346 | 3,210 |

The first two and last three rows are different partitions. At .50, 64.6% of V9 errors lie in the two bins around 30 days. Those bins are known only after the outcome. Performance there is weak even with gallery features. This is evidence of limited discrimination with current inputs. It does not establish an irreducible limit.

## Priority order

1. Freeze a common listing manifest, duplicate and rescuer groups, identical training pools and outer folds. Refit shipped and V9 routes on these folds, learn calibration inside training folds and retain fitted estimators, preprocessors and encoder versions. V6/V7 probability archives alone cannot serve new requests. Compare paired group intervals, accuracy, precision, recall, Brier, reliability and hits at fixed review capacity. Reserve a later cohort for confirmation.
2. Collect listing-time availability and local demand plus verified first-week exposure and inquiries with complete tracking and 30-day outcomes. Use docs/partner_pilot templates. Compare day-zero and day-seven predictions among the same still-active animals. Keep outcomes and post-cutoff actions out of features. These signals are unproven until tested on real records. Threshold changes affect recall and precision but cannot improve the underlying AUC.
3. For photo scoring, review the weak similarity links before freezing a new independent photo cohort. V6 quarantined 1,933 images around 96 exact overlaps. The 797-image evaluation and 2,644-image evaluation are different populations. Strict RMSE is 17.55 and the two calibration attempts worsened it. Collect position-controlled impressions and clicks for a separate photo experiment. Do not infer missing popularity scores from synthetic traffic.
4. Repair tools/sanjose_transfer.py before using the shelter benchmark. Default date inference parsed 18,641 of 61,311 intakes and 18,340 outcomes. Mixed parsing recovered 61,311 intakes and 60,984 outcomes. Audit the 327 missing outcome dates, resolve duplicate stays, restrict to dogs and cats, and define a 30-day endpoint with competing exits and censoring. The current label combines early adoptions and all non-adoptions as negatives. The training filter permits outcomes into the evaluation year. Require mature labels before the split, exclude post-intake features and fail on empty metrics. That benchmark measures another population.

No new model was trained in this diagnosis.
## Corrected evaluation

Run python -m tools.matched_gallery and python tools/canonical_metrics.py. The matched_outer_folds table checks listing IDs and fold assignments. Four fitted V9 models using cached embeddings are under data/review/matched_gallery. The older V9 scores in the historical tables use different folds.

| Model | AUC | Accuracy | Recall | Precision | Average precision | ECE |
|---|---:|---:|---:|---:|---:|---:|
| V6 | .73548 | .67398 | .65819 | .67729 | .72909 | .00646 |
| V7 | .73574 | .67427 | .65700 | .67815 | .72892 | .00686 |
| V9 | .73698 | .67694 | .66673 | .67832 | .72833 | .00783 |

These are development results on 10,122 rows. The small advantage on AUC does not establish superiority on independent data. The app routes have not been refitted on these partitions. Real engagement data remains missing.

Run python -m tools.sanjose_transfer for the separate shelter benchmark. All 61,311 intake dates parsed. Of the raw records, 327 lacked outcome dates. Among cats and dogs, 403 rows with ambiguous animal and intake keys and 307 further unknown or invalid outcomes were excluded. Each training stay reached day 30 before the evaluation year. Previously seen animals were removed from evaluation. The endpoint is recorded adoption by day 30 among resolved stays. Other exits count as negatives. Excluding unresolved stays can bias this estimate. This replaces the old late-adoption target.

| Year | Stays | AUC | Accuracy | Recall at .50 |
|---|---:|---:|---:|---:|
| 2023 | 9900 | .73656 | .78273 | .07459 |
| 2024 | 10356 | .83732 | .81421 | .20278 |
| 2025 | 10063 | .81688 | .78734 | .23755 |

The fixed threshold misses most adoptees. Evaluate review budgets on preceding years before operational use. No production promotion.
