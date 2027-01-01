# AI Fur-Raiser at c831fe2

## What was checked

Two filesystem passes covered 219,482 distinct paths and 30,828,975,537 bytes, including 214,946 under data. The second pass covered directories inaccessible to the first, and the first covered both pytest caches inaccessible to the second. All paths have SHA-256 checksums in current-inventory.csv. This is a moving workspace snapshot. A checksum establishes content identity. It cannot establish whether a picture is correctly labelled or a program is correct. Selected text types under 20 MB received structural inspection including Python parsing and JSON parsing. Archives and third-party libraries were not manually reviewed line by line. Five redirected reports parsed as UTF-16. Kaggle/review_2026-12-19/benchmark_results.json has trailing data at line 32. It is outside the release. All 148 tracked paths match dist-submission, including 38 app files. The untracked RESULTS.md is outside that export.

## Predictive performance

CURRENT-METRICS.csv contains 48 aggregate rows calculated from saved predictions on 12,760 listings grouped by 4,755 rescuers. The target is AdoptionSpeed ≥ 3. There are 6,358 positives. Classification uses an illustrative probability threshold of 0.50. Scores below use the original evaluation files. No retraining or fresh external validation took place.

| Measure | Profile | Standard photo | Optional PE-Core |
|---|---:|---:|---:|
| AUC | .69417 | .71143 | .71879 |
| Average precision | .68949 | .70332 | .71139 |
| Brier | .22124 | .21611 | .21377 |
| Log loss | .63273 | .62152 | .61621 |
| Ten-bin calibration error | .01106 | .00764 | .00766 |
| Accuracy | 64.37% | 65.60% | 65.80% |
| Precision | 65.20% | 66.02% | 66.12% |
| Recall | 61.14% | 63.79% | 64.31% |
| Specificity | 67.59% | 67.39% | 67.28% |
| F1 | .6310 | .6489 | .6520 |
| Matthews correlation | .2879 | .3120 | .3160 |
| False positives / negatives | 2,075 / 2,471 | 2,088 / 2,302 | 2,095 / 2,269 |

PE-Core corrected 588 standard-model errors and introduced 562. That is 26 additional correct classifications, including 33 fewer missed long waits and seven more false alarms. The saved 99% interval of +.0029 to +.0110 is for AUC, not accuracy. The second split reuses development listings. Repeated model selection and earlier holdout inspection limit generalization claims.

### Where failures concentrate

1. The two outcome categories immediately around the cutoff account for 2,730 of 4,364 errors (62.6%). In class 2 the mean probability was .455 and 1,322 of 3,430 cases crossed .50. In class 3 the mean was .504 and 1,408 of 2,781 fell below .50. The scores overlap substantially. 1,962 errors occurred within 0.10 of the decision threshold. Binned outcomes cannot distinguish exactly how many days apart those animals were.
2. Animals younger than four months account for 1,630 of 2,269 missed long waits (71.8%). Recall is 41.45%, despite a group average prediction of 40.64% against 41.20% observed. Profile-only recall is 36.71%. The low error in the average hides weak ranking within this group. Cats have 51.64% recall versus 73.2% for dogs. Groups overlap. Cross-tabulate age by species, quantity and rescuer before assigning a causal explanation.
3. No-photo handling differs between offline evaluation and the interface. tools/build_encoder_head.py sets the photo feature to zero but still applies the logistic combination to every row. app/src/main.js shows the profile alone when no shift exists. All 291 missing-photo listings changed probability in both saved photo runs. Observed prevalence is 71.13%, profile mean 66.29%, standard 61.62%, PE-Core 60.72%. Replacing predictions for PhotoAmt=0 with the original profile gives standard AUC .71176 and Brier .21597, PE-Core .71924 and .21358. This approximates the missing-photo route only. Optional opt-in, rejected images, browser failures and unusual-photo suppression still need end-to-end coverage measurements.
4. Photo ranking is separate from adoption risk. On 9,912 images popularity RMSE is 17.95, MAE 13.10, median absolute error 9.52, 90th percentile 30.15 and Spearman .450. Predictions compress toward central values. Slicing by actual extreme outcomes exaggerates apparent systematic bias. Check residuals by predicted score on independent images. Reported recall for hidden eyes and small subjects is only 55% and 59%. Face and blur remain disabled at .69 precision. A silent check cannot certify a good photo.

## Operational findings

The profile calculation is fast. Node measured .207 ms median and .468 ms p95 during concurrent audit work. A separate benchmark value of 98,967,256 initial bytes is wrong. tools/benchmark_runtime.mjs treats only vendor files and ONNX extensions as optional. The encoder is split into binary parts. The discrepancy equals the full 97,994,578-byte optional package. Use tools/verify_run.py for the byte table. Raw inventories are 972,324 + 20,989,990 + 97,994,578 bytes. All three together are 119,956,892 bytes. Estimated gzip totals are 275,506 + 9,431,707 + 89,567,103 bytes. Actual network transfer depends on hosting, caching and compression. At 5 Mbps the last download alone takes roughly 143–157 seconds under ideal conditions.

The current Chrome run measured 6.1 seconds for the closer check on localhost and maximum Python shift discrepancy .00242. The standard photo path had a 253 ms longest task at 6× CPU slowdown during concurrent work. Historical measurements in RESULTS.md show 2.6–2.9 seconds warm and 560–611 MB incremental peak memory. Three of four memory runs exceeded 600 MB. No physical phone result is available. In app/src/photo.js the runtime is fetched again for the second worker, parts are buffered and copied into the model, and the runtime allocates inference memory. The relative contribution of each allocation requires profiling.

The browser passed missing-part recovery and cancellation. A separate code risk remains before the worker starts. closerCheck awaits head.json without a timeout or abort signal. Cancel sets a flag and terminates a worker, so a stalled metadata fetch can leave the interface waiting. Use an AbortController spanning metadata and worker setup and a unique request token. Test a deliberately hanging metadata response and rapid retry. The cost page explicitly excludes the optional 98 MB. At 1,000 cold visits, 300 standard checks and 100 closer checks, raw assets total about 17.07 GB versus 7.27 GB without the closer check.

## Product impact and priorities

The app budgets and ranks sponsors using the profile score. A better photo score cannot change these decisions. Historical RM 1,500 pool replay directs 67.8% of net funds to long waits with risk ordering versus 54.8% shuffled, while fully funded plans fall from 4,015 to 3,001. Efficiency ordering covers 6,008 but meets only 2.5% of multi-pet need. These are policy tradeoffs. There are no observed donation conversions or real payouts.

1. Correct the fallback evaluation and size benchmark. Report actual coverage by route and remeasure cold and warm latency without competing workloads. Keep PE-Core opt-in.
2. Produce a clean notebook run that also builds the optional encoder. Fit clipping bounds and fusion inputs inside training folds. Evaluate a frozen candidate on genuinely independent rescuers. Include paired group uncertainty for recall, Brier and funded outcomes.
3. Prioritize young-pet errors. Compare an ordinal time model and an uncertainty review band with the same budget and a fixed false-alarm allowance. Previous threshold tuning traded precision and accuracy for recall. Recalibration alone cannot resolve weak separation.
4. Confirm resource limits on phones, run a consented usability pilot and refresh the video and screenshots. RESULTS.md flags unresolved portrait provenance. The writeup has 1,491 words and public links need completion. The current local tests do not establish public deployment or competition acceptance.

Python passed 27 tests. Node application logic and six trust tests passed. The real-model Chrome suite and aggregate verifier passed. The verifier checks stored artifacts and selected notebook outputs, not a complete training run. The local preview server remains stopped.
