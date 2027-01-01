# ALL123 V2 independent recheck

**Keep V2 offline.** It repairs major export and probability defects. The evidence supports similar kitten and puppy ranking, with different costs at the chosen thresholds. It does not certify a 20% false-positive ceiling or an independent Malaysian performance gain.

## Reproduced from the local artifacts

Run `python -m tools.recheck_all123_v2`. This reads the archived files without regenerating the manifest. The 40 entries total 117,230,093 bytes (111.80 MiB or 117.23 MB). All sizes and SHA-256 digests matched for V2 and both earlier archives. The manifest itself is additional. The packaged JS matches tools/all123_v2_runtime.mjs. Manifest integrity cannot prove historical non-access, rights or deployment history. Do not publish the whole directory. It includes private per-listing predictions and benchmark embeddings.

The original labels match all 12,760 saved development IDs. No rescuer or recorded connected component spans outer folds. The V5 JSON includes the missing first, pooled and visual estimators. Both low and high ranges are reachable. The saved parity report covers 2,804 zero- or one-photo rows and 24 multiple-photo examples. It is not an exhaustive independent browser test.

| Adoption CV | ROC AUC | Average precision | Accuracy | Brier | ECE-10 | ≤.20 / ≥.80 |
|---|---:|---:|---:|---:|---:|---:|
| Platt3 | .72574 | .72020 | 66.71% | .21148 | .00575 | 604 / 901 |
| Anchored PCHIP | .72540 | .71971 | 66.69% | .21159 | .00536 | 376 / 934 |

The deployed-candidate setting is anchored PCHIP with alert boundaries .245 and .80. The subgroup thresholds below are diagnostic. The same fold 0 is reported separately and included in the overall CV. It is held out for its respective fit, not an additional independent test. The selection code compares calibrators on the very rows used to fit them. Outer evaluation is separate, but the internal selection can favor flexibility. Evaluate the selection rule on an additional grouped calibration split. Keep Platt3 as the simpler ranking baseline.

## Kitten and puppy threshold claims

The original subgroup routine takes the 80th percentile of the negatives in each evaluation group, then measures recall on those same rows. The resulting PCHIP FPRs are 20.048% and 20.050%. A target is not a guaranteed ceiling. I used three connected-component partitions **inside each already held-out fold**, choosing thresholds on two partitions and evaluating the third. The calibration examples and evaluated examples share neither groups nor training labels with their fold's predictor.

| PCHIP, single animals ≤4 months | True long waits found | False alerts | Recall | FPR | Precision |
|---|---:|---:|---:|---:|---:|
| Kittens at .50 | 208/809 | 155 | 25.71% | 9.30% | 57.30% |
| Kittens with cross-fitted threshold | 349/809 | 337 | 43.14% | 20.23% | 50.87% |
| Puppies at .50 | 763/1,378 | 505 | 55.37% | 31.84% | 60.17% |
| Puppies with cross-fitted threshold | 588/1,378 | 319 | 42.67% | 20.11% | 64.83% |

The kitten gain buys 141 additional detections for 182 additional false alerts. The puppy change saves 186 false alerts while losing 175 detections. Together this yields 34 fewer detections and four fewer false alerts. Apply these thresholds only if balancing subgroup FPR is the explicit objective. For a strict limit, select a conservative threshold from a one-sided uncertainty bound on separate calibration data and verify on a later cohort. The observed base rates alone do not establish the cause of the recall difference.

## Photos and generalization

Replaying the exported heads against 1,466 saved INT8 embeddings gave single-view RMSE 17.07194, MAE 12.40582 and Spearman .53373 versus two-view 17.06549, 12.38903 and .53626. Both ordinal variants had zero crossings. Single-view INT8 AUCs were .89669 for ≥70 and .91951 for 100. Retain single view by default. I did not repeat the full raw JPEG decode or device benchmark.

The wider grouping rule identifies 341 test images with training overlap and 351 with training-plus-validation overlap. These are similarity groups, not 341 proven identical images. The audit file records **1,140 calibration and 1,143 confirmation** images, correcting the quoted 1,143/1,143 split. The disjoint comparison refits heads on the smaller calibration cohort, so its 20.0943 RMSE cannot be attributed entirely to duplicate removal. SigLIP2's 19.5739 ranks better numerically but the paired interval includes zero. Rebuild the backbone and all heads after grouping, using equal training budgets and fresh groups for final testing.

## Shelters and coaching

Replaying the exported trees after the stated outcome and maturity exclusions reproduced the following results.

| Active day | Stays | AUC | Calibrated ECE |
|---|---:|---:|---:|
| 0 | 31,866 | .87567 | .02672 |
| 3 | 22,759 | .84007 | .05560 |
| 7 | 15,909 | .80245 | .03367 |
| 14 | 10,568 | .74456 | .04774 |

Day 3 ranks slightly below the frozen .8406. Recheck calibration by site and period, especially days 3 and 14. A site’s latest recorded event is a proxy for follow-up completeness. Excluding missing outcomes can bias estimates. US figures cannot validate Malaysian adoption.

The archived coaching report gives .8649 mean AP, .8571 precision and .6996 recall. Highest priorities are missed blur and face cases and dark-fur occlusion. Use adjudicated pet-specific labels before making claims about external transfer. Identical rounded classification metrics do not imply identical probability outputs. PetOptics RMSE rose .0002 after compression and remains a synthetic degradation measure. These coaching, licensing and external benchmark results were reviewed as reports, not independently re-trained or re-adjudicated. Test WASM and WebGPU on target devices before publishing.
