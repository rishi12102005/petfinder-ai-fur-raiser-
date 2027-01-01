# ALL123 V3 recheck | December 30

**Keep V3 offline.** Run tools/recheck_all123_v3.py as a module from the root with `python -m tools.recheck_all123_v3`. All 18 manifest entries matched lengths and SHA-256 digests (102,463,816 bytes). The encoder chunks reproduced the private ONNX hash. I verified stored predictions against original labels, replayed the photo heads on saved INT8 embeddings and evaluated the exported shelter trees. No retraining, raw JPEG inference, browser timing or licensing audit was repeated.

## Malaysian adoption

| V6 Platt3 | Listings | AUC | Average precision | Accuracy | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Development | 10,208 | .73548 | .72949 | 67.36% | .20825 | .00981 |
| Confirmation | 2,552 | .69180 | .68990 | 63.40% | .22352 | .04562 |

Confirmation PCHIP gave .69180 AUC, 63.68% accuracy and .04727 ECE. The 20% fold was separated for this evaluation. All 2,552 IDs appeared in V2 development and the final V6 export refits on all 12,760. The confirmation score describes the 80%-trained model. V2 Platt out-of-fold AUC on those same IDs was .69748 with different training splits.

The two long-wait rates were 49.82% and 49.84%. Three rescuers supplied 1,005 confirmation listings (39.4%). Removing the largest rescuer changed AUC to .72252 and removing the three largest changed it to .73333. This sensitivity check indicates dependence on rescuer mix. Retain all listings and evaluate per-rescuer results on a new time period before promotion.

| Single animals up to four months | Threshold | Recall | False-positive rate | Precision |
|---|---:|---:|---:|---:|
| Kittens | .50 | 19.64% | 11.34% | 44.90% |
| Kittens | .41629 | 37.50% | 22.27% | 44.21% |
| Puppies | .50 | 39.90% | 26.58% | 55.78% |
| Puppies | .58266 | 28.95% | 14.72% | 62.30% |

The optional kitten threshold recovered 20 additional long waits and added 26 false alerts. It missed the 20% ceiling. The puppy threshold lost 45 detections and removed 58 false alerts. Keep both opt-in pending independent calibration.

## Pawpularity

Stored groups were disjoint across 5,768 training, 1,500 validation and 2,644 test images. All 854 reserved rows were in the test set.

| V3 single-view INT8 | RMSE | MAE | R² | Spearman |
|---|---:|---:|---:|---:|
| Entire test | 15.6525 | 11.3072 | .2016 | .4413 |
| Reserved 854 | 17.3341 | 12.6428 | .2342 | .4410 |
| Remaining 1,790 | 14.7830 | 10.6700 | .1681 | .4410 |

Comparing V2’s 17.0719 to V3’s 15.6525 mixes populations. On 376 shared test IDs V2 reached 14.1432 and V3 14.9078. V2's earlier group overlap and the small intersection limit that comparison. The saved equal-budget benchmark places PE-L at 15.595 and SigLIP2 at 15.705. The reported paired interval against SigLIP2 spans zero. Use the same group-clean split, teacher exposure and training budget for a definitive comparison.

## US shelter and coaching

| Day | Mature active stays | V2 AUC | V3 AUC | V3 ECE |
|---|---:|---:|---:|---:|
| 0 | 31,866 | .87567 | .87212 | .02907 |
| 3 | 22,759 | .84007 | .84339 | .02823 |
| 7 | 15,909 | .80245 | .79751 | .03405 |
| 14 | 10,568 | .74456 | .74246 | .03593 |

Only day 3 improved AUC over V2. These outcomes do not measure Malaysian adoption performance.

The archived coaching report gives .8346 mean AP, 74.5% precision and 60.7% recall. Blur has no default threshold, so it issues no default alerts and the report counts its precision as zero. Face recall is 29.8%. Review those failures before shipping. The reported FP16 PetOptics RMSE of 5.8535 is a synthetic fidelity result on 2,182 examples. Coaching and quality numbers are report readings. No production files were changed.
