# ALL123 evaluation and improvement priorities

**Decision — keep ALL123 as an offline candidate.** The strongest engineering result is the smaller auxiliary payload. The popularity gains are modest. The adoption export is incomplete. No production files or trained weights were changed.

## Verification scope

All 24 manifest entries matched their recorded lengths and SHA-256 digests. The four chunks reproduce the standalone 97,983,685-byte graph. The two auxiliary binaries total 577,018 bytes (563.5 KiB). The reported 9.43× reduction applies to those two heads alone. Validate licensing separately from file integrity.

Run `python -m tools.audit_all123` for the saved feature and probability checks and `python -m tools.audit_all123 --graph` for a seeded 32-image CPU ONNX check. Private outputs are data/review/all123_ethical_push/audit_replay.json and graph_check.json. On those 32 cached inputs the mean absolute score difference between INT8 and saved features was 0.206 for one view and 0.209 for two views. Maximum differences were 0.528 and 0.503. Full browser decoding, device latency and the 1,466-image INT8 score remain unverified. A matching hash does not establish an accuracy result.

## Pawpularity

Replayed the JSON heads against saved features for 1,466 original test labels.

| Prediction | RMSE | MAE | R² | Spearman |
|---|---:|---:|---:|---:|
| ALL4 single view, reported | 17.1934 | 12.5575 | .3261 | .5263 |
| ALL123 single view | 17.0804 | 12.4625 | .3349 | .5323 |
| ALL123 original plus flip | 17.0545 | 12.4179 | .3370 | .5356 |
| Distribution expectation | 17.3593 | 12.3789 | .3130 | .5352 |

Single-view RMSE improved 0.1130 points, about 0.66% relative. A 2,000-draw paired image-group bootstrap for two views minus one gave a 95% interval of −0.0716 to +0.0177 RMSE. The extra pass is hard to justify by default. These are reused test images. A fresh cohort is needed before concluding general superiority to other backbones.

| Observed score | Count | Two-view mean prediction minus label | Squared error share |
|---|---:|---:|---:|
| Below 30 | 583 | +12.52 | 40.0% |
| 30–69 | 750 | −3.33 | 22.7% |
| 70 and above | 133 | −31.96 | 37.3% |

Both extremes dominate. Grouping by observed score is diagnostic only. Regression toward the mean alone does not prove miscalibration. Plot actuals by **predicted** decile before stretching predictions. The threshold heads rank high scores well but precision remains limited. At 70+ the AUC is .8901 and average precision .4463 on 133 positives. Exactly 100 gives .9231 and .2932 on 45 positives.

The distribution head uses only two correlated scores. Independent threshold regressions crossed on 142 images, with a maximum adjacent violation of .00332. Four images had higher predicted probability of 100 than of at least 70. Fit a shared ordinal distribution with ordered thresholds and a separate endpoint mass. Enforce probability consistency and validate reliability at each threshold. Simply sorting probabilities preserves their sum and cannot improve expectation RMSE. Compare a small residual model using the embedding, disagreement and native detail against the linear score with fully cross-fitted inputs. Validate the improvement on new duplicate-grouped images. The prior offline 16.8301 is an exploratory teacher reference. No evidence supports near-zero photo-only RMSE.

## Adoption

| Variant | AUC | Brier | ECE | Accuracy |
|---|---:|---:|---:|---:|
| ALL4 | .72363 | .21222 | .01199 | 66.44% |
| ALL123 Platt3 | .72553 | .21156 | .00880 | 66.70% |
| ALL123 PCHIP, selected | .72440 | .21188 | .00636 | 66.69% |
| Earlier V9 gallery | .73128 | .20966 | .01202 | 67.40% |

The saved selected predictions reproduced PCHIP AUC, Brier and accuracy given the existing row order. Precision was 67.29%, recall 64.52% and F1 65.87%. The Platt3 figures are from the archived report. Its 84.34% accuracy describes 13.26% of listings. Selected PCHIP reached 83.95% on 1,221 of 12,760 listings (9.57%). At the actual configured 25/75 thresholds, it covered 2,882 listings with 80.64% accuracy.

1. **Fix the export before evaluating the website.** The saved joint head covers pooled photos. The first-photo joint classifier and independent pooled visual classifier are missing from the pack. The first carries meta-weight .322433. The pooled visual logit is used directly in 101 tree splits and indirectly in 177 interaction splits. The tiny tree error checks precomputed features only. Export both missing estimators, no-image behavior, feature transformations and raw-input browser fixtures.
2. **Repair calibration and evaluation.** The exporter clips spline inputs to the endpoint knots, pinning the final output range to .206324–.850159. A ≤.20 low-risk decision is unreachable, although the fold-specific predictions include 193 such cases. Choose operating points on independent calibration data with explicit coverage and false-alert budgets. Compare Platt3 ranking and PCHIP decisions at equal coverage. Use Brier, log loss, reliability curves and calibration slope alongside ECE.
3. **Rebuild the nested evaluation.** Later stages consume globally generated out-of-fold features, allowing indirect influence across folds. The no-photo visual fallback also starts from the full-label mean. Generate every supervised input inside the outer training split, estimate missing-photo defaults there, and select calibration inside that split. Reserve separate rescuers and duplicate groups for confirmation. Evaluate kittens and puppies separately. Reported Platt3 recall is 215/809 for single kittens and 755/1,378 for single puppies.
4. **Rebuild shelter trees separately.** The shelter JSON is byte-identical to ALL4. The [previous audit](ALL4_AUDIT_DEC30.md) found all 15 categorical columns inactive. Fix category mapping and label maturity, then evaluate active animals at matched time points. US shelter results cannot establish Malaysian adoption accuracy.

## Photo quality and coaching

Decoded both FP16 layouts. PetOptics reproduced 6.1632 RMSE, 4.6833 MAE, .8926 R² and .9445 Spearman. The 1,304 targets are calculated degradation scores. Verify with independent human ratings and real defects before describing perceived quality.

| Tip | AP | Precision | Recall |
|---|---:|---:|---:|
| Eyes | .8519 | .8423 | .6636 |
| Face | .7883 | .8247 | .5161 |
| Near | .8916 | .8039 | .7847 |
| Collage | .9724 | .8415 | .9200 |
| Occlusion | .8924 | .7971 | .9205 |
| Info | .9682 | .8269 | .9663 |
| Blur | .7005 | .8750 | .2333 |

Mean AP, precision and recall were .8665, .8302 and .7149. All three declined slightly versus ALL4. Blur still misses about three quarters of cases despite better AP. Prioritize pet-region sharpness, realistic motion blur and sharp-subject/blurred-background negatives. Review face visibility on side profiles, dark fur and litters. Calibrate occlusion separately because precision slipped below .80. Measure recall at fixed precision on fresh images and compare the FP16 head with its own full-precision equivalent before attributing any change to compression.
