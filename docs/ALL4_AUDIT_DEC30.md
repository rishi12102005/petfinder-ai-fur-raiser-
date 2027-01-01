# ALL-4 archive diagnosis | December 30

**Keep the archive as a reference. Do not deploy it unchanged.** The largest verified improvement came from restoring missing US shelter inputs. Malaysian adoption, popularity, synthetic image fidelity and US shelter outcomes have different targets. Scores cannot be exchanged between them.

## What was verified

All 22 entries in BEST_MODEL_MANIFEST.json matched size and SHA-256, including the five offline reports. Only the manifest itself was outside its inventory. The manifest validates consistency with the local snapshot. It does not authenticate origin or establish licensing. The separate 378,335,403-byte checkpoint loaded in weights-only mode with 174 finite tensors containing 94,569,998 values. Its SHA-256 is `b9e25d5b4446bef63ba94cc71035aa38b1dea8003f6b6ae4c07049b15e8ac35e`. It has no corresponding archive digest. The cached branch in tools/all4_final_distill_and_archive.py assigns epoch 9 directly and the saved history is empty. Epoch selection and exact checkpoint-to-graph lineage cannot be independently established. Save validation history, preprocessing fingerprints, dependency versions and checkpoint hash alongside future exports. Invalidate ad_embs_p123.npz whenever the backbone, image IDs or preprocessing change.

The ONNX checker accepted the 1,623-node encoder. It takes one 224×224 RGB image and returns 768 features. The four chunks reconstruct the identical 97,983,685-byte graph. The encoder metadata in encoder/head.json and photo_model.json agrees on its digest. Serving all pack files except the duplicate standalone graph would total 106,141,828 bytes before transport compression. Serve one representation, cache by hash and load optional heads on demand. NOTICE.txt describes conversion and splitting but should also document fine-tuning and distillation. LICENSE.txt alone cannot establish every upstream data right.

## Priority 1 — repair the shelter model

The archive uses 32 inputs. All **15 categorical columns were zero across 418,950 records**. The code compared title-case categories with lowercase strings, combined sex/sterilization codes and underscored intake values. This removes species, sex, intake type and condition from the fitted trees. Correcting JavaScript alone cannot repair trained trees. The isolated experiment restored mappings, retained the combined categories as distinct indicators and refitted the same 85-tree architecture at each time point. One unused Public Assist column remains because the source has a combined code.

| Day | Active stays | Frozen day-zero AUC on these stays | Archived active AUC | Corrected active AUC | Corrected with 30-day training gap | Corrected accuracy with gap | Brier with gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 34,309 | .8590 | .8590 | .8701 | .8710 | 78.19% | .1404 |
| 3 | 23,930 | .8237 | .8238 | .8421 | .8393 | 73.52% | .1681 |
| 7 | 16,466 | .7797 | .7899 | .8032 | .8037 | 70.27% | .1811 |
| 14 | 10,694 | .7232 | .7385 | .7482 | .7462 | 71.46% | .1805 |

The original evaluation assigns known labels directly to resolved cases. By day 14 these represent 68.83% of stays, producing the reported .975 operational AUC. Among active animals the original day-14 model improves ranking over frozen scores by .0153 and accuracy by only .13 percentage points. The models use separate fixed-time trees with intake features. They do not incorporate observed inquiries or changing care status.

| Site | Test stays at intake | Archived day-zero AUC | Archived day-14 active AUC |
|---|---:|---:|---:|
| Austin | 11,022 | .8656 | .6705 |
| Dallas | 3,993 | .4864 | .6251 |
| Long Beach | 4,038 | .9100 | .8297 |
| Montgomery County | 4,576 | .8513 | .7135 |
| San Jose | 9,023 | .8913 | .7391 |
| Sonoma | 1,657 | .9177 | .8287 |

Dallas intake AUC rose to .7260 from .4864 with encoding alone, then .7288 with a maturity gap. Day-14 Dallas AUC rose to .8591 with the gap on 512 active stays. Its test window covers only January through March 2021. These are exploratory reruns on the same test windows. The original split includes 528 earlier intakes with stays of at most 30 days ending in or after their test year. Exclude immature labels. A per-site gap still permits newer data from other sites. Use a common rolling cutoff for a prospective claim, check right censoring and repeat animals, separate competing exits, and verify intake-time availability of altered status and name. Revalidate by site and season before shipping. Preserve an unknown category and fail training if a required feature block is constant.

## Priority 2 — make Malaysian adoption reproducible

The report gives .72363 ROC AUC, .71873 PR AUC, .21222 Brier, .01199 calibration error, 66.44% accuracy, 66.93% precision, 64.53% recall and 65.71% F1 on 12,760 listings. Top-fifth precision was 78.29%. Malay AUC was .7087. The reported single-kitten hit rate was 212/809 (26.2%) and puppy hit rate 712/1,378 (51.7%). Check age definitions before comparing earlier runs with different denominators.

| Confidence cutoffs | Coverage | Accuracy within covered cases |
|---|---:|---:|
| .20 / .80 | 12.7% | 83.71% |
| .25 / .75 (export default) | 24.0% | 80.47% |
| .30 / .70 | 37.1% | 77.12% |

The 250-tree adoption_risk_model.json uses 36 profile features. labels.json contains 21 breed entries, seven colors and 15 states. Verify unknown breed handling. The 120-tree adoption_fusion_browser_v2.json expects 82 inputs. Two independent image classifiers produce vis_p1_lg and vis_p13_lg in training. The pack contains a joint profile-plus-photo head but lacks those separate fitted classifiers. The trees split directly on these two scores 166 times and on their interactions another 192 times. The reported tree parity check supplies already-computed Python inputs for 500 rows. It cannot validate the browser pipeline. Export both classifiers, feature order, lexicons, normalization, multi-photo aggregation and no-photo defaults. Test raw-input parity for zero through three photos.

The fusion stage and calibration reuse globally generated out-of-fold scores. An outer validation label can influence other folds' training features. Rebuild every supervised component inside each outer training fold, then fit calibration on its inner predictions. Compare at equal coverage with V9, whose gallery development AUC was .73128. The offline ALL-4 master report gives .73121. Neither supports a major advantage. Prioritize verified exposure, early inquiries and outcome timestamps for a separate week-one forecast. Leave the locked cohort untouched until the pipeline is frozen.

## Priority 3 — Pawpularity

Replayed the actual INT8 graph and photo_model.json on the 1,466 cached RGB test inputs. **RMSE 17.1877, MAE 12.5694, Spearman .52634** versus pre-quantization 17.1934, 12.5575 and .5263. Gold INT8 scored 17.2472 on this cache. The reduction is 0.0595 points, roughly 0.35%. Quantization is not the main bottleneck. The offline distributional model achieved 16.8301 on the same reused evaluation set. The additional paw_nonlinear_head.json combines two views, 30 native features and 256 kernel centers. It reports 17.2187 RMSE and .5300 Spearman. Prefer the single-view score for RMSE and latency pending new validation.

| True popularity | Photos | Mean prediction minus truth | Share of squared error |
|---|---:|---:|---:|
| Below 30 | 583 | +12.73 | 40.0% |
| 30–69 | 750 | −3.31 | 23.0% |
| 70+ | 133 | −31.96 | 37.0% |

Both extremes pull toward the middle. These outcome-defined bins diagnose errors and cannot route predictions at inference. Test a calibrated distributional teacher using only training folds, distill probabilities across thresholds, and evaluate bias by predicted score, species and image quality. The prior compact attempt regressed. Reserve a new image-grouped test cohort. Without measured exposure, a photo cannot distinguish limited visibility from weak demand. Do not promise a double-digit reduction.

## Priority 4 — coaching and fidelity

The coaching_mlp_heads.json report uses two image views and native 3×3 features. Mean AP .8667, precision .8351, recall .7194. These are reported Python measurements. The current app does not load the new MLP or the other ALL-4-specific heads.

| Tip | AP | Precision | Recall |
|---|---:|---:|---:|
| Eyes | .8601 | .8493 | .7000 |
| Face | .7750 | .8500 | .4387 |
| Near | .8954 | .7860 | .8086 |
| Collage | .9746 | .8182 | .9600 |
| Occlusion | .9021 | .8102 | .9289 |
| Info | .9741 | .8190 | .9663 |
| Blur | .6853 | .9130 | .2333 |

Prioritize blur and face misses. Test subject crops, multiple sharpness scales, background-blur negatives and reviewed borderline labels. Near missed the .80 precision goal. Fit thresholds on separate calibration data with confidence bounds. The exporter copies MLP thresholds into linear tip entries and uses a separate blur calibrator. Never assume the two probability scales match. Verify which scorer and direction each threshold belongs to.

petoptics_head.json uses 768 encoder features and 12 optical measurements feeding 128 hidden units. RMSE 6.1997 and R² .8913 measure agreement on 1,304 examples with a constructed reference score derived from structural similarity, gradient and color fidelity under simulated degradation. This is neither human opinion nor popularity. The separate offline teacher reported 4.0763 RMSE on the proxy but real blur AP only .148. Validate against blinded human ratings and real camera defects before making quality claims.

## Reproduce

From the project root run `python -m tools.audit_all4`, `python -m tools.all4_shelter_ablation` and `python tools/verify_gold_int8.py --all4`. Results are in data/review/all4_breakthrough under paired_audit.json, encoding_audit.json and int8_replay.json plus private predictions. The archive and app were not replaced. The experiment does not save a replacement shelter model. The historical test windows and photos were reused. No fresh cohort, browser-side ALL-4 parity or independent retraining of every teacher was performed.
