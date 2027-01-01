# Current state, December 31, 2026

Photo model replaced: frozen PE-Core-B16 (network `5e795ae08043…`, heads `31eac3f69cb5…`) with linear heads, run `data/review/pe_run`. RMSE 17.61, Spearman 0.476, profile plus photo AUC 0.719, 100-day 0.755 and 0.779 with a photo. The MobileNetV3 network, the separate closer check and `app/models/photo_model.onnx` are gone. Older sections below are history. Reproduce with `python tools/verify_run.py data/review/pe_run`. The demo video and screenshots in `submission/media/` still show the old app.

# Strict real refit

See docs/STRICT_REAL_REFIT.md. AUC .73703. Missing photos severely affect calibration. No promotion.

# Latest data eligibility audit

Read docs/REAL_DATA_GATE.md. 10,014 eligible adoption rows. Refit before comparing. Bloomington quarantined.

# Current state | December 30, 2026 (read this; older sections below are history)

* **Shipped:** 30-day risk ROC-AUC 0.694 profile, 0.712 small photo network, 0.719 optional closer check. New optional 100-day outlook (`app/models/slow/model.json`, fetched on request): 0.755, 0.771, 0.779. It never changes goals or sponsor order. Rules fixed in advance: `docs/SLOW_RISK.md`. The two targets are not comparable.
* **Not shipped:** verified rescuer history, 0.812 in a simulation with invented arrival order. False claims by 30% of rescuers drop it to 0.757.
* **No 10-point gain** on the same target was found by any valid route.
* **First load is 1,199,832 of 1,200,000 bytes.** Any further app code needs something removed first.
* **One table for comparisons:** `python tools/canonical_metrics.py`. `BEST_MODEL/` is private, split into `shipped/` and `research/`; the old copy is in `data/review/best_model_backup_2026-12-30`.
* **Clean data copy:** `python tools/build_clean_v2.py` writes `data/processed/clean_v2/`.
* **Lineage checked:** `data/processed/cleaned_v1` and `data/training_v2/real` match their recorded hashes; only outer whitespace differs from raw (`python tools/check_lineage.py`).
* **Running browser tests from an Administrator shell** needs `--do-not-de-elevate`, now in `tests/browser_check.mjs`.
* **The 100-day cells ran incrementally** (`python tools/run_slow_section.py`). The full notebook still needs a clean Kaggle run.
* **Before submitting:** licence question on ImageNet starting weights (`docs/RULES_VERIFIED.md`), Kaggle run, watch the re-rendered video, four public links. Internal cutoff February 21, 2027.

# Real data retrieval only

See docs/REAL_ENGAGEMENT_SEARCH.md. Two Kaggle archives inspected. No new linked event records. No simulation, outreach or training.

# V8 boundary experiment

See docs/V8_BOUNDARY.md. Reject specialist and photo calibration. Day-seven fallback is simulated only. No deployment.

# V7 regression diagnosis

See docs/V7_REGRESSION.md. Use nested_rank_fixed files only. Boundary AUC .5848. No deployment.

# V7 feature correction experiment

See docs/V7_DIAGNOSIS.md. Three net correct decisions gained, recall and calibration worsened. No promotion.

# V6 clean offline retraining

See docs/V6_DATA_AUDIT.md. Clean adoption AUC .73548. Strict Pawpularity RMSE 17.5515 on 797. No promotion. Keep the V6 quarantine and obtain independent timestamped engagement records.

# V5 offline diagnostics

See docs/V5_DIAGNOSIS.md. Kernel RMSE 15.5435. Reject ordinal blend. Nine targeted tests passed. No deployment.

# Corrected adoption training

See final section of docs/V4_REPAIRS.md. Seven tests passed. AUC .73666 and ECE .00547 on reused development folds. Require independent validation and browser parity before deployment.

# Full-stack ranking follow-up

See docs/V4_REPAIRS.md. Four tests passed. Ranking barely moved AUC and worsened ECE. Equal-budget face coaching tied. No deployment.

# V4 offline experiments

See docs/V4_REPAIRS.md for results and review queues. Run python -m tools.v4_repairs. No promotion. Human labels and independent validation remain pending.

# V3 root cause analysis

See [V3 diagnosis](docs/V3_ROOT_CAUSES.md). Two chained photo groups account for 69.5% of test images. Of 934 adoption errors, 730 come from the bins surrounding day 30, including 385 among the three largest rescuers. Run `python -m tools.v3_error_slices` for the breakdown. Keep V3 offline.

# ALL123 V3 recheck

See [V3 verification](docs/ALL123_V3_RECHECK.md). Keep V3 offline. The 18 archive entries passed integrity checks, but Malaysian confirmation AUC was .69180, kitten false-positive rate reached 22.27% with the optional threshold, and Pawpularity test populations changed.

# ALL123 V2 recheck

See [the independent V2 review](docs/ALL123_V2_RECHECK.md). Run `python -m tools.recheck_all123_v2` for the archive, prediction and threshold checks. The 40 entries verified. Keep V2 offline. Cross-fitted kitten and puppy false-positive rates exceeded 20% slightly, and the disjoint photo comparison used 1,140 calibration images and 1,143 confirmation images.

# ALL123 repaired candidate

Private build in data/review/all123_repaired. Run `python -m tools.all123_candidate` then `python -m tools.check_all123_runtime`. Use only models/ for runtime assets. Keep adoption_private.npz and development data private. No app or source archive replacement.

The candidate retrains profile and visual inputs, joint first-photo and pooled classifiers, fusion trees and Platt calibration with the same five rescuer-disjoint development folds. Each layer excludes its enclosing validation folds when generating training features. The image encoder is fixed and previously used unlabeled development photos. This is not independent prospective evidence. The no-photo path uses the profile score and a neutral visual logit. The portable V4 model replaces the incomplete V3 classifier file. Use all123_runtime.mjs with the V4 JSON, photo_model.json and up to three encoder vectors. The default decision band is 25/75. Platt replaces the endpoint-clipped PCHIP curve.

| Malaysian development result | Original PCHIP | Repaired |
|---|---:|---:|
| AUC | .72440 | .72657 |
| Accuracy | 66.69% | 67.00% |
| Precision | 67.29% | 67.48% |
| Recall | 64.52% | 65.19% |
| F1 | .65874 | .66315 |
| Brier | .21188 | .21119 |
| ECE | .00636 | .00702 |

The new 20/80 band covers 1,580 listings (593 low and 987 high), with 84.43% accuracy within that subset. Coverage differs from the old result. Earlier V9 gallery still leads at .73128 AUC and 67.40% accuracy. No promotion.

The runtime projects threshold probabilities including the dedicated 70 and 100 heads into descending order. The continuous score is independent and unchanged. Correct ordering does not imply better probability calibration or lower RMSE. The shelter builder restores coded variables and uses a 30-day label maturity gap at each site's cutoff. Active-only AUC is .8710, .8393, .8037 and .7462 at days 0, 3, 7 and 14. The site-specific chronology is not a shared calendar holdout. The shelter runtime expects active stays and precomputed intake and historical variables.

The parity check streams local profiles and cached embeddings to Node, checks probability consistency, and compares exported shelter trees against the Python runtime. The full shelter test also compares the trees with LightGBM. The Node check uses saved pooled vectors and precomputed features. Raw JPEG decoding, fresh-device ONNX execution and coaching heads are outside that parity check. SHA256.json covers the private model directory after verification.

# ALL123 evaluation

See [ALL123 diagnosis](docs/ALL123_AUDIT_DEC30.md) for the replay, missing classifiers, unreachable low-risk threshold, distribution checks and recommended experiments. All 24 archive entries matched. The cached two-view RMSE was 17.0545. The full INT8 result is unverified. No app or archive change.

# ALL-4 archive audit

See [the December 30 report](docs/ALL4_AUDIT_DEC30.md). All 22 manifest entries matched. INT8 Pawpularity replay scored 17.1877 RMSE. The isolated category fix raised pooled day-zero shelter AUC from .8590 to .8701 and Dallas from .4864 to .7260. Keep the existing deployment until the missing adoption classifiers, nested validation, shelter mappings and browser parity checks are resolved. The original archive remains unchanged.

# Distributional Pawpularity trial

Run `python -m tools.paw_distribution` and `python -m tools.paw_compact`. Results and fitted heads are private under data/review/paw_distribution. The offline head needs 29 prediction streams in the saved key order. It averages a regularized regression with the expected score from 19 threshold models. It is not a standalone image encoder. The 8,446 training rows use saved out-of-fold predictions. The 1,466 evaluation IDs have no student-run duplicate groups shared with training. Evaluation has been reused and is exploratory.

| Photo predictor | RMSE | MAE | Spearman | Average precision for scores ≥70 |
|---|---:|---:|---:|---:|
| Earlier student OOF on matched IDs, different training splits | 18.0469 | 13.3203 | .4568 | .3881 |
| Gold teacher | 16.9525 | 12.3742 | .5469 | .4608 |
| New offline head | 16.8301 | 12.3423 | .5470 | .4770 |
| Gold compact before quantization | 17.2367 | 12.6154 | .5202 | .4417 |
| New compact before quantization | 17.3246 | 12.6515 | .5194 | .4375 |

The offline RMSE difference has a conditional 1,000-draw paired group bootstrap interval of −0.2601 to −0.0011. This does not account for repeated selection or retraining. Mean underprediction on high scores remains 30.4 points. The compact approximation failed and was not promoted. No independent Malaysian record linkage was available.

The adoption replay matched all 12,760 IDs and folds. Using the saved first-photo embeddings and a logistic head with C=.5 produced .72148 AUC versus the original .72144, a small unresolved reproduction difference. Equal blending with first-photo V9 yielded .72919 AUC and 67.19% accuracy versus .72737 and 67.26% for first-photo V9. Gallery V9 still leads at .73128 and 67.40%. No deployment changes. Confirm on a fresh authorized cohort before claiming a general gain.

# Resumed verification and local release

Verified all 24 Gold manifest hashes. Run tools/verify_gold_scores.py to check original labels, split IDs and saved offline teacher predictions (RMSE 16.9525 on 1,466 images). Run tools/verify_gold_int8.py to replay the exported graph and JSON head on those cached RGB inputs. The actual INT8 result is RMSE 17.2472, MAE 12.6524 and Spearman .5210 versus the pre-quantization feature result of 17.2367 RMSE. The repeated test set is exploratory. Browser decoding and full INT8 adoption performance remain unverified. Gold's pre-quantization adoption report gives .72144 AUC and 66.43% accuracy. Gold was not promoted. No independent Malaysian engagement records were identified.

The static app passed verify_run.py on student_run, 68 Python tests, 18 Node tests and the real-input browser suite after hiding stale donor portraits during rebuilding. The local export contains 331 files. Previous export backed up under data/review/release_check_3ulfd8he/previous. No publication or submission. Resolve commercial licensing, align the public notebook and demo, then verify public links and final attachments as described in docs/KAGGLE_COMPLIANCE_DEC29.md.

# Earlier source preparation

Ran lightweight discovery only. No resource polling, scheduled jobs, model runs or installations. Run tools/source_readiness.py for inventory or add --catalog for discovery metadata. See data/review/source_readiness for 248,481 file entries, 242 sampled tabular headers, ten small ZIP indexes and 129 keyword flags. Eighteen pytest directories were inaccessible. This is metadata screening, not full content verification. The scanner excludes its output directory.

Saved 20 Kaggle and two Hugging Face catalog entries. GitHub search API was rate limited. Retrieved READMEs directly for [yennle](https://github.com/yennle/PetFinder.my-Adoption-Prediction), [hayashimasa](https://github.com/hayashimasa/Pet_Adoption) and [NickKaparinos](https://github.com/NickKaparinos/Kaggle-PetFinder.my-Pawpularity-Contest). These describe competition work. No independent Malaysian activity and placement linkage was verified. No new training dataset claimed.

After authorization, inspect remaining archives, structured files and flagged sources, validate keys and timestamps and check resource availability before heavy work. Keep real, synthetic and retrospective cohorts separate. Use tools/import_partner_csv.py, tools/prospective.py and tools/day7_engagement.py only when verified records arrive. Existing data/petfinder-adoption-prediction and data/petfinder-pawpularity-score remain in place.

# V13 neural architecture | December 29, 2026

Keep V9 in the app. Run `python -m tools.v13_neural` for the offline candidate. The new predictor replaces trees and logistic stacking with categorical embeddings, a profile network, profile-conditioned weights over five frozen V9 encoder outputs, multiplicative interactions and joint binary and five-bin losses. The encoders were reused. Classifier weights started randomly. Missing channels receive zero weight, including one listing with neither photos nor text. The focused regression test in tests/test_v13_neural.py passed.

CUDA training used three seeds, ten epochs each, averaging the last five epochs across the same five rescuer-disjoint development folds. Private predictions and metrics are in data/review/v13_neural. No deployable checkpoint was retained. The fixed blend gives 25% weight to V13.

| Model | AUC | Accuracy | Precision | Recall | F1 | Brier | Long waits found in 6,144 reviews |
|---|---:|---:|---:|---:|---:|---:|---:|
| V9 | .73128 | .67398 | .67887 | .65602 | .66725 | .20966 | 4171 |
| V13 | .70589 | .65094 | .65561 | .63086 | .64299 | .22751 | 4027 |
| Blend | .73291 | .67328 | .67846 | .65445 | .66624 | .20914 | 4167 |

The blend raised cat recall from 56.10% to 57.20% and young recall from 44.61% to 45.44%. AUC for bins 2 versus 3 dropped from .5818 to .5790. A separate 500-draw paired rescuer bootstrap gave approximate 95% intervals for blend minus V9 of −.00027 to +.00372 AUC and −.00521 to +.00354 accuracy. Neither gain is established. These comparisons reuse development data and exclude refitting uncertainty.

# V12 specialist evaluation | December 29, 2026

Keep V9. Run `python -m tools.v12_specialists` for predictions and metrics in data/review/v12_specialists. This is a development screen on 12,760 listings using the five original V9 route folds. Each outer training set uses its four remaining folds for logistic stacking. Each inner base model excludes both the evaluation fold and the inner validation fold. Rescuer separation and row alignment passed. The control rebuilds V9 features under this procedure. Boundary adds trees trained on speed classes 2 and 3 alone and with triple weight on those classes. Specialists also adds separate trees by species and by age up to three months versus older. All listings receive predictions without routing on true speed. Blend averages V9 and specialists equally.

| Model | AUC | Accuracy | Precision | Recall | F1 | Hits at 6,144 reviews | Young recall | Cat recall | Speed 2 vs 3 AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V9 | .73128 | .67398 | .67887 | .65602 | .66725 | 4171 | .44612 | .56098 | .58180 |
| Control | .73171 | .67437 | .67786 | .66027 | .66895 | 4175 | .45402 | .56860 | .58195 |
| Boundary | .73164 | .67390 | .67698 | .66090 | .66884 | 4168 | .45510 | .57127 | .58182 |
| Specialists | .73112 | .67453 | .67820 | .65996 | .66895 | 4171 | .45546 | .56822 | .58135 |
| Blend | .73153 | .67414 | .67851 | .65760 | .66789 | 4175 | .44971 | .56517 | .58173 |

The specialists classified seven more listings correctly than V9 and two more than control at 0.50. No extra long waits were caught at equal workload versus V9. A separate 500-draw paired rescuer bootstrap on fixed predictions saved intervals.json. Specialist minus V9 95% intervals span −0.00117 to +0.00087 AUC and −0.273 to +0.338 accuracy percentage points. Control and blend intervals also include zero. LightGBM warned about sparse category codes, which can affect efficiency. All folds completed with finite features. No production estimator exported. Avoid further tuning on this repeatedly examined cohort until independent records are available.

# Synthetic training and engagement sensitivity | December 29, 2026

Keep V9. Searches of Kaggle, Hugging Face, Malaysian portals and research repositories found no accessible listing-level linkage between verified first-week activity and subsequent Malaysian placements. Sources screened included [Kaggle adoption](https://www.kaggle.com/competitions/petfinder-adoption-prediction/data), [Pawpularity](https://www.kaggle.com/c/petfinder-pawpularity-score/data), [Hugging Face dog images](https://huggingface.co/datasets/drzraf/petfinder-dogs) and [public listings](https://www.petfinder.my/listings.htm). This does not establish that private records are unavailable.

Run `python -m tools.synthetic_trial`. Private outputs are under data/review/synthetic_trial. The first experiment swaps photo and video counts within species, age band and binary outcome in training only, adding 8,827–8,897 changed rows per fold. This assumes exchangeability and can distort correlations. The profile booster treats category codes as numeric. V9 stays frozen. Each blend weights V9 at 90% and the booster at 10%. Evaluation used the same 12,760 real development IDs in five rescuer-disjoint folds at threshold 0.5.

| Model | AUC | Accuracy | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| V9 | .73128 | .67398 | .67887 | .65602 | .66725 | .20966 |
| Profile | .68687 | .63911 | .64939 | .59925 | .62331 | .22394 |
| Augmented profile | .68464 | .63715 | .64536 | .60333 | .62364 | .22449 |
| V9 + profile | .73166 | .67335 | .67863 | .65429 | .66624 | .20949 |
| V9 + augmented profile | .73145 | .67273 | .67792 | .65382 | .66565 | .20956 |

The augmented blend got 8,584 correct versus 8,592 without augmentation and 8,600 for V9. The tiny ranking difference versus V9 cannot be credited to synthetic data. No independent future validation or significance claim.

## Simulation only

The second experiment creates artificial scores, impressions, visits, unique visitors, inquiries, replies and outcomes. A hidden demand variable drives engagement and reduces long-wait log odds by an assumed coefficient per standard deviation. The day-seven feature function feeds two logistic models per scenario, trained on 6,000 simulated cases and tested on 2,000 per seed. Means across ten seeds follow. Compare within rows only because outcome distributions change.

| Assumed coefficient | Score AUC | With activity AUC | Score accuracy | With activity accuracy |
|---|---:|---:|---:|---:|
| 0 | .6993 | .6986 | 68.02% | 68.17% |
| 0.5 | .6879 | .7188 | 67.41% | 69.15% |
| 1 | .6692 | .7632 | 65.85% | 71.45% |
| 2 | .6254 | .8365 | 61.85% | 76.53% |

Only the strongest assumption produced ten points on both measures. It also reduced recall. The coefficient is unknown in Malaysia. These are sensitivity checks, never app performance. Verified 80 simulation results, identical seed-zero inputs across scenarios, unique real IDs and classification totals. No simulated events entered the pilot. Next measure real activity using the request below and evaluate at matched review capacity.

# Source verification | December 29, 2026

Downloaded the [Kaggle tabular archive](https://www.kaggle.com/datasets/datuman/petfinder-adoption-tabular-only-tables) to data/review/shared_error_review/kaggle_tables.zip. Run `python tools/check_review_source.py` to regenerate mirror_check.json. CRC passed. All 14,993 parsed rows match exactly after sorting by PetID, including the 200 review cases. The processed table lacks PetID. Zero independent confirmations. No linked engagement or verified placement records found in the local data or public sources searched. Leave the review fields blank. Keep V9 frozen.

The [draft request](docs/partner_pilot/VERIFICATION_REQUEST.md) is unsent. Only the original data custodian can confirm whether the historical IDs can be resolved. Keep the private key local.

# Error audit | December 29, 2026

Ran `python tools/shared_error_review.py` on the 12,760 aligned development predictions. Even choosing the best global V9 threshold with hindsight raises correct classifications from 8,600 to 8,617 (67.53%). This optimistic bound applies only to those scores and cannot increase AUC. Ten accuracy points require 1,276 net corrections.

V9 and V11 share 4,072 mistakes including 2,641 in speed bins 2 and 3. V9 missed 1,417 of 2,781 class 3 cases. Of 3,915 scores within 0.10 of the cutoff, 1,702 were wrong. Possible status updates and repeated long descriptions from the same rescuer with different binary outcomes flag 120 V9 errors total. Neither flag proves mislabeling. Never use the outcome-derived flag for inference.

Verified 200 distinct aligned IDs in `data/review/shared_error_review/review_template.csv`, with 20 shared errors and 20 shared correct controls per speed bin. Keep private_key.csv hidden from reviewers. This enriched sample cannot estimate population error prevalence directly. Verify publication dates, availability, competing exits and placement against original shelter records before changing labels. No linked public records were found. Leave unverified outcomes unknown. Then follow the prospective protocol below, prioritizing measured exposure and inquiries for a separate day-seven forecast. No model or threshold changed.

# External data decision | December 29, 2026

Keep V9. On 12,760 Malaysian development listings the Sonoma blend missed 137 additional long waits while avoiding 99 false alarms. All 67 Python tests passed. The app is unchanged. See the [external audit](docs/EXTERNAL_TRANSFER_DEC29.md) for downloads, reproduction, metrics and limitations. Next obtain linked Malaysian engagement and verified outcomes, freeze V9 and compare at equal review capacity.

# V11 decision | December 29, 2026

Read docs/V11_DECISION.md before training further. V11 fixed 88 V9 errors and introduced 92. On 9,788 week-one eligible listings it found five additional true positives at 5,485 reviews versus frozen V9. Retain V9. The private V11 artifact passed reload checks. All 67 Python tests passed. Prospective V9 scoring, explicit tracking coverage, prior-rescuer rosters and exposure-versus-engagement comparisons are available. No matched live shelter outcomes were present. A double-digit gain remains unproven.

# V9 gallery deployed locally | December 28, 2026

The loopback app is running at http://127.0.0.1:8769. In Rescuer calculate the plan, optionally select extra photos, then click Use V9 for this plan. With no image the local service uses routes/profile.joblib. With images it uses adoption.joblib with the listing image first and mean plus lead embeddings, up to 30 photos and 12 MB combined. No public release. Real Chrome passed the profile, two-image, restore and failure paths. All 18 Node checks and static verification passed.

## Where a larger improvement could come from

I compared the saved predictions in data/review/v9/routes/oof.npz and profile_oof.npz after matching both IDs and fold assignments. On 12,760 grouped development listings, the gallery model achieved .73128 AUC, 67.40% accuracy, 67.89% precision and 65.60% recall. Full gallery versus first photo corrected 376 mistakes and introduced 312. Across gallery, first-photo and profile predictions, 3,080 errors were common at .50. Even perfect selection among these three binary decisions could reach only 75.86% accuracy. This bound applies only to choosing between those existing decisions.

The gallery made 4,160 errors, 2,689 in the two speed bins around day 30, with AUC .5818 there. It caught only 117 of 622 long-wait kittens. Moving above 90% accuracy would require 2,885 fewer net mistakes. A ten-point gain requires 1,276. Prioritize prospective evidence over another encoder swap.

1. Freeze an initial prediction before publicity. Collect actual exposure, unique visits, verified inquiries, replies, bookings, availability changes and adoption or withdrawal timestamps. Distinguish no tracking from no activity. Follow docs/PROSPECTIVE.md with participating Malaysian shelters.
2. Test whether exposure alone, then inquiries and response time, improve forecasts for the same animals still available on day seven. Compare to the frozen day-zero model on those exact animals. Keep the full day-zero benchmark separate. Account for censored follow-up and competing exits.
3. Use the 3,915 listings scoring 40–60% as an estimate of review workload. They account for 1,702 errors. A ten-point gain from this group alone requires correcting about 75% of those errors net. Do not infer that review will do so. Monitor kitten misses separately.
4. Freeze cutoffs on an earlier period and compare accuracy, AUC, recall, precision, F1, calibration and coverage on later unseen shelters with clustered uncertainty intervals. No available result guarantees 90%. See docs/V9_ROUTE_RESULTS.md for the earlier single-photo comparison and corrected temporal checks.

# V9 input correction and temporal rerun | December 28, 2026

Server stopped and port 8769 confirmed closed. Read docs/V9_ROUTE_RESULTS.md first. The no-upload local V9 path now uses data/review/v9/routes/profile.joblib and preserves the declared count. First-photo requests still use adoption.joblib. The single-photo retrain lost recall and remains offline. All 65 system-Python tests, 18 Node checks and static verifier passed. No tested model exceeded 90% across the requested metrics. Use data/review/track2_temporal_v2.json for corrected US results. No Malaysian live engagement cohort was located.

# Local V9 app integration | December 28, 2026

Run `python -X utf8 tools/serve_v9.py` from the root with the local Python environment and visit http://127.0.0.1:8769. In Rescuer, calculate the plan and select **Use V9 for this plan** under the metrics. This is a loopback-only deployment. The public static site and the prior dist-submission snapshot do not contain a Python inference service. No public deployment was attempted. The user authorized pretrained encoders for V9.

The service reads data/review/v9/adoption.joblib and cached multilingual E5, DINOv2 and SigLIP2 encoders using offline mode. The local request contains the listing and optionally one uploaded photo. Only the actual supplied photo counts toward V9, irrespective of the declared listing count. The service keeps the image in memory and accepts JPEG, PNG and WebP up to 12 MB, 24 megapixels and aspect ratio 32. The service processes one request at a time. A failed request leaves the browser estimate in place. The first photo request took 39.1 seconds and a subsequent text-only request 5.3 seconds here. Neither is a latency guarantee.

V9 drives the selected pet's risk, care goal and sponsor entry. Other demonstration pets retain browser estimates. Edits return to the browser path. Link sharing is disabled during V9 use because the portable link cannot reproduce the local model or image. The separate popularity score still uses the existing photo coach. The browser estimate remains default on initial load. No external shelter or CLIVE models were substituted.

Run `python tools/v9_compare.py` to recreate data/review/v9/comparison.json from saved grouped predictions. Across 12,760 development listings at a 0.50 cutoff, V9 reached AUC 0.72979, average precision 0.72289, accuracy 67.34%, precision 67.83%, recall 65.52%, specificity 69.13%, F1 66.66%, Brier 0.21014 and log loss 0.60822. TP 4166, FP 1976, TN 4426, FN 2192. Versus closer, ECE rose from 0.00701 to 0.01132 and dog recall fell from 73.19% to 71.99%. Kitten recall rose from 12.06% to only 18.49%. Boundary AUC was 0.5797.

The overall scores include 9,956 listings with multiple photos. The app currently supplies zero or one. AUC on the 2,513 single-photo listings was 0.7097 and on 291 no-photo listings was 0.6848. These are subgroup results, not estimates for all users. Before general rollout, evaluate first-photo-only inference on every eligible row, assess calibration and collect prospective outcomes.

Tests passed for real local requests with and without a photo, `node tests/v9_local.mjs` with Chrome and the local service, 18 Node checks and `python tools/verify_run.py data/review/student_run`. The latter verifies static competition assets only. The V9 Chrome smoke test covered a preset changing from 86% to 88%, sharing guard, return to browser and offline fallback. The previously reported V8 collection and portrait issues remain separate.

# Saved model search | December 28, 2026

See data/review/app_checks/FOUND_MODELS.md and locations.json. The stronger saved standalone predictor is data/review/v9/adoption.joblib, reloaded and checked on 32 records. Its grouped AUC is 0.72979 and it depends on pretrained embeddings. The 16:57 four-shelter run saved data/review/track2_multi_shelter_validation.json. No matching serialized shelter estimators were located. No app changes.

# Shelter and CLIVE replay | December 28, 2026

See data/review/app_checks/TRACK_REPLAY.md. The rerun matched both original shelter reports and the CLIVE report exactly using cached photo features. The trained shelter predictors and CLIVE ensemble are not deployed. Austin alone passes the ECE threshold. All four fail the full health check. Treat the retrospective findings as provisional until the cutoff and selection issues are corrected. The project virtual environment also lacks cv2 for V8 collection.

# App model recheck | December 28, 2026

Current private report in data/review/app_checks/REPORT.md supersedes the earlier browser pass. Two real Chrome runs each ended with one failure. The repeat identified a stale dog during the switch to kittens. Full pytest still fails to collect V8, with 59 passes when excluded. The workspace inventory plus cache retry recorded 237,860 files. The 275-file export matched before this handoff update.

Shipped profile, standard and closer AUC are 0.69417, 0.71176 and 0.71924 respectively. Only the profile determines the plan. Closer misses 547 of 622 long-wait kittens at 0.50. V10 remains separate. Fix the portrait and V8 tests, verify the exact closer head against its replay, censor Track 2 at the split, and evaluate scratch models using connected duplicate groups and prospective outcomes. This pass changed no production models or UI.

# Inventory audit | December 28, 2026

Read data/review/dec28_audit/REPORT.md locally. Audit evidence includes manifest.json, issues.json, scores.json, metric_deltas.json and contact.jpg. The private outputs should stay out of the public package. Re-run structural checks with python tools/audit_dec28.py. The export matched all 251 source files before this handoff update.

The real Chrome suite, 378 mesh builds, 14 Node tests and shipped verification passed. Full pytest collection fails on stale V8 imports. The 50 other tests passed. Resolve tests/test_v8.py before release. Rebuild the two retrospective fusion experiments with fully nested grouped stacking before citing them as leak-free. Keep V10 scratch-only, group exact duplicate images and descriptions before training, and freeze evaluation thresholds before prospective scoring. Review time availability of shelter data, escrow atomicity and submission links as detailed in the report. No app or model changes were made during the audit.

# V10 from scratch | December 28, 2026

Standalone research model only. Website and deployed weights unchanged. No pretrained weights, embeddings, vocabulary or teacher predictions used.

Run from root after checking GPU and RAM availability, in order:

1. python tools/v10_raw.py prepares 50,258 photos as 96x96 RGB arrays with listing alignment.
2. python tools/v10_image.py trains five randomly initialized multitask CNNs on CUDA for 12 epochs each.
3. python tools/v10.py fits fold-specific word and character TF-IDF logistic models, LightGBM profile models and logistic fusion. An inner rescuer split reserves 18% of training groups for fusion. Refit uses all outer training rows for text and profiles, keeping CNNs fixed.
4. python tools/v10.py --profile data/review/v10/example.json app/assets/fictional-dog.webp averages five fold probabilities. Omit the photo for no-image scoring. Both tested successfully (0.4165 and 0.6430 respectively). Use original CSV category codes.

Local data/review/v10 contains cnn0..4.pt, refit0..4.joblib, metrics.json and oof.npz. Reload parity checked for eight rows per fold. Earlier fusion files are superseded.

Five rescuer-grouped development folds over 12,760 listings and 4,755 rescuers, predicting long waits. At 0.50 the initial fusion scored 64.05% accuracy / 0.6931 AUC / 60.98% recall. Refit reached 64.49% / 0.6954 / 62.13%, precision 65.04%, F1 63.55%. Historical pretrained V4 reached 67.45% / 0.7318 / 65.38%. Image-only AUC 0.5774 and text-only 0.5888 show limited standalone discrimination.

Exploratory cutoff 0.475 gives 64.54% accuracy, 63.81% precision and 66.59% recall. At 0.45 recall reaches 71.01% with 62.02% precision. AUC is unchanged. These are reused development predictions, not independent performance estimates. Next compare higher-resolution scratch CNNs and multi-photo pooling against matched full-data profile/text controls, lock threshold before independent validation, and assess missing-photo sensitivity before deployment.

# V9 standalone model | December 28, 2026

Run rtk proxy python tools/v9.py for training. Use rtk proxy python tools/v9_predict.py data/review/v9/example.json app/assets/fictional-dog.webp for local inference. Supply the lead image first. The profile and all photographs are required when PhotoAmt is nonzero. The local example completed successfully. The model reload check matched 50 predictions. Outputs under data/review/v9 include adoption.joblib, metrics.json and private oof.npz. Keep the training environment and local pretrained model snapshots available.

All supervised predictors were trained anew on the original development rows, using cached generic DINOv2, SigLIP and E5 representations. No previous adoption scores entered training. Three inner and five outer rescuer folds train regularized stacking heads for 30-day risk and five separate category probabilities. The two forecasts can differ. V9 reached 67.34% accuracy, .72979 AUC and 65.52% recall versus V4 at 67.45%, .73180 and 65.38%. Keep V4 as the development comparison. No independent validation cohort was available. No app files were edited.

# AI Fur-Raiser handoff, 28 December 2026

This update takes precedence over the archived material below and HANDOFF_NEXT.md. The server is stopped. No deployment was made. Production uses the existing profile model for goals and sponsor order. The advanced photo estimate is optional. The last packaged release is data/review/site_coat_update.zip. The experimental 52 MB preview uses an earlier teacher and is separate.

## V8 decision

Reject V8 for promotion. Keep V4 as the research comparator. V8 lost 17 correct decisions on 12,760 reused development listings. It missed the 70% accuracy and .76 AUC targets. The monitored estimates below are development results with a 0.5 cutoff. Selective scoring includes probabilities below .28 or at least .72.

| Metric | V4 | V8 |
|---|---:|---:|
| accuracy | 0.67445 | 0.67312 |
| auc | 0.73180 | 0.72868 |
| precision | 0.68036 | 0.67623 |
| recall | 0.65382 | 0.65996 |
| f1 | 0.66683 | 0.66799 |
| brier | 0.20944 | 0.21059 |
| top20 | 0.79271 | 0.78723 |
| coverage | 0.31426 | 0.35470 |
| selective_accuracy | 0.80000 | 0.78524 |
| fp | 1953.00000 | 2009.00000 |
| tp | 4157.00000 | 4196.00000 |

Kitten AUC fell from .6804 to .6732 and puppy AUC from .6606 to .6524. With identical profile costs and protected RM 1,500 pools, complete long-wait plans fell from 2,226 to 2,182. Litter need coverage rose from 20.4% to 21.5%. No single component is proven responsible because the entire stack changed.

## Implementation and reproduction

Use PowerShell at the repository root with RTK. Check RAM and GPU before training and wait for competing jobs. Run rtk proxy python tools/v8.py. It depends on the original training CSV, V4 control features and scores, first_pixels.npy, PE-Core vectors, ceiling features and kernel_screen profile scores. Keep data/review private. See tools/v4_screen.py and tools/v4_extract.py for the baseline. V8 caches foreground.npz under data/review/v8 and writes metrics.json and oof.npz. Rebuild the foreground cache if the photo pipeline changes. The pixel cache assumes original photo ordering.

Five outer and three inner rescuer folds support a regularized logistic stack with subgroup interactions. V8 adds twelve multilingual phrase indicators, fee and care features, conditional duration estimates, brightness, contrast, blur and GrabCut foreground features. GrabCut can select background objects. The indicators detect mentions and do not resolve negation. Neither has manually validated annotations. Uncertainty uses score bands. No new browser student was warranted.

Release verification passed with rtk proxy python -X utf8 tools/verify_run.py data/review/student_run. See data/review/v8_release_verify.json. Prior release checks passed 378 meshes and real-photo Chrome. Run rtk proxy node tests/browser_check.mjs --real after site changes. Use rtk proxy python -m http.server 8080 --bind 127.0.0.1 --directory app only when a preview is requested.

## Remaining priorities

1. Review data/review/v6/private_review.csv with a permitted source of listing histories. See docs/SHARED_ERRORS.md for 3,084 shared misses. Match dates, listing revisions, withdrawals and relistings before changing labels.
2. Freeze a new independent Malaysian cohort using tools/prospective.py and docs/PROSPECTIVE.md. No eligible event batches were available. Obtain consented first-week exposure, inquiries and replies. Use tools/day7_engagement.py with a prospective cutoff. Day-three training needs timestamped events and a distinct eligibility window. The Austin benchmark is separate.
3. Have multilingual reviewers check fact extraction and inspect foreground masks. Run matched ablations against V4 adding one feature group at a time. Compare rescuer bootstrap intervals, calibration, near-boundary ranking and fixed review capacity. The current holdout has been viewed before.
4. Only distill a validated improvement. Check ONNX parity, download size, mobile memory and physical devices. Review the writeup, notebook, walkthrough and four public links before authorized publication. No live competition recheck or independent usability study was performed in this run.

---

## Archived release notes

# Project handoff: PetFinder.my AI Fur-Raiser

See [HANDOFF_NEXT.md](HANDOFF_NEXT.md) for the latest model experiments, redesign, validation and resumption instructions.

> **Status, December 27, 2026.** Shipped run: `data/review/student_run` (RMSE 17.95, Spearman 0.450, photo-risk AUC 0.7118 standard and 0.7192 optional with missing-photo fallback, five photo tips with precision of at least 0.80). First load 1,176,500 B (342,126 B gzip), within the 1.2 MB budget. The app has five views (Start, Help a pet, For rescuers, For sponsors, Running costs) and is English only. `improve4_fp16`, `unified_v3` (withdrawn) and `unified_v4` (rejected) are historical only.

Competition: [PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good). Deadline: February 28, 2027, 11:59 PM UTC. The rule check is in `docs/RULES_VERIFIED.md`.

## State on December 23, 2026

Competition-only simulated prototype; no real service or payment flow is deployed. The Cloudflare URL, public Kaggle run, video upload, and final submission remain pending. Any hosted app is intended as a static judge demo.

The models are trained on the competition data and the app uses them. The app has five views (Start, Help a pet, For rescuers, For sponsors, Running costs), with donor journey (with labeled generated fictional portrait fallback when no photo is uploaded), sponsor studio (with supporter species & care-need filtering plus `"Your Pet"` inclusion), and costs & funds (Cloudflare Pages Free + live 2-Option Cost & Break-Even Comparison) views, model-attributed logit drivers, `#pet=` donor deep-links, and 5 held-out photo tips (the face and blur tips are off: 0.69 precision, under the 0.80 rule).

Documentation is reconciled (`docs/COST_SOURCES.md`, `docs/HARDENING_PLAN.md`, `docs/PROJECT_FLOW.md`, `docs/RULES_VERIFIED.md`, `docs/FILE_AUDIT.md`, `docs/USABILITY_PROTOCOL.md`), licensing is explicit (`LICENSE` MIT + `LICENSE-DOCS` CC BY 4.0), AI tooling is disclosed (`Discussion #768803`), and nested `/Kaggle/` (*CareMatch*) is gitignored locally.

Verified metrics & assets on December 23, 2026 (two-teacher student; evidence run `data/review/student_run`; ONNX SHA-256 `b897c908d6e36191c413ce525b3ce37da7a89f5d881087d53f532f0ea4a50ca0`):
- `submission/writeup.md`: **`1,500` words** (cap `<= 1,500`).
- Payload (`tools/verify_run.py data/review/student_run`): `initial` = **`1,098,375` bytes (`330,491` gzip)**; `photo_extra` = **`20,989,990` bytes (`9,431,707` gzip)**.
- Photo Model (`MobileNetV3-Large FP16-storage`, `6.06 MB` ONNX): 5-fold RMSE **`17.947`**, Spearman **`0.450`**, photo-risk AUC **`0.7114`**, 5 shown tips each at least `0.80` precision, Chrome parity gap `<= 0.0158` across 30 real photos, `6x` CPU longest task between `89` and `143 ms` in real-data runs.
- Clean standalone submission export, regenerated December 23 after the audit fixes: `dist-submission/` (gitignored; excludes `data/`, `.venv/`, `Kaggle/`).
- Operational entry/team-merger cutoff: **February 21, 2027 (11:59 PM UTC)** (`https://www.petfinder.my/AIFurGood`); final submission deadline: **February 28, 2027 (11:59 PM UTC)**.

Work is committed on local branch `rebuild`. Nothing has been pushed. The public repository (`https://github.com/rishi12102005/petfinder-ai-fur-raiser-`) still holds the older version. Cloudflare Pages, Kaggle and YouTube are not published yet.

| Model | Result | Baseline |
|---|---|---|
| Long-stay risk (LightGBM + Word/Char Text Blend) | ROC-AUC 0.694 in grouped development; 0.707 on previously viewed rescuers is exploratory | 0.674 logistic regression |
| Photo popularity (MobileNetV3-Large FP16, distilled) | RMSE 17.95 (Spearman 0.450), 5 shown tips at least 0.80 precision | 20.59 constant guess |

## Commands

Setup and the notebook command are in `README.md`.

```powershell
python -m pytest tests/ -v --basetemp=".pytest_tmp"
node tests/test_app_logic.mjs
node tests/browser_check.mjs          # add --real for local data photos, --base-url <address> for a deployed site
node tests/browser_check.mjs --media  # recapture screenshots, then: python tools/render_demo.py
python tools/verify_run.py data/review/student_run
python tools/check_preprocess_agreement.py  # trainer and app must give the same tips
python -m http.server 8080 --directory app
```

## Remaining

1. Publish the refreshed source to the public repository when the owner approves.
2. Create a Cloudflare Pages Direct Upload project named `ai-fur-raiser`; configure `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` GitHub secrets, then manually dispatch the validation workflow with `deploy=true`. GitHub Pages is avoided for this fundraising demo because its free-hosting terms restrict sites primarily directed at facilitating transactions. Direct Upload also avoids Git-based clone issues with SHA-256 commits.
3. Publish the final notebook on Kaggle with GPU and internet enabled and confirm the end-to-end run. The source notebook no longer scores the previously viewed rescuer group.
4. Review the refreshed 169-second walkthrough and upload it to YouTube.
5. Add working repository, live demo, Kaggle notebook and video URLs to the writeup, then submit the Kaggle Writeup.
6. Run a consented usability pilot with rescuers and donors; until then, do not claim real-user validation or conversion.

## Notes

- `data/review/student_run` is the evidence run for the shipped models. The earlier `final_v5` run reproduced the previous `improve4_fp16` network byte for byte. `unified_v3` was withdrawn and both `unified_v4` runs were rejected; see `docs/PROJECT_FLOW.md`. `full2` remains the prior risk-model baseline. `improve1` through `improve3` remain no-holdout challengers retained for comparison.
- The risk text blend uses `text_head.alpha = 0.275`; the staged grouped development rerun scored AUC 0.69417 and Brier 0.22124. The selected photo student is MobileNetV3-Large FP16-storage (RMSE 17.95, Spearman 0.450); the offline teacher ensemble reached about 17.20 but is not browser-exported.
- A 2,000/2,000 text vocabulary remains deployed. Larger grouped challengers scored 0.694308 (2,500), 0.694422 (3,000), and 0.694605 (5,000), but exceeded the 900 KB initial-load budget; their candidate artifacts were discarded.
- The Dec 18 `improve1` full run took about 76 minutes and did not score the locked holdout. Adoption OOF AUC was 0.694169 versus 0.693840 in `full2`, but the exported adoption JSON is identical. Pawpularity OOF RMSE was 18.413363 in both runs and the ONNX photo model is identical. The candidate photo-risk head scored AUC 0.704488 against 0.705159 for the deployed head on the paired rescuer-group development predictions (difference -0.000671; cluster-bootstrap 95% interval -0.001063 to -0.000284). It was not promoted. Python tests (21), JS logic tests, and browser checks pass after the run.
- `improve2` changed the student popularity loss from BCE to squared error; grouped RMSE worsened to 18.507581 (+0.094218), all five folds regressed, paired photo-group interval +0.030 to +0.159.
- `improve3` changed popularity distillation from 30% observed labels / 70% teacher to 100% out-of-fold teacher targets, while leaving the risk-label mix at 30/70. Grouped RMSE was 18.382145 (-0.031218); four folds improved, but the paired photo-group 95% interval (-0.097, +0.031) includes zero. Its photo-risk head AUC was 0.704355 versus 0.704972 for the deployed head on the same grouped development predictions (paired interval -0.001023 to -0.000262). Neither challenger was promoted. Both runs completed without errors and excluded the locked-holdout cell.
- The current first load is 1,176,500 bytes (342,126 gzip) against a 1,200,000-byte limit, raised from 900,000; licence texts are not counted. The optional photo download is 20,989,990 bytes (9,431,707 gzip) against 21,100,000.
- If another modeling cycle is approved by validation evidence, screen a stronger free public pretrained image backbone on the same photo-group folds and a public licensed text encoder on the rescuer-group folds. Check external model license and Kaggle runtime/internet availability before training. Require consistent grouped-fold gain and a browser-compatible export; keep the locked holdout sealed.

- `data/` holds the competition data and local run folders (`data/review/`). It is gitignored and must not be shared.
- Training writes to `data/review/<run>/` through `PETFINDER_RUN_DIR`. The shipped risk model and labels come from `final_v5` and are unchanged in `student_run`; the photo model comes from `student_run`, with the face and blur tips removed.
- The locked holdout has been scored twice. Do not use it for further model choices.
- `app/vendor/onnxruntime` holds three unmodified files from the npm release `onnxruntime-web` 1.31.1. The package has no license file, so `LICENSE` there carries the standard MIT text.
- `requirements.txt` was installed into a clean environment on December 22, 2026 and all 27 Python tests passed there.
- The validation workflow has not run on GitHub. Cloudflare Pages, Kaggle and YouTube still need external account setup. Only headless Chrome on Windows has been tested.
- The app is English only.
- `submission/media/walkthrough.mp4` includes the closer photo check and existing recorded narration. It was rendered before the December 25 redesign.
- Pledges, sponsor money and rate limits are simulated in the browser. Phase 4 of the hardening plan (shared totals, verified rescuers, payments) needs a server.
