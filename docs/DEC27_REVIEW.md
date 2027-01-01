# AI Fur-Raiser review, 27 December 2026

Use app/ as the source. The December 25 handoff and archived website ZIPs predate the full dog and cat renderer. Geometry lives in dog.js, cat.js, stand.js, heads.js and sculpt.js. stage3d.js poses the meshes and meshWorker.js builds them. The predictor does not use procedural illustrations as photos.

The private data/review/workspace_dec27.csv indexed 235,516 accessible entries including 216,227 under data and 15,007 in the virtual environment. It records sizes and timestamps, with hashes for selected source trees below 25 MB per file. A second walk outside the sandbox still reported 14 traversal errors. File counts can change while tests run. These inventories do not certify the contents of every binary or cache.

## Shape study

The [catalog](breed_research/ANATOMY.md) covers 126 dog and 61 cat labels with project estimates, design notes, colors, sources and new search leads. Queries covered every catalog label. Some links were matched from excerpts. They require individual review before treating them as standards. The Other breed option uses a fallback for each species. Mixed breeds and color labels do not imply one anatomical standard.

| Region | Implementation and limits |
|---|---|
| Skull and face | Dog head families control dome, stop, muzzle bridge and jowls. Cat controls include cheek width, nose height, wedge and round profiles. Check front and profile views since shading can hide a short muzzle. |
| Ears and eyes | Size, attachment, tip, fold, fringe and inner surface affect the silhouette. [American Curl](https://cfa.org/breed/american-curl/) and [Scottish Fold](https://cfa.org/breed/scottish-fold/) represent distinct ear forms. One typical shape cannot cover every individual. |
| Trunk | Neck, rib cage, back, tuck and croup use relative dimensions. Added paired shoulder and haunch volumes for standing animals. Compare a [Dachshund](https://images.akc.org/pdf/breeds/standards/Official_Standard_Dachshund.pdf) with a [Greyhound](https://images.akc.org/pdf/breeds/standards/Greyhound.pdf) in side view. |
| Limbs | The existing wrist, stifle and hock geometry now leads to rounded toe volumes with longer central toes. Rear paws are slightly shorter. Extra front toes remain conditional. Test the lifting paw separately. |
| Tail | The [Pug study guide](https://www.akc.org/wp-content/uploads/2021/07/Pug-dog-Study-Guide.pdf#page=20) informed the higher coiled tail. Short full cat tails now have a longer path than bobtails. Plumes retain more volume at the tip than whip tails. Tailless variants remain distinct from the [Japanese Bobtail](https://cfa.org/breed/japanese-bobtail/). |
| Coat | A tapered, forward-combed strip distinguishes the standing [Rhodesian Ridgeback](https://images.akc.org/pdf/breeds/standards/RhodesianRidgeback.pdf). The [Sphynx](https://cfa.org/breed/sphynx/) uses a whisker-free variant. Color and length still depend on the form and breed preset. |

Run rtk proxy node tests/breed_meshes.mjs for adult standing and juvenile seated variants, including Other breed. It checks IDs, finite attributes and triangle indices at reduced lock density. Test front, side, rear and three-quarter views, at rest and while moving. Automated checks cannot judge every likeness or color combination.

## Prediction diagnosis

Run rtk proxy python tools/breed_audit.py for data/review/breed_errors.csv. Development predictions cover 12,760 listings grouped by rescuer. Frequency is descriptive. Tiny groups and secondary-only labels cannot support confident breed-level estimates.

| Primary frequency within species | Listings | ROC-AUC | Brier | Missed long waits at 50% |
|---|---:|---:|---:|---:|
| Under 30 | 775 | .6968 | .2182 | 152 |
| 30 to 199 | 2,060 | .6821 | .2213 | 392 |
| At least 200 | 9,925 | .7252 | .2116 | 1,726 |

155 labels have fewer than 30 primary examples and 18 have zero. The largest absolute missed counts are Mixed Breed (652 of 2,903 positives), Domestic Short Hair (633 of 1,469) and Domestic Medium Hair (254 of 464). Large counts partly reflect prevalence. The frequency bands do not establish that rarity causes errors. Separate models for all 187 would fragment the available data.

The released closer route has AUC .71924, accuracy 65.81%, precision 66.14%, recall 64.30%, F1 .65205 and Brier .21358. At 50% it detects 75 of 622 single kitten long waits. The mean kitten probability is about 30%, so a 50% threshold excludes many cases. For categories 2 versus 3, closer AUC is .5792 and the first-photo V2 joint teacher gives .5794. Categories 1 versus 4 are easier at .8364 on closer. Unobserved exposure and demand remain hypotheses.

The completed data/review/v2_student_first run achieved joint AUC .72496, accuracy 66.72%, recall 64.86%, 110 kitten hits and 563 puppy hits. Its paired 99% AUC gain interval versus closer was [.00190, .01000]. It changed the profile recipe as well as photo inputs. The all-photo joint model reached .72723 and .72890 on two partitions of the same listings. These results lack independent validation. First-photo students reached .71984 for 4-bit and .72237 for 8-bit.

### Controlled comparison completed December 27

Run tools/v2_screen.py --first-only followed by tools/compare_photo_count.py. The controlled first-photo joint scores exactly matched the notebook-recipe first-photo scores on these rows. The profile change did not explain the observed joint difference.

| Metric | First photo | All photos |
|---|---:|---:|
| AUC | .72496 | .72723 |
| Accuracy | 66.72% | 66.86% |
| Precision | 67.21% | 67.57% |
| Recall | 64.86% | 64.39% |
| F1 | .66016 | .65942 |
| Brier | .21167 | .21092 |
| Expected calibration error | .00581 | .01003 |
| Categories 2 vs 3 AUC | .57938 | .58069 |
| Puppy hits at 50% out of 1,165 | 563 | 544 |
| Kitten hits at 50% out of 622 | 110 | 105 |

Matched profile scores and IDs across 12,760 listings. The 99% interval for the .00228 AUC gain was [-.00125, .00591] from 1,000 paired rescuer bootstrap samples of fixed out-of-fold predictions. This excludes retraining uncertainty. Among 9,956 multi-photo listings AUC rose from .72714 to .73049. Among 2,513 single-photo listings it fell from .70668 to .70587.

At a fixed 2,552 reviews, multiple photos captured 2,015 long waits versus 1,998, including 109 versus 105 puppies and 7 versus 6 kittens. The ranking and 50% cutoff answer different questions. Neither approach reaches many kittens in the top fifth. Keep the existing release. Evaluate age and species calibration and compare review policies at equal capacity before changing allocation.

### Next validation

 Test on fresh listing-time inputs with complete 30-day outcomes. Evaluate day-7 updates only with timestamped activity. Popularity RMSE 17.95 and rank correlation .450 measure a separate outcome.

## Competition and website

The [Kaggle overview](https://www.kaggle.com/competitions/petfinder-ai-fur-good) calls for a working project, accessible code, reproducible notebook, writeup and gallery with a short video. Deadline February 28, 2027 at 23:59 UTC. The local writeup has 1,356 whitespace-separated words and the walkthrough is 172.62 seconds. Check the rendered submission before posting. Public project, updated repository, notebook and YouTube links are pending. Keep the demo online through judging.

Local real-photo Chrome checks passed for the home scene and gift response, donor flow, rescuer validation and sharing, sponsor presentation, cost calculator, bad links, download failures, content security and page exceptions. The Ridgeback coat change was added during the run and tested separately at full density. Python passed 27 tests with a cache warning. App logic, six trust tests and release verification passed. Initial file allowance is 1,176,500 bytes, gzip estimate 342,126. Optional downloads remain about 21 and 98 MB. Physical devices, hosted reliability and human usability still need confirmation.

The final Chrome rerun passed after fixing stale selection changes across views, Max's bandage on edited profiles, and 3D worker cleanup. The verified 53-file archive is data/review/site_dec27_fixed.zip. See HANDOFF_NEXT.md for reproduction commands.

## December 27 similarity model

Run python tools/kernel_screen.py from the repository with the development feature caches and V2 out-of-fold results in place. Outputs live in data/review/kernel_screen. Keep the row-level archive private. Five rescuer-disjoint folds use 1,024 training landmarks per fold. Separate radial kernels compare tabular, multilingual text and DINO/SigLIP visual features. A logistic head combines these with profile interactions. Blend 25% of this probability with 75% V2 joint.

The blend reached 67.16% accuracy but detected only 541 of 1,165 puppy long waits versus 575 for the advanced release. The guarded variant retains the release for single puppies under four months and listings without photos. At the 50% evaluation cutoff it reached 67.39% accuracy, 67.92% precision, 65.48% recall, .72911 AUC and .21036 Brier. Compared with the advanced release it added 75 true positives and removed 127 false positives. A paired 2,000-draw rescuer bootstrap gave a descriptive 99% interval of +0.97 to +2.22 percentage points for accuracy. It excludes model selection and retraining uncertainty. The guard was chosen after inspecting subgroup performance.

The 6,211 category 2/3 cases account for 2,675 errors. Their 56.93% accuracy and .5801 AUC indicate poor separation near the decision boundary. At 40%, the guarded model flagged 233 of 622 kitten long waits with 208 false positives. The actual profile-based tier flagged 137 with 158 false positives. The advanced photo comparator flagged 188 with 180 false positives.

Do not promote until a separate cohort confirms the subgroup rule and the exported runtime matches predictions. The screen depends on training landmarks and several large encoders. Avoid shipping private examples. Distill the guarded teacher using inner-fold predictions only. For a separate day-seven prediction, prospectively capture exposure, unique inquiries and responses before scoring, restrict to listings still active and evaluate against the day-zero model on those same listings.

## V3 experiment 1 | CatBoost and TabM

Reproduce in the existing project environment with python -m pip install --target data/review/v3_deps --no-deps -r tools/v3-requirements.txt and python tools/v3_screen.py. Requires the prior kernel_screen/oof.npz and development data. Outputs are private under data/review/v3_screen. No release weights are produced.

Five rescuer-disjoint folds covered 12,760 distinct listing IDs and 4,755 rescuers. Eleven descriptions were blank, 291 listings lacked photos and 13 rows shared normalized text of at least 40 characters across rescuers. Excluding these 13 from scoring left accuracy at 67.40% versus 66.95%. This check does not detect paraphrases or duplicate photos.

CatBoost trained directly on the binary target. TabM jointly optimized five-category and binary losses. Both used structured features, training-fold fee medians and description indicators. Their average reached 64.21% accuracy. Mixing 25% of that average with 75% of the guarded model reduced accuracy from 67.39% to 66.94%, AUC from .72911 to .72870 and recall from 65.48% to 64.16%. Brier worsened from .21036 to .21070. At 50% the blend prevented 26 false positives but lost 84 true positives. Single kitten hits fell from 106 to 75 and single puppy hits from 575 to 533. Boundary accuracy fell from 56.93% to 56.63%.

Reject this fixed blend. Neither added learner used the full photo and language representations. Next test whether a conditional time model with those representations improves boundary separation, with fold-local preprocessing and an independently frozen evaluation protocol. No independent cohort was used here.

## V3 experiment 2 | Conditional time, specialists and contextual calibration

Run python tools/v3_time.py then python tools/check_v3_time.py with the ceiling image, first-image and text caches and the previous kernel_screen scores. See data/review/v3_time_text for metrics.json, paired99.json and private oof.npz. The earlier v3_time directory predates dense category coding and lexical features.

Five outer rescuer folds each contain three inner rescuer folds. Inner predictions train shared, specialist, conditional and context-dependent logistic heads. Inputs include profile category probabilities, cumulative time estimates from multilingual text, DINO and SigLIP embeddings, differences between first and pooled views, and word and character TF-IDF scores. The control omits only TF-IDF. The four conditional continuation probabilities produce five nonnegative outcome probabilities summing to one, checked on every listing. This models category membership and cannot identify exact event dates.

The combined score uses 75% guarded, 12.5% contextual and 12.5% timing. Compared with guarded it recovered 140 errors and introduced 152, losing 12 correct predictions. Accuracy was 67.30% versus 67.39%, AUC .73091 versus .72911, Brier .20976 versus .21036, 10-bin calibration error .01175 versus .01297. Adding TF-IDF gained four correct predictions versus the matched control with essentially unchanged ranking. Category 2 vs 3 AUC remains .5808. The specialist alone detected 555 puppy and 107 kitten long waits versus 575 and 106. Timing alone detected 590 and 123 but precision fell to 67.02% from 67.92%.

Paired 99% intervals from 1,000 rescuer resamples of fixed predictions were [-0.44,+0.24] percentage points for accuracy, [.00062,.00307] for AUC and [-.00100,-.00020] for Brier. These intervals exclude selection and retraining uncertainty. Retain guarded for development accuracy. Treat combined as an experimental ranking alternative. No website model changed. Independent testing requires new listing-time snapshots and mature outcomes from previously unseen rescuers. Freeze models and thresholds before collecting those results.

## V3 data quality, sponsor replay and adaptation

Run python tools/v3_audit.py after v3_time.py. See data/review/v3_audit.json. SHA-256 matching across 50,258 development photos found 519 listing pairs sharing at least one identical photo. Of these, 114 had different binary outcomes and 40 spanned validation folds. Normalized descriptions of 40 or more characters matched across 1,019 pairs, seven across folds. Both text and an exact image matched for 73 pairs, seven with different outcomes. Dual DINO and SigLIP cosine scores at least .985 on first photos flagged 82 pairs including 27 across folds. Pairs can overlap. These signals do not prove animal identity or a label error. Retain all listings. For a future split, manually review matches then group confirmed relistings together with rescuers.

Excluding 110 cross-fold flagged rows during scoring changed guarded accuracy from 67.39% to 67.37% and combined from 67.30% to 67.26%. This is a sensitivity check only. Training still used original folds. For combined scores below .25 or at least .75, 2,428 of 2,960 predictions were correct (82.03% at 23.20% coverage). The other 9,800 cases still require decisions. These exploratory cutoffs need prospective evaluation.

### Balanced policy, RM 1,500 per simulated pool

Using the app allocator and matched seed 42 pools, the profile model fully funded 2,304 long waits and 3,533 listings total. With costs fixed to the profile model, combined ranking covered 2,518 long waits and 3,721 total. The long-wait share of funds rose from 67.2% to 69.9%, while the percentage of multi-animal needs funded fell from 16.4% to 15.9%. Timing alone covered 2,576 long waits but funded only 14.9% of multi-animal needs. When combined scores also changed care costs, 2,403 long waits and 3,530 total listings were covered with 70.3% of funds reaching long waits and 15.8% of multi-animal needs met. No observed donations or causal adoption effects are implied. The production verifier passed with unchanged default calculations.

### Additional signals

The [Austin outcomes archive](https://data.austintexas.gov/Health-and-Community-Services/Austin-Animal-Center-Outcomes-10-01-2013-to-05-05-/9t4d-g238/) is public domain and includes non-adoption exits. Its shelter episodes cannot supply Malaysian listing activity. [Pawpularity](https://www.kaggle.com/competitions/petfinder-pawpularity-score/data) is based on normalized views and cannot substitute for observed inquiries. No new external rows were merged. For a prospective evaluation collect anonymous listing and rescuer keys, publication and event times, impressions, distinct viewers, legitimate inquiries, replies and verified outcomes. Exclude post-cutoff events, distinguish withdrawals from adoptions and compare day-seven updates only on still-active listings against their original scores.

Run python tools/v3_adapter.py for the five-fold frozen-feature GPU screen (data/review/v3_adapter.json). Residual adapters on E5, DINO and SigLIP features reached 63.66% versus 64.64% for a linear head. Blending 15% adapted scores with guarded reached 67.01%. Reject this configuration. Encoder backbone weights were frozen. Full encoder tuning and independent validation remain open.

## V3 deployment and sponsor follow-up

### Selective accuracy

Run python tools/protected_replay.py for data/review/protected_replay.json. Using the combined research model only, the 25% / 75% band selected 2,960 listings at 82.03% accuracy. Widening to predictions below 28% or at least 72% selected 3,943 of 12,760 (30.90%) at 80.24%. The remaining 8,817 scored 61.51%. The wider band gained 983 decisions. Its 95% interval from 1,000 rescuer bootstrap replicates was 78.53% to 82.08%. Cutoffs are exploratory and selection uncertainty is not included. Overall accuracy remains 67.30%. Do not attribute the teacher score to the compressed preview or present 80% as guaranteed.

### Protected allocation

In For sponsors choose Balanced with litter protection. The same filtered listings and available budget are used for both risk-first and balanced calculations. Accept the balanced result only if no listing with Quantity above one loses any net payout relative to risk-first. A litter receiving zero under risk-first can still receive zero. The rule does not reserve a universal minimum or protect costly single-pet cases. Longest wait remains the default.

At RM 1,500 per simulated pool, using profile scores and current costs, risk-first fully covered 1,994 long waits out of 3,001 complete plans. Protected covered 2,023 out of 3,053, with 21.2% of total litter needs funded under both. Unprotected balanced covered 2,304 out of 3,533 with 16.4% of litter needs met. For the research combined score at fixed profile costs, protected covered 2,209 long waits out of 3,217 with 20.5% of litter needs met. With model-specific costs it covered 2,109 out of 3,049 with 20.6% met. These are historical simulations. See tests/test_protected.mjs for 300 deterministic cases.

### Local builds and independent validation

The release uses unchanged model weights. The optional research preview distills combined out-of-fold logits into a ridge head over the existing 4-bit PE-Core features plus profile log odds. Build into an absent data/review/v3_preview folder with python tools/export_student_preview.py --v3. It verifies the cached ONNX hash, converts the standardized fit into raw coefficients and checks prediction parity before exporting. The optional encoder is 51,977,308 bytes. Browser tests use node tests/browser_check.mjs --real --v3, with the Python reference selecting the same local assets. This is integration testing. Fitting to all development teacher predictions does not create independent student performance estimates.

Use docs/PROSPECTIVE.md for the frozen cohort workflow, including the optional release-versus-preview comparison. No eligible fresh cohort was found. The procedure is offline and does not activate live tracking. The day-seven output requires prospective data before training. Keep private data out of both website archives.

### Full-backbone screen and final verification

Run python tools/v3_full.py with the local DINOv2 and multilingual MiniLM snapshots. Saved fold files under data/review/v3_full contain IDs and predictions, not trained weights. Use a distinct output directory for a changed training recipe. The screening recipe used one epoch, batch 32, bfloat16 mixed precision, AdamW, 112-pixel first photos from the existing browser pixel cache and up to 96 text tokens. All backbone layers were trainable. Missing photos used the profile fallback. MiniLM used cached snapshot e62509716f15c5fd03a6fd3156a4bc5e43f83f26. Both completed five folds. The results in metrics.json are development estimates.

Vision accuracy was 52.46% with .5532 AUC. Three vision folds showed score standard deviations of .0101 to .0168, versus .0923 and .1027 in the other two. Language accuracy was 52.26% with .5329 AUC. All five language folds had AUC between .5268 and .5566. The fixed 80% guarded, 10% vision, 10% language blend reached 67.19% accuracy, .72832 AUC and .21224 Brier. It lost 39 true positives for 14 fewer false positives relative to guarded. Reject the blend. This limited configuration is insufficient evidence to rule out other optimization schedules or input resolutions.

Both app and the isolated V3 preview passed tests/browser_check.mjs --real (add --v3 for the preview). Release verification passed and the initial payload is 1,176,500 bytes, 342,126 estimated gzip. All 35 Python tests, JS logic, six trust checks and 300 allocation fixtures passed. The CRC-checked archives are data/review/site_protected.zip and data/review/v3_preview.zip. No external deployment or real outcome collection was performed.

## V4 diagnostic screen

Reproduce with python tools/v4_extract.py and python tools/v4_screen.py. Inputs include the local model snapshots from V3, cached first photos, E5, PE-Core, pooled DINO and SigLIP features, V3 full-fold predictions and guarded scores. Outputs are private in data/review/v4_control. The control compares the same listing IDs and rescuer folds. The head-only run uses the V3 batch order and head optimizer on deterministic frozen features. Dropout, device precision and initialization may differ from end-to-end training, so these are recipe comparisons. The photo test excludes the 291 no-photo cases. Language uses all 12,760 rows.

| Development control | Vision accuracy | Language accuracy |
|---|---:|---:|
| All layers trained for one epoch | 52.05% | 52.26% |
| Frozen, one epoch head | 60.09% | 51.47% |
| Frozen, standardized regularized logistic | 61.57% | 52.59% |
| Same classifier, larger input | 64.12% | 53.17% |

DINOv2 at 224 pixels preserved substantially more ranking information than at 112 pixels (.69091 vs .66243 AUC). Extending MiniLM to 256 from 96 tokens made little difference (.53713 vs .53575). The E5 comparison reached .59325 AUC and 56.61% accuracy. These findings implicate the vision training recipe and resolution. They do not establish why the language model is weak or an absolute accuracy ceiling.

The redesign fits two tree classifiers and regularized multimodal heads on three inner rescuer folds. It centers photo evidence at zero for missing photos. The outer stack compares direct risk against a mixture of two experts for speed categories 2/3 and 0/1/4. Its gate predicts category membership without the held-out adoption label. V4 averages these two at 25% each with 50% guarded. Five outer folds yielded 8,606 correct (67.45%), 68.04% precision, 65.38% recall, .73180 AUC and .20944 Brier. The 99% interval for the accuracy change from 2,000 paired rescuer resamples is -0.39 to +0.51 percentage points and excludes model selection uncertainty. Compared with guarded it avoided 13 false positives but lost six true positives. Puppy hits fell from 575 to 573. Kitten hits rose from 106 to 110.

Near-boundary accuracy was 56.58% on 6,211 listings versus 77.75% on the remaining 6,549. Near errors were 2,697 out of 4,154 overall. This is a retrospective diagnostic, not a subgroup identifiable at prediction time. The model gained 29 correct predictions away from the boundary and lost 22 near it. Reaching 80% requires 1,602 additional correct decisions. Even leaving all far outcomes unchanged would require 82.37% accuracy near the boundary. Training-fold-only cutoffs for the two new paths moved accuracy from 67.061% to 67.077% (two decisions). Retain the existing release. External image sets still lack independent adoption follow-up. See docs/PROSPECTIVE.md for the required fresh cohort and day-seven evaluation.

## V5 language and seven-day evaluation

Run python tools/v5_day7.py. Read data/review/v5/metrics.json and capacity.json. The lexical branch uses Unicode normalization, phone and URL masking, Chinese character segmentation, and training-fold word and character TF-IDF. Blending 10% lexical log odds with V4 reduced full development accuracy from 67.45% to 67.42% and AUC from .73180 to .73166. It gained one correct decision among 447 Malay-marker descriptions and none among 129 containing Chinese characters. Marker groups are overlapping heuristics. No release change.

The retrospective day-seven comparison conditions on speed categories 2 to 4 as a proxy for still waiting after seven days. It cannot establish actual listing activity or withdrawal. Conditional risk equals the probability in categories 3 and 4 divided by the mass in categories 2 through 4. Only day-seven eligibility is used from the observed label. Among the same 9,788 listings from 3,932 rescuers, 64.96% waited over 30 days. The original timing model scored 64.41% accuracy versus 67.25% after updating. The paired 99% rescuer interval for the change was +1.35 to +4.45 percentage points. Brier improved from .2215 to .2054. Recall climbed from 66.12% to 86.96% but specificity fell from 61.22% to 30.70%. Alerts rose from 5,534 to 7,906. Reviewing the top 1,958 scores instead identified 1,675 long waits with original timing, 1,670 with updated timing and 1,671 with V4. Keep the original ordering. A separate engagement comparison is implemented in tools/day7_engagement.py and documented in docs/PROSPECTIVE.md. No real event cohort exists here.

### Separate public shelter benchmark

Run python tools/austin_benchmark.py with the City of Austin public-domain intakes (wter-evkm) and outcomes (9t4d-g238). The local metrics are in data/review/austin_benchmark/metrics.json. From 173,812 intakes and 173,775 outcomes, 141,844 animals had a single matched episode. Restriction to cats and dogs with eventual adoption and nonnegative elapsed calendar days left 64,832 eligible across the archive. This retrospective restriction introduces selection bias. A separate logistic model trained on 33,625 intakes from 2016 to 2021 with observed outcomes before 2023 and tested on 5,603 intakes from 2023 scored 67.62% accuracy and .74410 AUC. The majority baseline was 53.76%. The separately trained after-week model scored 66.88% accuracy on 4,628 cases. These are US intake-to-adoption estimates. They cannot independently validate Malaysian listing-time predictions. No raw external records went into the website. All 39 Python tests passed.
