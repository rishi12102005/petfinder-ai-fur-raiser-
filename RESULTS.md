# AI Fur-Raiser: results and final metrics

## Second rescuer split and browser measurements

Run `python tools/v2_screen.py --confirm`. This uses the existing alternate rescuer folds on the same development listings. The reference refits the PE-Core head with the alternate profile scores. The reference uses pooled out-of-fold stacking while V2 nests its blend inside each outer training set. Results measure split sensitivity. They cannot establish performance on future listings.

| Model | AUC | Accuracy | Brier | Calibration error | Puppy hits | Kitten hits |
|---|---:|---:|---:|---:|---:|---:|
| PE-Core | .71943 | 66.06% | .21358 | .00667 | 571 | 75 |
| Fusion | .72849 | 67.09% | .21062 | .00589 | 580 | 91 |
| Joint | .72890 | 67.11% | .21047 | .00678 | 580 | 95 |
| 4-bit student | .72180 | 66.11% | .21272 | .00596 | 562 | 85 |
| 8-bit student | .72337 | 66.18% | .21225 | .01042 | 574 | 86 |
| 4-bit mixed training | .72177 | 66.03% | .21277 | .00732 | 559 | 95 |

Joint gained .00947 AUC over PE-Core (paired 99% rescuer interval .00430 to .01516). Its puppy difference changed from −31 on the first split to +9 here. Treat the proposed puppy exception as exploratory. The mixed 4-bit variant uses 75% teacher logit and 25% signed label target at ±2, and uses the alternate profile at inference. These two changes cannot be attributed separately. The student rows measure single heads, not the preview's additional puppy averaging.

Run `node tests/browser_check.mjs --peak` and add `--student` for the preview. Three fresh desktop Chrome sessions per version timed the optional check after the standard check. Peak increases over the immediate baseline in decimal MB were 353.3, 288.9, 372.9 for the release and 135.1, 139.1, 137.3 for the preview. Total sampled process tree peaks reached 1,377.8 and 1,214.5 MB respectively. All six local checks took 3.4 seconds rounded. The sampler sums resident bytes across processes, which can double-count shared pages and miss short peaks. These are desktop measurements only.

### Next experiment

1. Done on the primary split only: the first-photo teacher was run with the notebook profile recipe changed at the same time. It showed no gain (last section), so it was not pursued further.
2. Fit the student on the exact deployment profile recipe within each training fold. Compare teacher-only and mixed targets with identical inputs. Include the final puppy blend in evaluation. Test a compact nonlinear head only if the residuals vary systematically by age or image features.
3. Compare against an equally nested PE-Core baseline. Report calibration, paired rescuer intervals and recall at the same review capacity on both splits. Prioritize features shared by the website and the teacher before increasing model size.
4. Freeze the chosen recipe before scoring a new cohort of previously unseen rescuers with listing-time inputs and complete 30-day outcomes. Confirm download, cancellation, inference and memory on physical phones before replacing the release.

December 25, 2026. Local revisions on rebuild after c831fe2. The development scores below use the profile estimate when a listing has no photo.

Unless a row says otherwise, figures come from 12,760 development listings (4,755 rescuers), five folds grouped by rescuer. The target is "not adopted within 30 days". These rows have been reused many times, so later gains deserve less trust than earlier ones. The 15% rescuer holdout was viewed twice early in development and was not used for the choices below.

## Final values

| What | Value |
|---|---|
| Profile model (LightGBM + text blend), ROC-AUC | 0.694 (Brier 0.221) |
| With photo, current 6 MB network | 0.712 (Brier 0.216) |
| With photo, optional closer check (PE-Core) | **0.719** (Brier 0.214) |
| Closer check gain over 6 MB network | +0.00749 with missing-photo fallback (99% interval +0.00315 to +0.01110) |
| Closer check calibration error | 0.007 |
| Closer check on a second rescuer split, against profile alone | 0.719 against 0.695 (+0.024, 99% interval +0.016 to +0.031) |
| Popularity score, RMSE / Spearman | 17.95 / 0.450 |

PE-Core was picked from four encoders on the same rows. The photo estimate changes only the risk shown; funding goals and sponsor order use the profile alone.

## Where uncertainty matters

At a 0.50 cutoff the optional model achieves 65.81% accuracy, 66.14% precision and 64.30% recall. For pets under four months, recall falls to 41.45%. Individually listed kittens account for 547 missed long waits among 622 positives with PE-Core and 566 missed with the profile alone. Their average observed rate was 30.33%, compared to an average photo-adjusted estimate of 30.06%. An accurate group average can coexist with low recall at a single threshold. The interface now calls attention to this risk when planning food.

A CUDA experiment trained a binary head and an ordinal neural head on frozen image features with inner and outer rescuer splits. The ordinal model slightly increased overall accuracy to 65.95% while reducing young-pet recall to 38.90%. AUC was 0.71888 and the 99% paired difference interval against the current estimate ran from −0.00302 to +0.00260. The binary comparison achieved 0.71967 and 41.59% young-pet recall. Both fell short of the required AUC gain of 0.005. Retain the existing models.

The incremental notebook run used cached first-photo features. The encoder digest matched. Maximum absolute probability difference over 12,469 photo rows was 0.000063, despite small fitted coefficient differences. The default notebook path includes feature extraction from the pinned model. The full local run later completed all 21 code cells, including fresh image extraction. Ten of eleven model files matched byte for byte. The fitted head differed by at most 0.000063 in probability on cached features and changed zero classifications at 50%.

## Profile models compared

| Model | ROC-AUC | Brier |
|---|---|---|
| Constant guess | 0.488 | 0.250 |
| Logistic regression | 0.674 | 0.227 |
| LightGBM with TF-IDF columns | 0.685 | 0.224 |
| LightGBM | 0.691 | 0.222 |
| LightGBM + text blend (shipped) | 0.694 | 0.221 |

By group (shipped profile model): dogs 0.690, cats 0.687, litters 0.683, injured pets 0.704. Listings without a photo wait longer than predicted (71% against 66%).

## Accuracy experiments

Historical experiments below used the original fusion output even on missing photos. The current figures above restore the profile estimate on those 291 rows. See docs/ROUTE_EVALUATION.md.

| Experiment | Result | Baseline | Gain (interval) | Outcome |
|---|---|---|---|---|
| Data cleaning (retrained profile recipe) | 0.6924 | 0.6927 | -0.0002 (97.5%: -0.0010 to +0.0004) | Not used |
| Text encoder (multilingual-e5-base) | 0.6942 | 0.6942 | +0.0001 (97.5%: -0.0015 to +0.0016) | Not used |
| Research ceiling: large encoders, all photos, text | 0.7268 | 0.7114 | +0.0153 (97.5%: +0.0100 to +0.0207) | Research only, not shippable |
| Averaging up to 5 photos, 6 MB network | 0.7124 | 0.7114 | +0.0010 (97.5%: -0.0017 to +0.0036) | Not used |
| 6 MB network distilled from large encoders | 0.7132 | 0.7114 | +0.0018 (97.5%: -0.0004 to +0.0038) | Not used |
| PE-Core frozen, browser file | 0.7188 | 0.7114 | +0.0074 (99%: +0.0029 to +0.0110) | **Shipped as optional** |
| PE-Core with last 4 blocks fine-tuned (full precision) | 0.7171 | needed 0.7218 | - | Not used |
| New neural profile model | 0.6692 | 0.6942 | -0.0250 (97.5%: -0.0358 to -0.0155) | Not used |

Encoder screen, frozen, first photo, listings without a photo handled as the app does: PE-Core 0.7187, EVA-02 0.7156, ConvNeXt 0.7145, SigLIP2 0.7201 (yardstick only, because it taught the current model).

## Photo tips (held-out photos)

| Tip | Precision | Recall |
|---|---|---|
| Collage | 0.91 | 0.80 |
| Text over the photo | 0.92 | 0.77 |
| Something blocking the pet | 0.88 | 0.72 |
| Pet small in the frame | 0.88 | 0.59 |
| Eyes not visible | 0.81 | 0.55 |

Face and blur tips are off (precision 0.69, under the 0.80 rule). Unusual-picture check: flags 1.0% of held-out pet photos, and 99% of 120 scorings of 24 generated non-pet pictures. Real non-pet photos were not tested.

## Earlier closer check measurements

These precede the streaming update. After the change, both Chrome runs completed the closer check in 4.2 seconds locally. The maximum real-photo shift discrepancy was 0.00242. Peak memory after the update is unmeasured.

| Measure | Result | Limit |
|---|---|---|
| Network file | 97.99 MB | - |
| Total photo download | 119 MB | 120 MB |
| Time once loaded | 2.6 to 2.9 s | 5 s |
| First check, loading from a local server | 6 to 8 s | 5 s if loading counts |
| Added memory, peak, four runs | 560 to 611 MB | 600 MB (passed once) |
| 4x CPU slowdown (test page, not the app) | 13.8 s | 15 s |
| Browser against Python, largest shift gap | 0.0024 | 0.02 |

No phone was tested.

## Download sizes

| Visit | Uncompressed | Gzip estimate |
|---|---|---|
| Risk estimate, filters and pledging | 1.095 MB | 0.373 MB |
| Photo check, extra | 20.99 MB | 9.43 MB |
| Closer check, only if asked | 97.99 MB | 89.57 MB |

## Funding replays (simulated)

Share of funded pets that did wait over 30 days:

| Pool covers | Random | Oldest first | Model risk |
|---|---|---|---|
| 5% of pets | 49.8% | 54.4% | 84.0% |
| 10% | 49.8% | 57.1% | 81.5% |
| 20% | 49.8% | 60.2% | 74.9% |

1,825 pools of about 7 listings and RM 1,500 each, with app costs and fees:

| Order | Money to long stays | Plans fully funded | Multi-pet need met |
|---|---|---|---|
| Shuffled | 54.8% | 4,015 | 21.6% |
| Highest risk first (default) | 67.8% | 3,001 | 21.2% |
| Balanced risk and plan size | 67.2% | 3,533 | 16.4% |
| Risk per ringgit | 56.2% | 6,008 | 2.5% |

Food budget: the shipped cut-offs cover 52.2% of long waits against 35.5% for the earlier rule, using 1.1% more budget. None of this shows that funding shortens a stay.

## Running cost (assumptions, not revenue)

1,000 visitors, 2% giving RM 20: RM 394 after fees with browser models (RM 0 monthly infrastructure), against RM 208 with a RM 180 rented server. The demo has raised RM 0.

## Earlier release checks

- Python tests: 27 passed.
- JavaScript tests: passed.
- Browser checks with local data: passed (last run before the final documentation and size-figure commits).
- `tools/verify_run.py`: exit 0.
- 33 relative links, 0 broken; `app/` and `dist-submission/app/` identical (38 files).
- Writeup: 1,494 words (limit 1,500).

## Not finished

1. Local training completed. Hosted notebook execution remains unverified.
2. Screenshots and the 169-second walkthrough now include the closer check. Public upload remains pending.
3. The tool and licence behind Max's picture are unconfirmed. This blocks publishing.
4. The local video reuses the existing synthetic narration.
5. Commits `fe8f0c4`, `c932e0c` and `b4996b2` lack the attribution lines.

## Limits

Historical data from one country; profiles are self-reported; no real rescuers or donors have tried the app. An AUC near 0.72 can rank many pets; it cannot judge one.

## Visual scores from multiple photos

Run `python tools/screen_multiphoto.py` with the five cached rescuer-fold photo score files. This screen averages the standard network's visual risk scores for up to five photos. It uses the profile on 291 missing-photo listings and fits clipping limits and fusion on photo-bearing training rows. The original historical metrics remain separate. The new output is `data/review/multiphoto_run/route_metrics.json`.

| Measure | Standard | Up to five photos |
|---|---:|---:|
| Overall AUC | .71176 | .71289 |
| Brier score | .21597 | .21556 |
| Young recall at 50% | 40.63% | 39.48% |
| Single kitten AUC | .65378 | .65341 |
| Single kitten recall at 50% | 11.09% | 10.29% |
| Single puppy AUC | .64282 | .64475 |

The paired 97.5% rescuer bootstrap interval for the overall AUC gain was −.00160 to +.00387. The gain fell below the .005 promotion threshold. Keep the one-photo workflow. Timing of later photos is unknown and may reflect time already spent waiting. This test uses cached visual scores and does not evaluate multiple PE-Core embeddings.

The experimental `python tools/screen_int4.py --execute` command uses the local full ONNX model and stores its 4-bit weights and evaluation separately under `data/review/encoders/int4_block128`. The 51,977,308-byte candidate reached .71609 AUC, a gain of .00434 over standard. This missed the .005 minimum. Its evaluation compares against standard and profile routes. Compare against the existing 8-bit closer model and check browser parity, subgroup performance and runtime before considering release.

## December 25 follow-up

Run `python tools/young_screen.py` on the local development data. We compared four fixed LightGBM recipes in five rescuer folds. Age adds young species and group-size segments plus kitten interactions. Specialist weights young examples threefold. Gallery adds mean aspect ratio, aspect range and average pixel count from up to three photo headers to Age. It does not extract additional visual embeddings. The script also reports average precision, Brier scores, score quintile residuals and recall within the highest-scored fifth of each group.

| Model | Overall AUC | Young AUC | Single kitten AUC | Single puppy AUC | Kitten recall at 20% review |
|---|---:|---:|---:|---:|---:|
| Compact | .69050 | .64217 | .60941 | .58872 | 29.10% |
| Age | .69006 | .64120 | .60724 | .58542 | 28.14% |
| Specialist | .68812 | .64182 | .60504 | .58830 | 28.78% |
| Gallery | .69419 | .64913 | .61311 | .59169 | 29.42% |
| Existing profile with text | .69417 | .64911 | .61626 | .60107 | 27.97% |
| Existing standard | .71175 | .67677 | .65378 | .64282 | 31.51% |
| Existing closer | .71924 | .68589 | .66484 | .65420 | 33.28% |

The strongest gallery result is effectively tied with the profile overall and loses subgroup AUC. No model was replaced. These are exploratory estimates on reused data. The review fraction is set within each subgroup and differs from applying one global cutoff.

Run `python tools/reserve_replay.py` to reproduce 1,825 identical RM 1,500 pools per policy. Tentatively withhold a share, extend only fully funded eligible plans in risk order, then return unused money to the same pool. Each extension shares the original transfer. Larger reserves can make fewer plans eligible.

| Share | Fully funded | Long waits fully funded | Litters funded | Without photo funded | Extra months | Extra months for long waits | Extra RM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0% | 3001 | 1994 | 259 | 110 | 0 | 0 | 0 |
| 5% | 2999 | 1993 | 259 | 110 | 14 | 4 | 840 |
| 10% | 2988 | 1990 | 258 | 110 | 27 | 12 | 2940 |
| 20% | 2994 | 1992 | 258 | 110 | 17 | 9 | 1980 |

The app keeps the existing allocation and quotes an extra month separately for young one-month plans. Day 21 is a suggested planning reminder. It has no validated effect on adoption outcomes. No reminder is sent. Versioned runtime and encoder downloads follow browser and host caching rules. A local Chrome run recovered from a missing part and completed the closer check in 3.7 seconds with maximum shift difference .00242. Cache savings on a public host remain unknown.

Run `python tools/cold_check.py` for syntax and runtime version checks. Its optional `--execute` mode starts full training in a fresh kernel with a new private output directory and reports file differences for manual review. The full local run completed on December 25. Physical device measurements, independent validation, human testing and rights clearance remain open.

## V2 development results

Run `python tools/v2_screen.py` for the nested comparison and `python tools/v2_routes.py` for the exploratory blends. All 12,760 development rows are grouped by rescuer, with five outer and four inner folds. Fusion uses multiple photos and multilingual text. Joint adds conditional adoption-time estimates. Both fall back to the profile for missing photos.

| Route | AUC | Accuracy | Brier | Calibration error | Puppies detected / 1165 | Kittens detected / 622 |
|---|---:|---:|---:|---:|---:|---:|
| Released closer | .71924 | 65.81% | .21358 | .00701 | 575 | 75 |
| Joint | .72723 | 66.86% | .21092 | .01003 | 544 | 105 |
| Joint except closer on puppies | .72799 | 67.16% | .21069 | .01355 | 575 | 105 |
| Joint and closer average | .72671 | 66.85% | .21112 | .00672 | 564 | 84 |
| Standard and closer average | .71815 | 66.03% | .21392 | .00678 | 566 | 62 |

The puppy rule was chosen after seeing subgroup errors. Its numbers are descriptive and require new validation. No automatic funding policy or deployed model changed. The joint model needs inputs and encoders beyond the current browser workflow.

## V2 student comparison

Run `python tools/v2_screen.py --distill` to fit ridge students on frozen first-photo vectors and profile scores. The teacher uses only the training portion of each outer rescuer fold. The students use the inner profile recipe for photo listings, so an exported browser implementation would still need parity testing.

| Encoder | AUC | Accuracy | Recall | Calibration error | Puppy hits | Kitten hits |
|---|---:|---:|---:|---:|---:|---:|
| Released 8-bit | .71924 | 65.81% | 64.30% | .00701 | 575 | 75 |
| 4-bit student | .71994 | 66.10% | 64.12% | .00577 | 544 | 84 |
| 8-bit student | .72214 | 66.09% | 64.03% | .00880 | 546 | 79 |

The 99% paired rescuer bootstrap intervals for AUC differences versus the release were −.00177 to +.00335 for 4-bit and +.00048 to +.00503 for 8-bit. Neither point estimate gained .005 and both missed more puppies. Keep the released model. The 4-bit encoder remains a candidate for a smaller optional download.

## Puppy review workload

Run `python tools/v2_puppy_review.py` after the student comparison. Among 2,628 single puppies under four months, 1,165 waited beyond 30 days. The deployed closer model identified 575 in 975 reviews at 50%. For puppies only, averaging standard and 4-bit scores identified 572 at that same capacity, versus 558 with 4-bit alone. Other animals retain the student score, including 84 kitten detections at 50%.

At a 49% puppy review trigger the average identified 579 in 992 reviews. It gained 55 positives and lost 51 relative to the release. False alerts rose from 400 to 413. The threshold affects review workload only. Across all listings the blended probabilities had AUC .71972, Brier .21341 and calibration error .00753. Review thresholds and blends were explored on reused development data. These comparisons do not demonstrate a reliable improvement or browser parity.

## First-photo teacher and release checks, December 25, 2026

`python tools/v2_screen.py --first` uses first-photo vectors for the teacher and the notebook's profile recipe. The first attempt stopped partway through, with no saved output. The rerun completed (`data/review/v2_student_first`, log `data/review/v2_first_rerun.log`).

| Model | First-photo AUC | Earlier V2 AUC | Difference (99% paired rescuer interval) |
|---|---:|---:|---|
| Joint teacher | .72496 | .72723 | -.00228 (-.00591 to +.00125) |
| Fusion teacher | .72436 | .72655 | -.00219 (-.00593 to +.00123) |
| 4-bit student | .71984 | .71994 | -.00010 (-.00131 to +.00124) |
| 8-bit student | .72237 | .72214 | +.00023 (-.00100 to +.00153) |

No gain, so the two-factor comparison and the alternate-split run were not started. The 8-bit student is .0031 above the released model (.71924), short of the .005 bar. The release is unchanged.

Checks on the current working tree, including the redesign: 27 Python tests passed; JavaScript logic tests passed; 6 trust tests passed; `browser_check.mjs --real` passed; `verify_run.py data/review/student_run` exit 0; `git diff --check` exit 0 with line-ending warnings. No phone was tested.
