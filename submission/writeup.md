# AI Fur-Raiser: care sponsorships that run in the visitor's browser

## The problem

Rescuers pay for food, vaccines, sterilization and care while pets wait for homes. Sponsors have limited budgets, and generic donate buttons neither show which pet needs help nor what funds buy. A shelter tool must also cost less to run than it raises.

AI Fur-Raiser performs three tasks per pet profile:

1. Estimates the probability of remaining unadopted after 30 days.
2. Converts that risk and health fields into small fundable care milestones.
3. Checks an uploaded photo and suggests retake improvements.

It is a static web page with rescuer, donor and sponsor views. Both models run client-side on the visitor's device: no inference server is used and photos never leave the browser.

## Model 1: long-stay risk

**Data:** 14,993 profiles from `petfinder-adoption-prediction`. **Target:** `AdoptionSpeed >= 3`, meaning not adopted within 30 days.

**Validation:** 5-fold `GroupKFold` on `RescuerID`, so one rescuer's pets never appear in both training and validation.

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Constant guess | 0.476 | 0.484 | 0.250 |
| Logistic regression | 0.678 | 0.674 | 0.226 |
| LightGBM with description TF-IDF | 0.692 | 0.687 | 0.222 |
| LightGBM (tabular only) | 0.695 | 0.690 | 0.221 |
| **LightGBM + Text Blend (shipped)** | **0.698** | **0.691** | **0.220** |

(The constant guess scores below 0.5 only because its value differs slightly between folds. Within each fold it is 0.500.)

Adding TF-IDF directly to trees diluted splits, whereas blending a regularized L2 word+char n-gram text model in logit space improved ROC-AUC to 0.698 (fold SD 0.013).

**Calibration** matters here, because the probability sizes the food milestone. Expected calibration error is 0.008.

**Error analysis (ROC-AUC):** dogs 0.700, cats 0.685, litters 0.683, injured or unhealthy pets 0.724. Profiles with no description score 0.571, but there are only 13 of them, too few to judge.

An AUC of 0.70 is a moderate signal. It is useful for ordering many pets, not for judging one.

## Does it put sponsor money where it is needed?

A sponsor pool can cover only some pets. We replayed that choice on out-of-fold predictions and counted how many funded pets really stayed more than 30 days.

| Pool covers | Random | Oldest first | Model risk |
|---|---|---|---|
| 5% of pets | 49.7% | 53.8% | **83.8%** |
| 10% | 49.7% | 57.2% | **81.6%** |
| 20% | 49.7% | 60.3% | **75.9%** |
| 30% | 49.7% | 61.0% | **71.4%** |

This shows that the model targets long stays better than simple rules. It does not show that funding shortens a stay. The sponsor view applies the same ranking: it scores a list of invented pets and shares one pool among them, highest risk first.

## Model 2: photo check

**Data:** 9,912 photos from `petfinder-pawpularity-score` plus 14,586 deduplicated unlabeled pet photos from `petfinder-adoption-prediction`. **Model:** MobileNetV3-Small, distilled inside each fold from a ConvNeXt-Tiny + Swin-T ensemble while keeping the browser download at 3.7 MB. Near-identical photos (26 pairs) were kept in the same fold.

| Model | RMSE | Spearman |
|---|---|---|
| Constant guess | 20.59 | |
| Ridge on 12 pixel features | 20.56 | 0.039 |
| LightGBM on 12 pixel features | 20.59 | 0.047 |
| **MobileNetV3-Small (shipped)** | **18.94** | **0.377** |

Pixel statistics did no better than guessing the average, so we dropped them. The network has a lower error than both on every fold.

The score is still weak. Pawpularity measures page views, not donations, so the score never changes a funding goal.

**Photo tips** are more reliable than the score for some labels. A tip is shown only if at least half of its warnings were correct:

| Tip | Precision | Recall |
|---|---|---|
| Text or labels over the photo | 0.85 | 0.79 |
| Collage | 0.83 | 0.86 |
| Something blocking the pet | 0.80 | 0.81 |
| Pet small in the frame | 0.72 | 0.75 |
| Eyes not visible | 0.60 | 0.72 |
| Face not clearly visible | 0.50 | 0.59 |

Blur (0.46) warnings were wrong too often and remain switched off. Cut-offs were evaluated with nested out-of-fold validation (chosen on four folds, scored on the fifth) for unbiased precision and recall.

## Funding flow

1. Milestones: food and shelter (1–4 months, scaled by risk), plus vaccination, deworming, sterilization and medical care when indicated.
2. Donors pledge RM 1–2,000, capped at each milestone's remaining need.
3. Optional sponsor matching adds 50%, capped by remaining need and pool balance.
4. A 3% payment fee is deducted; 0% platform fee means 97% reaches the rescuer/shelter.
5. A ledger records pledge, match, fee and net payout.

**All money movement is simulated.** There is no payment gateway, no sponsor and no real recipient. The fee and match rates are assumptions. Care costs are editable planning defaults, not quotes:

| Item | RM | Basis |
|---|---|---|
| Vaccination | 60 | Clinic and SPCA Selangor price lists (RM 50 to 60) |
| Spay or neuter | 150 | SPCA Selangor: cat 120, dog 180 |
| Deworming | 5 | SPCA Selangor low-cost programme |
| Food per month | 50 | Assumption, informed by 2016 prices |
| Minor injury | 100 | Assumption |
| Serious condition | 400 | Assumption; real treatment can cost far more |

Links are in `docs/COST_SOURCES.md`.

**Abuse safeguards:** input limits, image type and size checks, at most five pledges a minute and a two-second pause between pledges. These run in the browser and can be bypassed. A real deployment must enforce them on the payment server.

## Operating cost per 1,000 users

There is no inference server and no paid API. The cost is bandwidth. Sizes below are measured from the app's files:

| Visit | Uncompressed | Gzip estimate |
|---|---|---|
| Risk estimate and pledging | about 0.6 MB | about 0.07 MB |
| First photo upload, extra | 18.7 MB | 7.3 MB |

For 1,000 first-time photo visitors, bandwidth is ~19 GB. Free static hosting (e.g., GitHub Pages, 100 GB/month soft limit) covers ~5,000 first-time photo users monthly at RM 0. Photo files download only when someone uploads a photo.

GitHub Pages suits this demo, not live commerce; production requires commercial hosting and a payment server.

## What it could raise

These are scenarios, not forecasts. We have no data on how many visitors would pledge.

| Scenario, per 1,000 visitors | Share who pledge | Average pledge | Gross | Net after 3% fee |
|---|---|---|---|---|
| Low | 0.5% | RM 10 | RM 50 | RM 48.50 |
| Middle | 2% | RM 20 | RM 400 | RM 388 |
| High | 5% | RM 40 | RM 2,000 | RM 1,940 |

Sponsor matching is excluded. Staff time to verify rescuers and receipts is not costed, and it would be the main real expense.

## Reliability

We compared the browser code with the notebook. On 200 real profiles the risk predictions match. On 30 real photos, headless Chrome and Python differed by at most 0.03 points out of 100 and gave identical tips. The page made no requests to other sites. The repository includes an automated browser check that uses synthetic photos, so it shares no competition data.

## Limitations

- The data is historical and from Malaysia. Other places and periods need retraining.
- Risk estimates may disadvantage pets whose profiles look like past long stays. Ranking should guide extra help, never remove it.
- Care costs need confirmation from local clinics.
- Rescuers are not verified, and nothing connects to PetFinder.my. No live data is read or scraped.
- We have not tested the page with real rescuers or donors.

## Next steps

Confirm costs with clinics, test with rescuers, then add rescuer verification and a licensed payment gateway.

## Code & Links

The code is released under the MIT licence and written documentation under CC BY 4.0. The notebook trains both models from the competition data and exports the browser artifacts.

- **Public GitHub Repository:** https://github.com/rishi12102005/petfinder-ai-fur-raiser-
- **Live Demo (GitHub Pages):** `[ADD_GITHUB_PAGES_URL]`
- **Public Kaggle Notebook:** `[ADD_KAGGLE_NOTEBOOK_URL]`
- **Demo Video (<=3 min YouTube):** `[ADD_YOUTUBE_VIDEO_URL]`
