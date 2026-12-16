# AI Fur-Raiser: care sponsorships that run in the visitor's browser

## The problem

Rescuers pay for food, vaccines, sterilization and treatment for as long as a pet waits for a home. Sponsors have limited money, and a general donation request does not say which pet needs it or what it will buy. A fundraising tool for rescuers also has to cost less to run than it raises.

AI Fur-Raiser does three things for a pet profile:

1. Estimates the chance that the pet is still unadopted after 30 days.
2. Turns that estimate and the health fields into small care milestones that a donor can fund.
3. Checks an uploaded photo and suggests how to retake it.

It is a static web page with three views: rescuer, donor and sponsor. Both models run on the visitor's device, so there is no inference server and the photo is never uploaded anywhere.

## Model 1: long-stay risk

**Data:** 14,993 profiles from `petfinder-adoption-prediction`. **Target:** `AdoptionSpeed >= 3`, meaning not adopted within 30 days.

**Validation:** 5-fold `GroupKFold` on `RescuerID`, so one rescuer's pets never appear in both training and validation.

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Constant guess | 0.476 | 0.484 | 0.250 |
| Logistic regression | 0.652 | 0.649 | 0.233 |
| LightGBM with description TF-IDF | 0.688 | 0.684 | 0.223 |
| **LightGBM (shipped)** | **0.692** | **0.688** | **0.222** |

(The constant guess scores below 0.5 only because its value differs slightly between folds. Within each fold it is 0.500.)

Description TF-IDF did not improve the result, so the shipped model is the simpler one. The fold-to-fold standard deviation is 0.012.

**Calibration** matters here, because the probability sizes the food milestone. Expected calibration error is 0.010.

**Error analysis (ROC-AUC):** dogs 0.694, cats 0.679, litters 0.679, injured or unhealthy pets 0.729. Profiles with no description score 0.571, but there are only 13 of them, too few to judge.

An AUC of 0.69 is a moderate signal. It is useful for ordering many pets, not for judging one.

## Does it put sponsor money where it is needed?

A sponsor pool can cover only some pets. We replayed that choice on out-of-fold predictions and counted how many funded pets really stayed more than 30 days.

| Pool covers | Random | Oldest first | Model risk |
|---|---|---|---|
| 5% of pets | 49.7% | 53.8% | **84.0%** |
| 10% | 49.7% | 57.2% | **81.7%** |
| 20% | 49.7% | 60.3% | **75.6%** |
| 30% | 49.7% | 61.0% | **71.0%** |

This shows that the model targets long stays better than simple rules. It does not show that funding shortens a stay. The sponsor view applies the same ranking: it scores a list of invented pets and shares one pool among them, highest risk first.

## Model 2: photo check

**Data:** 9,912 photos from `petfinder-pawpularity-score`. **Model:** MobileNetV3-Small, pretrained on ImageNet and fine-tuned to predict Pawpularity and the 12 photo labels. Near-identical photos (26 pairs) were kept in the same fold.

| Model | RMSE | Spearman |
|---|---|---|
| Constant guess | 20.59 | |
| Ridge on 12 pixel features | 20.56 | 0.039 |
| LightGBM on 12 pixel features | 20.59 | 0.047 |
| **MobileNetV3-Small (shipped)** | **19.45** | **0.330** |

Pixel statistics did no better than guessing the average, so we dropped them. The network has a lower error than both on every fold.

The score is still weak. Pawpularity measures page views, not donations, so the score never changes a funding goal.

**Photo tips** are more reliable than the score for some labels. A tip is shown only if at least half of its warnings were correct:

| Tip | Precision | Recall |
|---|---|---|
| Text or labels over the photo | 0.84 | 0.75 |
| Collage | 0.83 | 0.77 |
| Something blocking the pet | 0.77 | 0.76 |
| Pet small in the frame | 0.72 | 0.65 |
| Eyes not visible | 0.54 | 0.68 |

Blur (0.43) and face (0.37) warnings were wrong too often and are switched off. The cut-offs were chosen on the same predictions, from the five fold models, so these figures are somewhat optimistic for the final model trained on all photos.

## Funding flow

1. The page builds milestones: food and shelter (one to four months, set by the risk estimate), then vaccination, deworming, sterilization and veterinary care where the profile calls for them.
2. A donor pledges any amount from RM 1 to RM 2,000. A pledge never exceeds what a milestone still needs.
3. An optional sponsor match adds 50%, up to the remaining need and what is left in the sponsor pool.
4. A 3% payment fee is deducted. The platform takes nothing, so 97% goes to the rescuer or shelter.
5. A ledger shows the pledge, match, fee and net amount.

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
| Risk estimate and pledging | about 0.5 MB | about 0.06 MB |
| First photo upload, extra | 18.7 MB | 7.3 MB |

For 1,000 first-time users who all upload a photo, that is at most about 19 GB. Free static hosting such as GitHub Pages, with a soft limit of 100 GB a month, covers this at no charge. It would cover about 5,000 first-time photo users a month even with no compression. The photo files are fetched only when someone uploads a photo.

GitHub Pages is suitable for this demo, not for taking payments. A production version needs hosting that allows commerce, plus a payment server.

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

## Code

The code is released under the MIT licence. The notebook trains both models from the competition data and exports the files the page loads.
