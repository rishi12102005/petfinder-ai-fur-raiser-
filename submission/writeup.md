# AI Fur-Raiser: care sponsorships that run in the visitor's browser

## The problem

Donors need to know what their money supports. AI Fur-Raiser estimates a >30-day wait, turns profiles into editable care milestones and checks optional photos, all as a static browser app; images stay on-device. This is a contest entry, not an official PetFinder.my service.

## Model 1: long-stay risk

**Data:** 14,993 profiles from `petfinder-adoption-prediction`. **Target:** `AdoptionSpeed >= 3`, not adopted within 30 days.

**Validation:** five-fold `GroupKFold` keeps each rescuer's pets together. A separate 15% rescuer group was viewed twice during development; it is exploratory, not an untouched test.

| Model (development folds) | ROC-AUC | Brier |
|---|---|---|
| Constant guess | 0.488 | 0.250 |
| Logistic regression | 0.674 | 0.227 |
| LightGBM with TF-IDF columns | 0.685 | 0.224 |
| LightGBM | 0.691 | 0.222 |
| **LightGBM + text blend (shipped)** | **0.694** | **0.221** |
| Profile plus photo risk (cross-fitted) | 0.719 | 0.214 |

**Photo term:** cross-fitted on development rescuers, it added 0.025 ROC-AUC. No-photo listings use profile risk. Photo shifts never alter funding or sponsor order. The score assumes available photos are checked; repeated selection may overstate gains.

**Calibration** error is 0.011. The app rounds ("about 86%") and flags weaker subgroups.

**Error analysis (ROC-AUC):** dogs 0.690, cats 0.687, litters 0.683, injured pets 0.704. No-photo listings wait longer than predicted (71% vs 66%); the app warns users. At 50%, profile risk flagged only 56 of 622 long waits in solo kittens under four months.

## A second answer: still waiting after 100 days

On request, the app estimates waiting over 100 days (28% of listings), never changing goals or sponsor order. A rule set before the final run shipped photo terms only if their 95% rescuer interval over profile exceeded zero with no worse Brier.

| 100-day model (development folds) | ROC-AUC | Brier |
|---|---|---|
| Profile | 0.755 | 0.167 |
| With photo | 0.779 | 0.161 |

Do not compare with 30-day scores.

## Food budget per goal

We compared `1 + round(3 × risk)` against out-of-fold cut-offs, capped at four months (data ends at 100 days).

| Mean of three grouped development replays | Total budget | Long waits covered |
|---|---|---|
| Earlier rule | RM 5,586,760 | 35.5% |
| **Cut-offs (shipped)** | **RM 5,650,160** | **52.2%** |

Cut-offs used 1.1% more budget for 16.7 points more coverage. This does not show funding changes adoption.

## Does sponsor money reach need?

Out-of-fold funded pets that stayed >30 days:

| Pool covers | Random | Oldest first | Model risk |
|---|---|---|---|
| 5% of pets | 49.8% | 54.4% | **84.0%** |
| 10% | 49.8% | 57.1% | **81.5%** |
| 20% | 49.8% | 60.2% | **74.9%** |

A second replay uses app costs and fees across 1,825 RM 1,500 pools (~7 listings).

| Order | Money to long stays | Plans fully funded | Multi-pet need met |
|---|---|---|---|
| Shuffled | 54.8% | 4,015 | 21.6% |
| **Highest risk first (default)** | **67.8%** | 3,001 | 21.2% |
| Balanced risk and plan size | 67.2% | 3,533 | 16.4% |
| Risk per ringgit (optional) | 56.2% | 6,008 | 2.5% |

Balanced covers 310 more long-stay plans than risk-first (2,304 vs 1,994). None shows funding shortens stays.

## Model 2: photo check

**Data:** 9,912 `petfinder-pawpularity-score` photos and 12,469 development listing first photos. **Model:** PE-Core-B16 (Meta, Apache-2.0), frozen, as a 98 MB 8-bit ONNX file, with small linear heads for popularity, photo labels and the wait. Each split holds out a fifth of the photos and a fifth of the rescuers. PE-Core was picked from four screened encoders. We removed our earlier network, which started from ImageNet weights, and its DINOv2 and SigLIP2 teachers. PE-Core's authors state no ImageNet use; its data curation is not fully described.

| Model | RMSE | Spearman |
|---|---|---|
| Constant guess | 20.59 | |
| Ridge on pixel features | 20.56 | 0.039 |
| LightGBM on pixel features | 20.59 | 0.047 |
| **PE-Core with linear head (shipped)** | **17.61** | **0.476** |
| Kernel ridge head (not shipped) | 17.43 | 0.494 |

Pawpularity measures page views, not donations, so the app shows only low, typical or high (mean actual score 28, 36 and 53 on held-out photos).

**Unusual pictures:** a range check flags 1.0% of 22,381 held-out pet photos by design and all 120 generated non-pets. Real non-pets are untested, so it warns and hides the risk shift.

**Photo tips** (held-out):

| Tip | Precision | Recall |
|---|---:|---:|
| Collage | 0.92 | 0.81 |
| Text over the photo | 0.94 | 0.87 |
| Something blocking the pet | 0.84 | 0.69 |
| Pet small in the frame | 0.87 | 0.60 |
| Eyes not visible | 0.81 | 0.50 |

Face (0.77 precision) and blur (0.59) tips are off, under the 0.80 rule.

## Who pays, and how money reaches rescuers

Rescuers share milestone links (food, vaccines, deworming, sterilization, injury). Donors pledge RM 1–2,000; a simulated pool matches 50% (helped in a US study, [Karlan and List](https://www.povertyactionlab.org/print/pdf/node/1448?lang=en); untested here). Gateway fees come out first; the platform takes nothing.

**All money movement is simulated.** Illustrative fees use [Billplz Basic](https://main.billplz.com/pricing): 1.5% DuitNow QR (default), RM 1.25 FPX, 1.8% card, plus [RM 50 QR activation](https://main.billplz.com/terms). Default costs are editable assumptions; [SPCA Selangor](https://www.spca.org.my/what-we-do/spay-neuter/) lists RM 50 vaccination, RM 5 deworming, and RM 120 (cat) / RM 180 (dog) spay/neuter vs our RM 60, RM 5, RM 150 defaults. Demo pets are our own 3D models. Data: PetFinder.my Adoption Prediction and Pawpularity.

**Abuse safeguards:** input caps, header checks, pledge limits, and signed links that detect tampering and strip contact patterns. A person must review payouts if media shifts risk >10 points, the goal exceeds RM 2,500, or a serious injury is claimed. On 2,400 simulated listings, review caught >=99% of false media and litter claims (7.7% false alarms) but only 1.2% of false vaccination claims (~RM 111 each). Production needs a server and verified rescuers.

## Monthly cost per 1,000 active users, break-even

Proposed host: Cloudflare Pages Free (static bandwidth within fair use; [pricing](https://developers.cloudflare.com/pages/functions/pricing/)). Inference runs on the visitor's device. If 30% of 1,000 monthly active users check a photo, static traffic is about 35 GB.

| Visit | Uncompressed | Gzip estimate |
|---|---|---|
| Risk estimate, filters and pledging | 1.211 MB | 0.348 MB |
| Optional photo check, extra | 113.08 MB | 93.54 MB |
| 100-day outlook, only if asked | 0.54 MB | 0.07 MB |

**Two options** (1,000 active users, 30% photo checks, RM 20 DuitNow QR = RM 19.70 net):

| Option | Monthly infra | Net at 2% (20 gifts) | Break-even |
|---|---|---|---|
| **A: Browser ONNX · Cloudflare Free (judge demo)** | **RM 0** | **RM 394.00** | **0/mo** (3 for RM 50 QR activation) |
| B: Cloud API (RM 180/mo + RM 0.10/photo) | RM 210.00 | RM 184.00 | 11 settled pledges/mo |

B's prices are our assumptions. The cost of A falls on users: a first photo check downloads about 113 MB, so the app asks first and the risk estimate works without it.

## Possible income

Scenarios only ([M+R Benchmarks 2026](https://mrbenchmarks.com/website-performance/): 1.6% nonprofit conversion; not Malaysia).

| Per 1,000 visitors | Share who pledge | Average | Gross | Net, QR |
|---|---|---|---|---|
| Low | 0.5% | RM 10 | RM 50 | RM 49.25 |
| Middle | 2% | RM 20 | RM 400 | RM 394 |
| High | 5% | RM 40 | RM 2,000 | RM 1,970 |

Middle case: about 10 median care plans (RM 455) a year. Net deducts only the 1.5% QR fee (excluding activation, payouts, matching, domain, and staff).

## Reliability & limitations

On 200 real profiles, browser and notebook risks match. On 30 real photos, Chrome and Python differ by <= 0.04/100 with identical tips. Data is historical and self-reported, nothing connects to PetFinder.my, the app is English only, and no real rescuers or donors have tried it.

## Beyond Malaysia

We trained the task-specific models on historical PetFinder.my labels using pretrained photo encoders. We have no evidence of accuracy elsewhere. Other regions would need local validation of listings, breeds, care costs, language and payment assumptions. The host asks for adaptable tools: visitors can set their currency and local care costs. The State field, fees and payment rails stay Malaysian until retrained and replaced.

## Code, disclosure and links

Code is MIT (`LICENSE`), docs are CC BY 4.0 (`LICENSE-DOCS`). Claude Code, Google Antigravity and OpenAI Codex helped draft code, audits and tests. Run `python tools/verify_run.py data/review/pe_run` to check the saved development predictions locally.

- **GitHub repository:** link pending ([earlier repo](https://github.com/rishi12102005/petfinder-ai-fur-raiser-)).
- **Cloudflare Pages demo:** https://ai-fur-raiser.pages.dev
- **Public Kaggle Notebook:** link pending ([source](../notebooks/petfinder_fundraising_model.ipynb)).
- **YouTube video:** link pending (`submission/media/walkthrough.mp4`).
