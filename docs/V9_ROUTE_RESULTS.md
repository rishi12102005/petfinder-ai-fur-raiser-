# V9 input and timing checks | December 28

## Decision

Use the new profile-and-text predictor for local V9 requests with no uploaded image. Keep the existing V9 gallery model when an image is supplied. The single-image retrain remains a candidate because its higher accuracy came with lower recall and F1. No model met the 90% targets. The server remains stopped.

## Paired development experiment

I retrained and scored 12,760 listings using the same five saved outer folds from clean_slate_survival, with rescuer and duplicate groups kept together and inner rescuer-grouped stacking. Each row was scored by a model trained without its outer fold. Missing and first-image conditions were simulated on the full development cohort. This is a stress test of input handling. The prevalence and outcomes of real users who decline uploads remain unknown.

| Training and input condition | AUC | Accuracy | Precision | Recall | F1 | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full gallery, all available images | .73128 | 67.40% | 67.89% | 65.60% | .6673 | .20966 | .01202 |
| Gallery model, first available image | .72567 | 66.90% | 66.81% | 66.70% | .6676 | .21169 | .01503 |
| Retrained for first available image | .72737 | 67.26% | 67.90% | 65.07% | .6645 | .21091 | .01346 |
| Gallery model, every upload absent and count forced to zero | .66195 | 49.95% | 49.89% | 99.86% | .6654 | .28013 | .21025 |
| New profile model, no pixels and declared listing count retained | .69294 | 64.33% | 65.35% | 60.47% | .6282 | .22144 | .01175 |

The old no-upload path conflated unavailable pixels with zero listing photos. It predicted a long wait for almost everyone in the stress test. The new path changes both training and input handling. Accuracy improved by 14.37 percentage points using unrounded values, while recall fell substantially. This finding does not imply a 14-point improvement over the default browser model, which previously reached 64.37% on different folds. The new branch still depends on an accurate photo count. An explicitly entered zero remains zero.

The profile model uses the same text encoder, vocabulary training and structured fields, without a visual prediction head. Local V9 remains opt-in and uses pretrained encoders. Both fitted candidate models passed serialization checks. Direct scoring of a fictional dog with a listed count of three returned 0.48316 with no image and 0.23694 with one image. These are functionality checks, not real-world performance measurements. The PowerShell wrapper flagged PyTorch's Windows redirect warning on stderr. Both results were parsed, validated and checked for a traceback.

## Shelter evaluation

The four-site rerun now omits the 30 days preceding the training cutoff, estimates breed priors from already matured windows, trains chronological static baselines, omits unverified intake-time measurements and preselects temperature scaling before final evaluation. Calibration also has a 30-day gap. The runner no longer generates fictitious click counts from unrelated image ratings. Day-seven ingestion checks verified event timestamps and duplicate IDs. The day-seven model uses observed survival to day seven and the original features instead of a fitted training prediction. None of the US datasets supplied day-seven engagement.

| Site | Day-zero AUC | Accuracy | Recall | Later-period ECE |
|---|---:|---:|---:|---:|
| Long Beach | .8397 | 75.03% | 74.15% | .0673 |
| Orange County | .8185 | 80.83% | 27.24% | .0338 |
| Irvine | .7199 | 75.40% | 8.17% | .0789 |
| Austin | .7701 | 69.27% | 65.77% | .1071 |

All four failed production approval. In particular, Irvine's 75.40% accuracy conceals very low recall. These are separate shelter tasks. Repeated animals, censoring assumptions and incomplete tracking remain limitations. No US result was substituted for Malaysian validation.

## Remaining evidence

The [PetFinder.my dataset](https://www.kaggle.com/competitions/petfinder-adoption-prediction/data) and [Austin shelter intake records](https://data.austintexas.gov/Health-and-Community-Services/Austin-Animal-Center-Intakes/pyqf-r2dc) do not supply a linked Malaysian cohort with verified seven-day exposure, inquiries, replies and later outcomes. The public search found no suitable replacement. No partner contact or external upload was made. The next evaluation needs prospectively frozen day-zero inputs, verified first-week events and observed outcomes after day 30. Follow docs/PROSPECTIVE.md and docs/partner_pilot. Keep the initial and follow-up forecasts separate.

## Reproduce

Run from the repository root with the existing private datasets and embedding caches.

1. Run `python tools/v9_routes.py` then `python tools/v9_routes.py --profile-only`. Results, out-of-fold predictions, single.joblib and profile.joblib are under data/review/v9/routes.
2. Run `python -m tools.run_track2_real_validation`. The corrected report is data/review/track2_temporal_v2.json. Historical reports are preserved separately.
3. Run `python -m pytest tests -q -p no:cacheprovider` using the system Python. All 65 tests passed, including the restored V8 helpers and three new temporal guards. The four Node entry points passed 18 tests. The static release verifier completed. A browser rerun was not performed during this stopped-server audit.
4. The local service needs both data/review/v9/adoption.joblib and data/review/v9/routes/profile.joblib. Public static deployment does not include Python inference. The newly fitted single.joblib is not active.
