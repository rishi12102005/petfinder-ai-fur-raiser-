# V7 feature corrections and matched evaluation

The original breed proxy classified domestic long- and medium-haired cats as purebred when no second breed was listed. Duplicate breed IDs also triggered a mixed-breed flag. The new schema records a single named breed without claiming pedigree, distinguishes repeated codes and retains the explicit mixed-breed code. It changes 376 mixed flags and removes 826 earlier positive pedigree proxies. Contact matching now uses boundaries to avoid matching hotel or years like 2018. Medical matching now covers injured and treatment. Contact and medical indicators changed on 636 and 222 rows respectively. Changed matches are not independently adjudicated labels.

The offline tabular control dropped from .69807 to .69595 AUC after these changes. The full retrained stack had the following outcomes across four folds on the same 10,122 V6 listings.

| Metric | V6 | V7 |
|---|---:|---:|
| AUC | .73548 | .73574 |
| Within rescuer AUC | .70731 | .70447 |
| Accuracy | .67398 | .67427 |
| Precision | .67729 | .67815 |
| Recall | .65819 | .65700 |
| F1 | .66761 | .66741 |
| Brier | .20822 | .20815 |
| Calibration error | .00646 | .00686 |

V7 corrected 132 errors and introduced 129. The paired connected-component bootstrap interval for AUC change spans −.00104 to +.00149 across 1,000 resamples of fixed predictions. Speed bins 2 and 3 account for 2,035 of 3,297 V7 errors. The corrections improve feature meaning but do little to distinguish listings around the 30-day boundary. Test timestamped demand and inquiry signals on a later cohort before promotion.

For Pawpularity, validation chose the original equal encoder weights and regularization 1.5 from nine settings. Strict RMSE remained 17.5515 and MAE 12.7894 on 797 images. No new evidence of improvement. This experiment does not resolve the duplicate-group review or missing exposure data.

Reproduce in order with python -m tools.v7_listing, python -m tools.v7_photo, python -m tools.v4_nested_rank --corrected and python -m tools.v7_compare. Private outputs are in data/review/v7. Thirteen targeted tests passed. No app or production model changed.
