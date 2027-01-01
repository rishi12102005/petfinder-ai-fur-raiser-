# Removing ImageNet-linked weights: comparison fixed before training (December 30, 2026)

Reason: the host requires commercially usable pretrained models, and it is not stated whether that covers training
data. The shipped small photo network starts from ImageNet-1K weights and learns from DINOv2, whose data seeds
include ImageNet.

| Option | Photo features come from |
|---|---|
| A | frozen PE-Core-B16 (no ImageNet use stated by its authors) with **linear** heads, penalties chosen inside each training fold |
| B | MobileNetV3-Large started from random weights, taught only by PE-Core, same epochs as the shipped network |
| B+A | B as the default check, PE-Core only when the visitor asks for the closer check |
| C | none: profile and text only (already measured: 0.694 at 30 days, 0.755 at 100 days) |

Same photos, folds and tip rule (precision 0.80 or better) as the shipped run. Measured on out-of-fold
predictions: Pawpularity RMSE and Spearman, tips that pass, unusual-picture check, 30-day and 100-day ROC-AUC, and
download size. A kernel-ridge score on PE features is reported as a ceiling only: it cannot ship, because it needs
every training vector in the browser.

**Choice rule.** B is eligible only if its Pawpularity RMSE beats the pixel-feature models on every fold and its
30-day gain over the profile model has a 95% rescuer-bootstrap interval above zero. Among eligible options, prefer
the higher 30-day ROC-AUC. Within 0.003, prefer the smaller default download. Report tips lost against the shipped
five.

Amended before any score from the new runs was read. These are development estimates on listings and photos that
have been reused many times. If A is chosen, its Pawpularity heads must be refitted and rescored on the browser's
quantised encoder before any figure is quoted.

## Results (December 31, 2026)

The scoring check first reproduced the published 0.712 and 0.771.

| Route | Pawpularity RMSE | Spearman | Tips passing | Made-up pictures rejected | 30-day AUC | 100-day AUC | Photo download |
|---|---:|---:|---|---:|---:|---:|---|
| Shipped now (uses ImageNet) | 17.95 | 0.450 | 5 | 99% | 0.712 (closer 0.719) | 0.771 (closer 0.779) | 21 MB (closer adds 98 MB) |
| A: PE-Core, linear heads | 17.61 | 0.476 | 5 | 100% | 0.719 | 0.779 | 113 MB |
| B: small network, random start | 19.61 | 0.298 | 3 | 36% | 0.702 | 0.763 | 21 MB |
| B+A | B's | B's | B's | B's | 0.702 (closer 0.719) | 0.763 (closer 0.779) | 21 MB (closer adds 98 MB) |
| C: no photos | none | none | none | none | 0.694 | 0.755 | none |

Comparing each option's default check (0.719 against 0.702), the choice rule picks **A**. Download is the total for a first photo check. B passes the letter of its gate (30-day gain 0.008, interval 0.005 to 0.011) but loses two
tips and most of the unusual-picture check.

A's 30-day and 100-day figures are the existing closer-check ones. Its Pawpularity, tip and picture-check figures come
from the PyTorch encoder and must be rescored on the browser's quantised encoder before they are quoted.

**Decision (December 31, 2026):** keep option A, not applied to the app.

## Implementation (December 31, 2026): option A goes into the app

The user asked for option A in the app. Fixed before any score from the browser's encoder was read:

- Heads are fitted on features from the shipped quantised encoder. Score and tip heads use L2-normalised features;
  the risk head keeps the raw features it was fitted on.
- Score penalty grid: 30 to 100,000. Tip penalty grid: 3 to 10,000. Both chosen inside each training fold.
- A tip under 0.80 precision is dropped, not retuned.
- The unusual-picture check is fitted on Pawpularity and listing first photos; its 99% threshold comes from held-out folds.
