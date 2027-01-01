# Day 30 routing

Run python -m tools.day30_routes to train and python -m tools.day30_predict listing.json [photos...] to score using local encoder caches. The optional --hazard model estimates conditional adoption by interval and multiplies survival probabilities. Direct classification remains the default. Eight fold models are private under data/review/day30_routes. Scores are out of fold, not independent measurements of the four-model ensemble.

On 10,014 real listings the direct gallery model reproduced .73703 AUC. The redesigned survival model scored .73687. In a stress scenario removing photos from 2,507 listings the previous zero-input path scored .69219 AUC, .63501 accuracy, .75265 recall and .06240 ECE. The new direct fallback scored .72830, .67046, .65612 and .00647 respectively. Recall decreased. The fallback decision was refined on this cohort and needs independent confirmation.

An explicit PhotoAmt of zero retains the original route because genuine absence carries information. On 246 such listings the dedicated profile model alone reduced accuracy from .7236 to .5854. Unknown counts without files, incomplete galleries and image read errors trigger the profile model. The unknown-count and read-error cases require independent runtime verification. The website still uses its existing models.

The public search found no eligible Malaysian event batch. See docs/partner_pilot/ENGAGEMENT_REQUEST.md for the unsent request. The earlier synthetic engagement experiment cannot establish a real-world gain.
## Refit drift audit

Run python -m tools.day30_drift after the refit. The saved scores cover disjoint rescuers and components. Previous studies examined these outcomes, so this remains retrospective. The three largest rescuers within each cohort account for 339/10,014 development rows and 988/2,387 comparison rows. AUC excluding each cohort's three largest rescuers was .7411 and .7390 respectively. Among the three largest it was .6471 and .6403. The share of listings in the two bins bordering 30 days also rose from 46% to 59%. Those categories overlap with high-volume rescuers. Their effects cannot be added or treated as causal.

The direct gallery model on 2,387 rows had AUC .70021, accuracy .63930, recall .62828, Brier .22089 and ten-bin calibration error .04269. Logistic calibration trained only on the 10,014 development predictions yielded .70021, .64055, .63082, .22061 and .03779 respectively. Subgroup calibration reduced recall to .62151. Use --refit --calibrate in tools.day30_predict for the optional direct gallery adjustment. The profile fallback retains its own scores. The saved-score evaluation does not verify raw browser inference.

The next independent sample should include consecutive listings across small and large rescuers with tracking coverage and 30-day outcomes. Report per-rescuer results and volume-weighted results before promotion. The engagement request still needs sender details and human verification.
## Rescuer and boundary weighting

Run python -m tools.day30_balance. The experiment reconstructed out-of-fold features on 10,014 training listings and reproduced the original gallery probabilities on 2,387 previously reviewed listings from other rescuers. Only the final logistic layer was reweighted. Rescuers with more than 25 records received a factor of sqrt(25/count). Training bins 2 and 3 received a factor of 1.5 in the boundary experiment. Weights were normalized to mean one.

| Variant | AUC | Accuracy | Recall | ECE | Hits in 477 reviews |
|---|---:|---:|---:|---:|---:|
| Control | .70021 | .63930 | .62828 | .04269 | 365 |
| Balanced | .70014 | .64097 | .63506 | .04107 | 364 |
| Boundary | .69994 | .63553 | .61558 | .03094 | 360 |
| Combined | .69985 | .63762 | .62066 | .02779 | 364 |

The top three rescuers remained near .640 AUC across all variants. Weighting changed the probabilities and decision cutoff behavior without improving overall ranking. Retain the control pending chronological evidence. Saved heads in data/review/day30_routes/balanced require the existing refit gallery backbone and scaler. The contact request remains unsent. No eligible dated Malaysian engagement batch was available.
