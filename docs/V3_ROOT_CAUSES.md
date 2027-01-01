# V3 diagnosis and next experiments

**Keep V3 offline. First repair how photo groups are formed and how large rescuers are represented in validation.** The observed failures are concentrated. A new architecture alone would leave both measurement problems in place.

## 1. Pawpularity — investigate the two enormous similarity groups

The 2,644 test images form 697 connected components. Two contain 1,258 and 580 images, together 69.5% of all test photos. The largest training group has nine images. The large test groups include 100 and 46 reserved images, so the reservation policy draws both entire components into testing.

| Test population | Photos | RMSE |
|---|---:|---:|
| All photos, equal image weight | 2,644 | 15.65 |
| Two largest groups | 1,838 | 14.66 |
| Other groups | 806 | 17.70 |
| Reserved subset, overlapping the above groups | 854 | 17.33 |
| All groups, equal weight per group before square root | 2,644 | 18.10 |

**The grouping algorithm chains weak links.** Replaying the correlations inside each large component, SigLIP2 alone connects 1,209 and 566 photos at the .93 cutoff. PE-Core alone connects at most 18 and 14, and thumbnail similarity connects at most two in each. Across the three checks, only 0.315% and 0.641% of within-component pairs directly qualify. This shows chaining. It does not establish which pairs depict the same animal. The two groups should be audited before changing any split.

The test set also has fewer scores of 70 or higher than training (5.18% versus 10.21%) and lower target dispersion (17.52 versus 21.45). Lower RMSE on this population alone does not prove better prediction. Of squared error, 31.5% comes from 137 high scores, underpredicted by 35.8 points on average. The 1,179 low scores contribute 43.3% and are overpredicted by 11.1 points. These label-defined bins cannot be used as inference features.

**Next experiment.** Blindly adjudicate a sample of SigLIP-only links, especially bridges, plus exact duplicates, crops and similar-looking different pets. Use exact file matches and verified image matches as strong links. Require independent visual or geometric support for semantic-only links. Assess duplicate detection precision and missed copies before selecting rules, without looking at popularity labels. Keep reserved images and suspected copies quarantined. Never distribute a suspected duplicate across folds to get a nicer score. Freeze the revised group manifest, repeat evaluation under the original grouping as a sensitivity check and obtain fresh confirmation images for final claims.

Retrain all supervised stages inside the same grouped splits. Compare V3, frozen PE-L and SigLIP2 with equal training budgets. Report group and image RMSE, MAE, rank correlation, R², paired uncertainty and on-device latency. Test a distributional teacher with calibration by predicted decile and distill only if improvements survive quantization. Avoid global score stretching. The previous test increased RMSE. More exposure data could help popularity predictions, but its benefit remains unmeasured.

## 2. Adoption — address the 30-day boundary and high-volume rescuer shift together

| Platt3 population | Rows | Mistakes | AUC | Brier |
|---|---:|---:|---:|---:|
| Development | 10,208 | 3,332 | .7355 | .2082 |
| Confirmation | 2,552 | 934 | .6918 | .2235 |
| Three largest confirmation rescuers | 1,005 | 424 | .6300 | .2449 |
| Remaining confirmation rescuers | 1,547 | 510 | .7333 | .2096 |
| Largest rescuer alone | 459 | 228 | .5497 | .2725 |
| Confirmation speed bins 2–3 | 1,521 | 730 | .5449 | .2709 |

The three largest rescuers comprise 39.4% of confirmation but the three largest in development comprise only 3.3%. Pair-weighted ranking within rescuers drops from .7052 to .6193. The overall long-wait rate barely changes. Group mix and poor within-rescuer discrimination deserve attention before global class balancing.

The share in the adjacent speed bins rises from 45.9% to 59.6%. They contribute 78.2% of confirmation mistakes. Among the three largest rescuers, 786 listings fall in these bins and 385 are misclassified. These are overlapping failure modes. Outside the two bins the confirmation error rate is 19.8%, better than development's 23.6%. The overall drop cannot be explained by a single threshold.

**Next experiment.** Keep the original confirmation result in the record. On development only, repeat connected-component validation stratified by owner volume, species and label, plus a separate leave-large-rescuer-out stress test. Compare the original model with capped rescuer weights and a within-rescuer ranking loss alongside a calibrated 30-day classifier. Score row-weighted and rescuer-weighted results, precision at equal review volume and the worst large-group failures. Do not use future listing counts or identity as production shortcuts. Prior V11–V13 tests give little reason to repeat generic survival or specialist retraining without new features.

Audit date accuracy, relistings, multiple placements, withdrawals and delayed status updates for the existing blinded review cases. Seek authorized publication-time competition, promotion, availability and prior matured outcome data. Build a separate day-seven forecast from actual exposure, verified inquiries and response history. Only score listings still active at day seven. Keep these features out of publication scoring. Use a later independent cohort for promotion.

**Kitten alerts.** Keep the optional kitten threshold off by default. It improves recall to 37.5% but raises false positives to 22.27%. Calibrate by rescuer group with a safety margin and validate the upper bound on a new sample. The puppy threshold meets the observed limit but reduces recall to 28.95%. If review slots are scarce, compare detections per fixed number of reviews instead of forcing identical thresholds.

## 3. Coaching, quality and shelters

* Blur has no qualifying default threshold. Mark this as abstention and report coverage. Preserve the precision requirement. Collect independently reviewed pet-region blur, sharp eyes against blurred backgrounds, dark fur, motion and compression examples. Face recall of 29.8% warrants side-profile and partial-face annotations. Evaluate each tip's precision bounds, recall and coverage separately.
* PetOptics tests synthetic fidelity. For perceived quality, collect multiple blind ratings on real pet images, estimate agreement and test on unseen animals and cameras. Keep the proxy score labeled separately.
* Shelter V3 beats V2 on day-three AUC only. Compare both models and recalibrators using rolling, outcome-mature windows by site. Keep active-only scoring, measure Brier and reliability, and account for unresolved stays. Avoid choosing a different winner per day using the same test data.

## 4. Release decision

Freeze the validation design before optimization. Promote only on paired evidence against the current route on the same eligible population, with no material calibration, coverage or subgroup regression. Benchmark actual browser preprocessing and inference latency, memory and failure handling. No current result supports promising simultaneous double-digit gains.

Reproduce with `python -m tools.v3_error_slices` and `python -m tools.recheck_all123_v3`. These are diagnostic analyses of saved data. No model was retrained or deployed.
