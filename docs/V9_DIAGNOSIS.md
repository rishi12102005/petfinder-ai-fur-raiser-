# Can V9 exceed 90% across the board?

**There is no evidence that a day-zero listing alone can deliver those results.** The current model cannot reach them by changing the cutoff. New observations could help, but the achievable ceiling is unknown. I would prioritize better outcome and engagement data before funding a larger neural network.

## What the numbers mean

The task is to identify listings likely to wait over 30 days. I checked 12,760 grouped out-of-fold development predictions against original labels. There are 6,358 positives and 6,402 negatives. A majority guess gets 50.17%, so overall imbalance does not explain the gap. These rows have been used for model comparisons repeatedly. They are not independent live validation.

| Measure | V9 | Interpretation |
|---|---:|---|
| ROC AUC | 0.72979 | Ranking performance across thresholds |
| Average precision | 0.72289 | Precision across recall levels |
| Accuracy | 67.34% | 8,592 correct, 4,168 incorrect |
| Precision | 67.83% | 4,166 true alerts, 1,976 false alerts |
| Recall | 65.52% | 2,192 long waits missed |
| Specificity | 69.13% | 4,426 correctly identified short waits |
| F1 | 66.66% | Balance between precision and recall |
| Brier / log loss / ten-bin calibration error | 0.21014 / 0.60822 / 0.01132 | Lower is better for each |

At this cohort size, exceeding 90% accuracy requires at most 1,275 errors, a net reduction of 2,893. Exceeding 90% recall requires at least 5,723 positives correctly flagged. At that exact count, exceeding 90% precision permits at most 635 false alerts. AUC above .90 is a separate ranking requirement. A score of .90 AUC alone guarantees none of the threshold metrics.

### Every score cutoff was checked

| Retrospective objective | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Highest accuracy | 67.36% | 67.88% | 65.48% | 66.66% |
| Highest F1 | 61.63% | 57.41% | 89.05% | 69.82% |
| Highest recall at precision above 90% | 51.74% | 90.32% | 3.52% | 6.78% |
| Highest precision at recall above 90% | 60.90% | 56.79% | 90.01% | 69.64% |

The high-precision setting flags only 248 listings, finding 224 long waits and missing 6,134. Scores at or below .10 or at or above .90 give 92.71% accuracy on 192 listings, just 1.50% coverage. This is unsuitable as a headline performance claim. These cutoffs were chosen with the answers visible, so treat them as diagnostic bounds for this fixed score vector only.

## Where performance breaks down

1. **Timing close to 30 days.** Categories 2 and 3 account for 6,211 listings and 2,692 errors, 64.59% of all errors. Their AUC is .5797, compared with .8509 for categories 1 versus 4. Even correcting every category 2 and 3 mistake while leaving all other predictions unchanged gives only 88.43% accuracy. The label groups hide exact adoption dates. The model sees no reliable history of how often the listing was shown, genuine interest, availability or the timing of responses. These are plausible missing factors to test, not proven causal explanations.
2. **Shared mistakes.** V9, the V4 reference, the browser closer check and scratch V10 all misclassify the same 2,828 rows at .50. Even an oracle choosing the correct binary vote whenever one exists reaches only 77.84% on these rows. An equal-weight probability average gives .7291 AUC, slightly below V9. A redesigned model with new inputs is not bound by that oracle result.
3. **Young pets.** V9 misses 81.51% of long-wait single kittens and 50.13% of long-wait single puppies. Kitten accuracy of 71.92% conceals this. Cat recall is 56.33% versus 71.99% for dogs. Evaluate age and species separately and measure false alarms alongside any recall gain.
4. **Model and app use different photo inputs.** V9 combines binary and five-class LightGBM models, TF-IDF logistic regression and linear heads for E5, DINOv2 and SigLIP2, then stacks rescuer-grouped predictions with logistic regression. The app uses the direct binary head. Validation included 9,956 multi-photo listings with first-photo and average embeddings. The local UI supplies zero or one photo and counts only the supplied image. On naturally single-photo listings AUC is .7097 and accuracy 65.58%. This is a different population and cannot quantify the loss from removing extra photos. The app defaults to the older browser model until V9 is selected.
5. **Validity of comparisons.** V9 fold AUC varies from .7104 to .7448. Grouping by rescuer helps, but does not guarantee duplicate isolation or future performance. US shelter scores belong to separate populations and training runs. The earlier cutoff audit identified 925 records whose follow-up crosses the training cutoff within 30 days. Refit with censored histories and independent calibration selection before trusting those results. CLIVE measures photo quality and cannot validate adoption risk.

## What I would do, in order

1. **Establish a trustworthy app baseline.** In tools/v9.py reproduce the exact app path on every validation listing using only the lead photo, the same image transforms and the same photo count. Compare full-gallery, first-photo and no-photo paths on the same IDs. Repeat with connected groups for rescuer, relisting and near-duplicate images. Compare each input family by dropping it and refitting inside identical training folds. Bootstrap paired changes by rescuer. Keep a new external period sealed.
2. **Collect the missing timeline.** Use the partner templates in docs/partner_pilot and the procedures in docs/PROSPECTIVE.md. Record publication time, active status, exact adoption date, withdrawals, transfers, exposure, unique views, verified inquiries, meetings, response latency, availability, changes in fee or medical readiness and concurrent local supply. Separate zero engagement from missing tracking. Use pseudonymous identifiers, document coverage and exclude future information. Validate listing status beyond day 30 before assigning a long-wait label.
3. **Build two independently evaluated forecasts.** At publication, use intake information, season, location and only matured prior shelter history. At day seven, update only still-active listings with the first week's verified exposure and engagement. Estimate daily or weekly adoption probabilities with a discrete-time survival model. Model transfers and withdrawals as competing outcomes where relevant. Compare against simple regularized logistic and boosted-tree baselines. Report day-seven gains against day-zero predictions on the same eligible animals, alongside full-population coverage. A later forecast cannot replace the day-zero score in reporting.
4. **Tune decisions separately from ranking.** Select calibration and risk thresholds on a dedicated earlier period. Test a second review for young pets and uncertain listings, tracking review workload, recall and precision. Keep uncertain cases in the denominator. Avoid fitting thresholds on the final test. Investigate whether changing the intervention changes the outcome.
5. **Decide whether 90% is defensible.** Freeze the model, code, encoders, thresholds and feature timestamps. Test on new shelters and later periods. Report ROC AUC, precision, recall, specificity, accuracy, F1, average precision, Brier, log loss, calibration, coverage and subgroup counts with clustered confidence intervals. Only claim sustained above-90% results if the relevant lower confidence bounds exceed .90 at the same operating point and intended coverage. If results plateau, use the model for prioritization and report precision at capacity. V9 currently finds 1,073 long waits in the top 1,276 scores, or 84.09% precision at 10% coverage.

## Reproduction

Run `python tools/v9_compare.py` and `python tools/v9_diagnose.py` from the project root. The private results are data/review/v9/comparison.json and data/review/v9/diagnosis.json. This audit did not retrain models, change app behavior, inspect protected test labels or collect new shelter observations.
