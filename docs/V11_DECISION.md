# Decision on a ten-point improvement

**Keep V9. Stop spending training time on variations of the same inputs until there is evidence of new predictive information.** The current evidence does not support promising a double-digit gain. It also does not prove a mathematical ceiling.

## What a win would cost

I interpret ten points as an absolute improvement on the same eligible population, at the same prediction time and coverage. Publication V9 using the available gallery reached 0.73128 ROC AUC, 67.40% accuracy, 67.89% precision, 65.60% recall and 66.73% F1 on 12,760 development listings. The browser profile and no-upload modes have different baselines.

* A ten-point accuracy gain means 77.40% rounded and 1,276 more correct predictions, net of new mistakes. That means eliminating 30.7% of the current 4,160 errors. If all the gains came from the two categories surrounding day 30, 1,276 of their 2,689 errors would have to disappear without any offsetting mistakes.
* A ten-point AUC gain means 0.83128. That requires a net improvement equivalent to ranking about 4.07 million more long-wait versus short-wait pairs correctly. Changing an alert threshold cannot do this.
* A ten-point gain across the other measures would require 77.89% precision, 75.60% recall and 76.73% F1 at the same operating point. For the earlier goal above 90% accuracy, errors must fall to 1,275 or fewer.

## Why I rejected the new model

I trained a two-stage survival model using nested rescuer-grouped training and the same duplicate-grouped outer folds as V9. It models survival beyond week one and conditional risk beyond day 30, with age and species interactions. I saved and reloaded the final estimator. The following are held-out fold results, not scores from running the final model on its own training rows.

| Publication model | AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| V9 | .73128 | 67.40% | 67.89% | 65.60% | 66.73% |
| V11 | .73138 | 67.37% | 67.70% | 66.00% | 66.84% |

**V11 corrected 88 mistakes and created 92. Both models missed the same 4,072 listings.** Even choosing the right binary prediction every time the models disagree would recover only 88 cases. A 500-draw paired rescuer bootstrap gave a 95% interval of approximately −0.09 to +0.10 AUC percentage points and −0.24 to +0.16 accuracy points. These are conditional on the saved predictions and do not include refitting variability.

## The apparent breakthrough that disappears at equal workload

For 9,788 listings in adoption-speed classes 2–4, V11's conditional week-one forecast raised recall from its own frozen 66.00% to 86.99%. It found 1,335 more long waits but issued 1,065 additional false alerts. Precision fell from 76.50% to 70.15% and specificity from 62.42% to 31.37%. The week-one condition was inferred retrospectively from time bins. No observed visits, replies or inquiries were available.

At the same 5,485 reviews, frozen V9 found 4,199 long waits and week-one V11 found 4,204. At 1,958 reviews the counts were 1,678 and 1,682. The conditional forecast improves absolute probability calibration, but its advantage for prioritization is small. AUC on these same active listings moved from .69173 to .69237. The paired 95% interval for the change was −0.17 to +0.32 AUC percentage points. Counting already adopted animals as successful day-seven predictions would inflate the result.

## What to change next, in order

1. **Capture opportunity and demand separately.** At publication, log timestamp, location, relevant competing listings, season, promotion allocation, verified availability, restrictions, fees, and prior shelter performance using only completed earlier windows. For the first seven days log impressions, placement, unique visits, verified inquiries, replies and elapsed reply time. A pet shown twice with no inquiries and one shown 2,000 times with no inquiries should not look identical. These are hypotheses to test. Future engagement is unavailable at publication.
2. **Fix outcome quality.** Record adoption date, last confirmed active time, withdrawal, transfer, relisting and unknown status using stable pseudonymous animal and shelter identifiers. Audit a stratified sample of the 4,072 shared mistakes, especially timing near day 30 and missed kittens. Distinguish label problems from genuinely unexpected outcomes. Do not silently treat missing tracking as zero or early exits as confirmed long waits.
3. **Run a prospective matched experiment.** Freeze V9 before observing engagement. Compare the frozen score, recalibration alone, exposure alone and the full engagement model on the same still-active animals. Keep publication performance separate. Reserve later shelters and calendar periods. Report clustered intervals, coverage, precision, recall and false alarms at fixed staff capacity. Reject a gain that disappears at matched coverage or comes only from comparing against an artificially weak baseline.
4. **Make the next investment conditional.** If exposure and inquiries add little, prioritize verified adoption barriers, availability and local demand. If the goal is more adoptions, separately randomize legitimate support such as better distribution and follow-up and measure actual adoption outcomes. Predictive accuracy cannot establish the effect of the intervention.

## What is ready and what is missing

Run `python tools/v11_survival.py` to reproduce the grouped experiment. Private outputs are under data/review/v11, including survival.joblib, metrics.json and oof.npz. capacity.json and intervals.json are supplemental analyses. V9 remains active.

The pilot can now freeze the local V9 scorer with `python tools/prospective.py freeze listings.jsonl frozen.jsonl --v9 --photos photos`. Use the original publication gallery named PetID-1.jpg onwards or omit the photos option for a profile-only cohort. Keep those cohorts separate. Store the local encoder revisions with each experiment. The fingerprint covers the project code and fitted estimators but not the full external encoder cache.

Supply tracking coverage as JSONL with one record per listing, for example `{"PetID":"P-001","complete":true}`. Set complete only when the entire first week was instrumented. Follow [the prospective protocol](PROSPECTIVE.md). Keep each generated roster next to its features so prior rescuers are excluded even if earlier animals lacked complete tracking. The evaluation now supports exposure ablation, clustered intervals and a saved engagement model.

No linked live Malaysian partner batch was present. That prevents quantifying the value of these signals or training a real engagement model. The 67 passing Python tests verify software behavior only.
