# Remaining limitations and evidence

Run `python tools/diagnose_kittens.py` from the repository root with local development artifacts. The analysis uses 12,760 out-of-fold listings grouped by rescuer. A positive means AdoptionSpeed 3 or 4. All counts refer to listings. No holdout access or model fitting is needed. For the age and species breakdown see `tools/audit_routes.py`. These are descriptive comparisons on reused data.

Follow-up experiments, reserve comparisons and implementation status appear in [RESULTS.md](../RESULTS.md#december-25-follow-up).

## Why the estimates miss long waits

At 50%, PE-Core misses 2,270 positives. Pets under four months account for 1,630 (71.8%). Individual puppies contribute 590, individual kittens 547, cat litters 325 and dog litters 168. Recall respectively is 49.4%, 12.1%, 29.5% and 68.7%. Target both the number of misses and the worst recall.

Among 2,051 single kittens, 622 waited over a month (30.33%). The profile average is 29.84% and PE-Core averages 30.06%. Inflating every estimate would worsen that agreement. Group averages can hide errors within score bands.

| Single kitten estimate | AUC | Average precision | Median for long waits | Median for shorter waits | Recall at 50% |
|---|---:|---:|---:|---:|---:|
| Profile | .6163 | .4207 | 31.16% | 27.14% | 9.00% |
| Standard | .6538 | .4585 | 32.29% | 26.16% | 11.09% |
| PE-Core | .6648 | .4719 | 33.29% | 26.70% | 12.06% |

The positive median is well below 50%. Even with photos, the model ranks a random positive above a random negative only about two thirds of the time, counting ties at half credit. PE-Core AUC is similarly weak for other young pets (.6683), versus .7139 for older pets. Other young positives have a much higher median score (49.97%), explaining much of the recall gap. Of the 547 missed kittens, 544 had a photo. Within photo-bearing kittens alone, AUC rises from .6036 to .6548. Fixing missing inputs alone has little scope to recover these misses.

| PE-Core review trigger | True positives | False positives | Misses | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| 50% | 75 | 42 | 547 | 64.1% | 12.1% |
| 40% | 188 | 180 | 434 | 51.1% | 30.2% |
| 30% | 382 | 543 | 240 | 41.3% | 61.4% |

Reducing the trigger from 50% to 30% adds 808 reviews for 307 additional positives. This changes workload and error costs without improving ranking. These triggers are hypothetical. No threshold was fitted or deployed.

## What the website does

`app/src/main.js` shows the photo result separately. `app/src/fundraising.js` uses the profile probability for urgency (40% and 65%), extra food months (strictly above 39%, 51.5% and 63%) and default sponsor ranking. Thus even perfect photo recognition alone would leave the automatic plan unchanged. Keeping photo access from deciding funding is deliberate.

* Only 137 of 622 long-wait kittens reach medium or high urgency. Only 14 reach high.
* The one-month plan covers 1,726 kittens. Of those, 476 waited longer (27.58% observed against 26.46% predicted). That is 76.5% of long-wait kittens assigned just one month. Other young pets contribute 556 additional long waits in the one-month band, older pets 267. Duration beyond day 30 cannot be priced exactly from the binary target.
* The no-photo group overall has a different issue. Its average prediction is about 66% versus 71% observed across 291 listings, despite high recall. Estimate uncertainty by rescuer before changing calibration.

## Priority actions

1. Test a separate contingency review for young one-month plans. Compare with existing warnings and a fixed-budget reserve using identical pools, including no-photo listings. Measure extra long waits covered per RM, false alerts, displaced plans, litter coverage and rescuer workload. Set acceptable trade-offs before evaluating new data. Preserve the displayed probabilities.
2. For prediction, compare age/species interactions and multiple-photo summaries with current features under identical nested rescuer folds. Check whether listing-time exposure or local demand history can be collected legitimately and consistently at inference. Exclude future views, edits and outcomes. These are hypotheses. The data do not establish why individual adoptions took longer. Changing the head on frozen features already produced negligible overall gain and worse ordinal young recall.
3. Report age/species average precision, calibration by score band, recall at fixed review capacity, overall AUC and Brier with paired rescuer intervals. Confirm on fresh rescuers from a later period. The old holdout was consulted twice and repeated development comparisons can favor noisy winners. Historical Malaysian listings cannot establish present-day results elsewhere.

## Other unresolved limits

| Area | Evidence and next decisive check |
|---|---|
| Popularity and photo advice | Popularity RMSE 17.95 and rank correlation .450 measure a separate task. Face and blur precision .69 fails the .80 criterion. Keep disabled. Review errors on independently labeled photos, especially eyes and framing where recall is .55 and .59. Repeated scoring of 24 generated negatives cannot establish rejection of real non-pet uploads. |
| Website speed and memory | The optional encoder adds about 98 MB raw, 89.57 MB gzip. Even at 10 Mbps that compressed transfer alone takes about 72 seconds ideally. Local 4.2-second checks omit real WAN conditions. Streaming removed a duplicate buffer, but earlier peak increases reached 611 MB. Recheck cold and warm physical phones, cancellation and recovery at an authorized measurement time. |
| Reproducibility | Cached replay verified the encoder hash and probability drift below .000063. A clean run must exercise weight retrieval, image decoding, feature extraction, training and export from scratch. Verify outputs and browser parity in the intended environment. Hosted CI and Kaggle execution remain unverified. |
| Usability and impact | Windows Chrome automation cannot show comprehension. Test with consenting rescuers and donors, including the two percentages, a missed kitten, a cancelled download and exhausted funds. Simulated funding replays cannot demonstrate donations or shorter stays. |
| Operations | Browser-only pledges and rate limits cannot enforce shared balances or verify identity. Real transactions require authenticated server records, payment reconciliation and abuse controls. Keep the competition demo simulated. |
| Publication | Verify or replace Max's portrait and refresh dependent media if changed. Check narration rights, historical attribution omissions and public artifact contents. Hosting, video upload and submission remain separate external actions. |

See [RESULTS.md](../RESULTS.md) for experiment comparisons, runtime history and simulation assumptions.
