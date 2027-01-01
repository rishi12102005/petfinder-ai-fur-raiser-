# Real engagement data search and decision

The fallback is retrieval of real records. Do not generate substitute events. No simulation or training occurred in this search.

## Retrieved and screened

Fourteen first-page API queries across Kaggle and Hugging Face returned 70 distinct catalog identifiers. Search terms, responses, and hashes are under data/review/real_engagement_search. The two downloaded ZIPs were read without extracting or executing anything. Both stay private and excluded from training.

* [PetFinder tabular archive](https://www.kaggle.com/datasets/datuman/petfinder-adoption-tabular-only-tables) contains 14,993 train rows. Comparing PetID sets to the local raw table found 14,993 shared IDs and zero new IDs. A processed binary target cannot substitute for observed first-week activity. Do not merge it as new examples.
* [Malaysia externals](https://www.kaggle.com/datasets/takaishikawa/tak-petfinder-externals) has 15 state rows, 67 cat breed rows and 250 dog breed rows. These are lookup tables. The catalog license is unknown. No listing ID or activity time is available.
* The [Hugging Face benchmark](https://huggingface.co/datasets/multabench/core-img-cls-petfinder) references Kaggle. [Mendeley MHS](https://data.mendeley.com/datasets/6j4vh45f2p/1) measures behavior after adoption. The [Facebook engagement study](https://www.mdpi.com/2076-2615/14/22/3217) makes data available by author request and describes the need for matching shelter records. None established a usable Malaysian event and outcome panel. This search is not proof that no such data exists.

Repeat with python -m tools.real_engagement_search, then call inspect_archive in that module for each linked Kaggle slug. Inspection produces a SHA-256 and CSV column and row audit. Compare the train.csv PetID set against data/petfinder-adoption-prediction/train/train.csv. Do not publish rehosted records.

## Diagnosis and decision

V7 and V8 had AUC .5848 and .5850 respectively within the speed categories around 30 days. The specialist moved only two additional positives into 2,025 reviews and worsened full-cohort metrics. This supports a limit of the tested features and methods, not a mathematical ceiling. V8 synthetic gains follow from the assumed relationship between inquiries and outcome. They do not establish that this relationship holds in Malaysia. Photo calibration also changed direction between validation and testing. Final profile traffic would leak the target described in the [Pawpularity data specification](https://www.kaggle.com/competitions/petfinder-pawpularity-score/data).

1. Obtain a permitted direct export from PetFinder.my or a Malaysian shelter using docs/partner_pilot/VERIFICATION_REQUEST.md and the three day-specific templates. No outreach has been sent. If historic IDs cannot be linked, collect a new cohort and score each listing with the frozen baseline.
2. Preserve event times and verified monitoring coverage, including tracked listings with zero events. Remove repeated events and exclude incomplete tracking, bot traffic, outcomes recorded before day seven and post-cutoff activity. Keep open cases with insufficient follow-up censored. Require known outcomes by day 30 or confirmed follow-up through that date.
3. On the same active day-seven listings compare frozen day-zero scores, recalibration alone, exposure and full engagement using tools/prospective.py and tools/day7_engagement.py. Hold newer rescuers out by time. Compare paired AUC, accuracy, recall, calibration and detections at equal review capacity. No forecasts of gains before this test.
4. For photo recommendations collect position-controlled impressions and clicks using PHOTO_CTR_LOG_TEMPLATE.csv. Evaluate as a separate click-through task. Do not substitute those labels for Kaggle scores or use clicks unavailable when a photo is first submitted.
