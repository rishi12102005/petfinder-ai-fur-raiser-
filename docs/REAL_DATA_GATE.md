# Real data audit and training eligibility

Private outputs are in data/review/real_audit_dec30. Run python tools/check_lineage.py, python -m tools.v6_integrity, python -m tools.real_data_gate and python -m tools.real_missing_sensitivity in order with the cached inputs. The last command scores existing tabular models. No new production fit was made.

## Malaysian records

All 82,696 image files and ten tables matched the recorded digests. Three clean_v2 source files and four outputs matched their manifest. These checks establish consistency with recorded copies. The historical competition restrictions still apply. Image integrity does not prove that annotations or identities are correct.

Clean_v2 normalizes text and clears 1,510 repeated secondary breeds. We preserved 2,233 locked listings outside the development pool. The newly checked pool starts with 10,122 V6 listings. Rechecking against the stricter clean_v2 groups revealed 92 rows in components crossing fold boundaries, five long-text overlaps, three exact-photo overlaps and 13 unknown or inconsistent breed records. These flags overlap. Excluding 108 distinct rows leaves 10,014 in folds of 2,515, 2,521, 2,523 and 2,455. This is a conservative research subset. Rare breeds and difficult cases may be underrepresented. No conflicting outcome flag was used to select training rows.

Use adoption_numeric.csv joined by PetID to adoption_targets.csv. Keep identifiers, fold, component and outcomes out of predictors. Rejoin text by ID only from clean_v2. Regenerate all fold estimators on this subset before comparing them. The prior matched results describe an earlier population. Photo_table.csv preserves the V6 grouping with 5,698 training, 1,484 validation and 797 evaluation images. The previously flagged large similarity groups remain unresolved.

## New external source

Downloaded the [City of Bloomington Animal Shelter Animals](https://data.bloomington.in.gov/dataset/Animal-Shelter-Animals/up5q-gxym) dataset through its public CSV API. The responses and source sidecars contain retrieval timestamps, URLs and SHA-256 hashes. The 29,371 IDs are unique. All movement dates and types are empty. No first-week engagement is recorded. The metadata did not identify a license. The scrubbed intake file excludes names and post-intake events and is quarantined from training. The [Kaggle photo task](https://www.kaggle.com/competitions/petfinder-pawpularity-score/data) derives scores from page traffic. Substituting final traffic for historical engagement would leak outcome information. The additional public searches yielded no verified linked Malaysian events.

## Synthetic fallback and next decision

Simulated missing names and descriptions on the retained real rows with V7 tabular fold models. With 0%, 25% and 50% masking probabilities, AUC was .69555, .69260 and .68475. Calibration error was .01153, .01334 and .01842. These are sensitivity measurements using previously fitted models. Synthetic inquiries cannot establish the relationship to actual outcomes. No invented labels were added. Obtain verified event coverage and dated outcomes using docs/partner_pilot before estimating day-seven gains.
