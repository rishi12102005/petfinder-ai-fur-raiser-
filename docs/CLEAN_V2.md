# Clean data copy, version 2 (December 30, 2026)

`python tools/build_clean_v2.py` writes `data/processed/clean_v2/` (private). Raw files are only read. Labels are
unchanged and no row is dropped. `changes.csv` lists every altered or flagged value and `manifest.json` holds hashes.

| Finding | Count | Action |
|---|---:|---|
| Second breed repeats the first | 1,510 listings | set to 0 |
| Missing name / description | 1,265 / 13 | empty string plus indicator |
| Breed belongs to the other species | 12 first, 3 second | flagged |
| No first breed | 5 | flagged |
| Same long description, different 30-day outcome (development only) | 48 groups, 180 listings | flagged, labels kept |
| Identical image in both competitions | 96 images (81 adoption train, 16 adoption test; one can be in both) | listed in `quarantine.csv` |
| Locked-holdout listings sharing a photo with development | 12 | reported; the holdout was already only exploratory |

Grouping by rescuer, photo and text gives 4,718 components from 4,755 rescuers, with no duplicate crossing a fold.

## Effect on the shipped profile model

`python tools/compare_clean.py`, 12,760 development listings.

| Folds | Table | ROC-AUC | Accuracy | Brier |
|---|---|---:|---:|---:|
| Rescuer | raw | 0.6942 | 64.37% | 0.22124 |
| Rescuer | clean | 0.6941 | 64.36% | 0.22126 |
| Rescuer, photo and text | raw | 0.6939 | 64.56% | 0.22141 |
| Rescuer, photo and text | clean | 0.6945 | 64.80% | 0.22125 |

No meaningful change; no interval was computed. The shipped model stays as it is.

## Do the other scores depend on the overlaps?

`python tools/leak_sensitivity.py` re-scores saved predictions without the 1,349 listings in components that span
more than one rescuer and the 66 listings with a photo also in Pawpularity (1,386 together). Nothing is refitted.

| Score | All | Without | 95% interval of the photo gain, without |
|---|---:|---:|---|
| 30 days, profile | 0.6942 | 0.7015 | |
| 30 days, small photo network | 0.7118 | 0.7184 | +0.012 to +0.022 |
| 30 days, closer check | 0.7192 | 0.7255 | +0.019 to +0.030 |
| 100 days, profile | 0.7546 | 0.7493 | |
| 100 days, with photo | 0.7712 | 0.7681 | +0.013 to +0.024 |
| 100 days, closer photo | 0.7791 | 0.7764 | +0.020 to +0.035 |

Pawpularity RMSE is 17.947 on all photos and 17.936 without the 96 shared ones. Scores move by less than 0.008 AUC
and every photo gain stays above zero. This does not show what a model trained without the overlaps would score.

## Lineage of the older derived tables

`python tools/check_lineage.py` (run once the folders became readable, December 30). `data/processed/cleaned_v1`
and `data/training_v2/real/tables` (used by V6 and V7) match the hashes in `source_manifest.json`. Against the raw
Kaggle tables they have the same IDs and columns. The only difference is outer whitespace trimmed from 144 training
and 7 test descriptions. Labels are unchanged. Image files were not re-hashed here, and the synthetic set in
`data/training_v2/synthetic_quality_v1` was not reviewed.

## Not checked

Temporary folders that refused access when listed, none deleted: `.audit_*`, `.pytest_*`, `.track_*`,
`.current_diagnostic_tmp` and several `data/review/pytest_*`, `cold_*`, `base1`, `release_check_*` and
`test_future_*` folders.
