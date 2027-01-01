# V6 dataset audit and offline retraining

## Scope and provenance

The pre-download inventory enumerated 230,691 files. It excluded version control, dependencies, Python bytecode, junctions and its own output directory. Windows denied access to 18 pytest/cache directories listed in inventory_summary.json. This is a file inventory, not a semantic review of every checkpoint or archive. All 162 inventoried CSV files passed a UTF-8 structural parse with consistent widths and no duplicate headers. Structural validation does not establish valid labels or reuse rights. The four Parquet footers were readable. Their 12,760, 49,036, 359,420 and 552,839 rows represent derived features or external shelter populations and were excluded from retraining.

All 10 cleaned tables matched the existing real_v2 manifest. All 82,696 listed image files passed SHA-256, dimension and Pillow verify checks. This verifies consistency with local manifests, not upstream authenticity. There were 96 distinct image hashes across dataset names and 53 across train/test split names. The counts can overlap. No raw files were rewritten. No test labels, synthetic outcomes or external shelter labels were added. The locked adoption cohort was excluded from model training and scoring. Structural and image integrity checks include source files outside the training pool.

## Sources considered

The [Kaggle adoption data](https://www.kaggle.com/competitions/petfinder-adoption-prediction/data) and [Pawpularity data](https://www.kaggle.com/competitions/petfinder-pawpularity-score/data) remain separate competition sources. Pawpularity is derived from profile traffic. Using final page views as predictors would compromise that task. Retain the original restrictions on reuse.

The first search pages for PetFinder and Pawpularity on Kaggle and Hugging Face returned 42 catalog entries with 39 distinct identifiers. The [Hugging Face benchmark](https://huggingface.co/datasets/multabench/core-img-cls-petfinder) cites the existing competition. [Shelter dogs](https://huggingface.co/datasets/meganariley/shelter-dogs), [Zenodo dog images](https://zenodo.org/records/6660349) and [GitHub competition code](https://github.com/shivamsouravjha/-PetFinder.my-Adoption-Prediction-) did not establish linked Malaysian engagement records. Searches including Figshare did not establish a usable, licensed, timestamped source of pre-outcome views, enquiries or adoption follow-up linked to these listings. This is not an exhaustive search of every private source. Repository listings were retained as metadata only.

Downloaded Department of Statistics Malaysia data licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include state-name harmonization, historical selection, log population, growth, missingness and fee-to-median-income features. [Population](https://data.gov.my/data-catalogue/population_state) uses 2000 and 2005 overall totals. [Historical income](https://data.gov.my/data-catalogue/hh_income_state) uses 2004 state medians. Labuan is explicitly missing. [Income and expenditure](https://data.gov.my/data-catalogue/hies_state) contained only 2022 and 2024 in the downloaded CSV and was excluded. These are retrospective releases, not verified point-in-time vintages. No demographic subgroups were used. Download URLs, sizes, retrieval times and SHA-256 hashes are in the source sidecars.

## Adoption

From 10,208 development listings, 86 sharing exact photos with another fold, excluded pool or dataset were removed. No photo-count discrepancies. The original pool had 942 missing names and 11 missing descriptions. Missing text became empty strings, whitespace was normalized and text converted to Unicode NFC. Rescuer and connected-component boundaries were preserved. Four folds with 10,122 total listings were scored. No threshold adjustment.

| Model | AUC | Accuracy | Precision | Recall | F1 | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean tabular | .69807 | .64572 | .65198 | .61728 | .63416 | .22037 | .01189 |
| Clean tabular plus DOSM | .69613 | .64058 | .64513 | .61668 | .63058 | .22072 | .01320 |
| Previous corrected ranking on matching rows | .73571 | .67576 | .67870 | .66117 | .66982 | .20818 | .00584 |
| Clean retrained ranking | .73548 | .67398 | .67729 | .65819 | .66761 | .20822 | .00646 |

Reject the DOSM features. State was already an input, so a state lookup supplies no new listing-level observations. The prior ranking model trained with a different pool. The difference cannot isolate a causal effect of cleaning. Retain the stricter exclusion for evaluation. Training refit the downstream models with cached vision features and did not retrain the image backbone. Legacy embeddings rely on historical ordering and presence checks. Exact overlap removal cannot resolve all near duplicates or establish full upstream independence.

## Pawpularity

All 9,912 resized RGB images matched the historical 336-pixel cache exactly and their labels matched the cached order. This does not independently authenticate encoder weights. Quarantining whole similarity groups around 96 shared images removed 1,933 rows, including both unusually large chained components. The model fit on 7,182 train plus validation images after validation selected alpha 1.5. No test records moved to training.

| Evaluation | Linear RMSE | Kernel RMSE | Kernel MAE |
|---|---:|---:|---:|
| Strict remaining 797 | 17.7101 | 17.5515 | 12.7894 |
| Original 2,644 sensitivity check | 15.6434 | 15.5351 | 11.2189 |

The previous kernel scored 15.5435 on the original 2,644. The small change does not demonstrate a meaningful improvement. The stricter subset has a different composition. Group chaining still needs independent duplicate review. No promotion.

## Reproduction

Run from the project root with Python 3.14 and the existing private inputs.

1. `python -m tools.v6_sources` inventories and retrieves the pinned snapshots on first use.
2. `python -m tools.v6_csv_audit` and `python -m tools.v6_integrity` check structure and manifests.
3. `python -m tools.v6_train` fits eight CatBoost fold models.
4. `python -m tools.v4_nested_rank --clean` refits the full adoption stack and saves out-of-fold predictions only.
5. `python -m tools.v6_paw` fits the kernel and stores its coefficients and IDs. Reuse requires the original frozen feature caches.
6. `python -m tools.v6_verify` replays the eight saved classifiers, verifies IDs and folds, recomputes metrics from saved ranking and kernel predictions and writes digests. The 38 artifacts are private under data/review/v6_sources. Eleven targeted tests passed across V4, V5 and V6.

The next data priority is consented, timestamped impressions, enquiries and true outcomes linked to the same population. Evaluate day-seven signals only for still-active listings at day seven. Keep later outcomes and final traffic out of training inputs. No live collection, publication or app change was made.
