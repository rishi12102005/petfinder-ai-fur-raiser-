# External data audit | December 29, 2026

## Decision

Keep V9. The transfer experiment produced 38 fewer correct classifications. A ten-point accuracy gain on these 12,760 listings requires 1,276 additional correct classifications net. No run demonstrated that gain.

These are paired, ID-aligned, grouped out-of-fold development predictions for Malaysian listings using the V9 gallery route. They do not estimate performance on an independent future cohort. Positive means a long wait. Classification uses 0.50.

| Measure | V9 | Sonoma blend | Sonoma alone |
|---|---:|---:|---:|
| ROC AUC | .73128 | .73091 | .52628 |
| Average precision | .72525 | .72448 | .49789 |
| Accuracy | 67.40% | 67.10% | 49.47% |
| Precision | 67.89% | 68.28% | 48.79% |
| Recall | 65.60% | 63.45% | 28.47% |
| Specificity | 69.18% | 70.73% | 70.32% |
| F1 | .66725 | .65775 | .35956 |
| Brier score | .20966 | .20986 | .28712 |
| Log loss | .60720 | .60761 | .78636 |
| Calibration error | .01202 | .01428 | .18200 |
| TP / FP / TN / FN | 4171 / 1973 / 4429 / 2187 | 4034 / 1874 / 4528 / 2324 | 1810 / 1900 / 4502 / 4548 |

The external gradient booster learned from 7,415 eventual adoptions in Sonoma using species, age in months and black and white color indicators. The blend added 10% of the source log odds relative to source training prevalence to V9 log odds. No Malaysian labels fitted the external model. Its near-chance ranking on Malaysian data suggests weak transferable information in these shared fields. Shelter intake and online publication start different clocks. The experiment cannot separate differences in populations, selection and feature coverage or rule out other transfer methods. The small AUC difference alone does not establish statistical harm.

## Download and screening record

* [Sonoma County](https://data.sonomacounty.ca.gov/Government/Animal-Shelter-Intake-and-Outcome/924a-vesw) supplied 35,008 rows through the [CSV API](https://data.sonomacounty.ca.gov/resource/924a-vesw.csv?%24limit=120000). Of 26,187 rows in the downloaded [Kaggle mirror](https://www.kaggle.com/datasets/mexwell/sonoma-country-animal-shelter), 26,183 matched county impound IDs. Only county rows entered training.
* [ASU Dataverse](https://dataverse.asu.edu/dataset.xhtml?persistentId=doi%3A10.48349%2FASU%2FDQLNHM) supplied original workbooks and converted tables covering 1,978 dogs and 2,574 foster experiences. Original workbook MD5 values matched the publisher. Converted files differed, so the analysis used originals.
* [Dryad kennel behavior](https://datadryad.org/dataset/doi%3A10.5061/dryad.5n7p9) supplied metadata only. File requests returned HTTP 401 and 403. No records entered training.
* Hugging Face metadata for [dog images](https://huggingface.co/datasets/drzraf/petfinder-dogs), [Austin 90-day outcomes](https://huggingface.co/datasets/earino/factory-austin-animal-adoption-90d) and [adoption applications](https://huggingface.co/datasets/JordanClarke0602/Animal_Adoption_Application_LLM_Dataset) did not establish the required linked Malaysian histories. [PetRescue](https://www.petrescue.com.au/state-of-pet-adoption-platform-insights-2025-how-pets-find-homes) and [Adopt a Pet](https://adoptapetcom.zendesk.com/hc/en-us/articles/54553001824027-Where-are-the-adopters) provided platform context. No accessible source reviewed supplied the required linkage.

## Independent checks

Sonoma had 27,986 first cat or dog episodes, with 17,487 ambiguous outcomes excluded and 74 held out around the time boundary. Training used 9,185 earlier episodes. The 2025 onward test included 865 confirmed stays over 30 days and 375 early adoptions. Exclusions limit generalization.

| Sonoma inputs | AUC | Accuracy |
|---|---:|---:|
| Profile | .7185 | 64.92% |
| Intake | .7093 | 69.03% |
| Intake and historical activity | .7231 | 69.76% |

Historical activity predicted every case positive at 0.50, yielding zero specificity and matching majority accuracy. Historical recalibration still predicted all positive. A threshold of .89046 selected on earlier data restored 67.47% specificity with 60% recall and 62.26% accuracy. Among eventual adoptions, history scored .6982 AUC versus .6998 for profile. Among animals still present at day seven, the week model scored .7160 versus .7217 for history.

ASU yielded 1,188 eligible adopted dogs across 19 shelters. Total in-shelter days above 30 is a proxy that excludes time in foster care. Pooled leave-one-shelter-out AUC was .4491 using animal characteristics and .4683 adding shelter statistics. Accuracy was 44.11% and 48.49% against 53.45% positive prevalence. Neither model qualifies for deployment.

## Reproduction and next test

Retain the private snapshots in `data/review/public_dec29/` and the V9 predictions in `data/review/v9/routes/oof.npz`. Live county exports can change. From the repository root run

```powershell
python tools/sonoma_public.py
python tools/foster_public.py
python tools/sonoma_transfer.py
```

Inspect `metrics.json`, `foster_metrics.json`, `transfer.json`, `test.npz` and `transfer.npz` in the snapshot folder. Saved estimators are `sonoma.joblib`, `foster_proxy.joblib` and `source_only.joblib`. All three experiments ran and the existing Python suite passed 67 tests. These tests do not establish external validity.

Follow the [prospective protocol](PROSPECTIVE.md) and [V11 decision](V11_DECISION.md). Audit a sample of the 4,072 shared errors for missing outcomes and incorrect dates. Freeze publication predictions before outcomes arrive. Join Malaysian listing IDs to publication dates, first-week impressions, visits, inquiries, responses, confirmed placements and day-30 follow-up. Distinguish untracked events from zero activity. Compare day-seven predictions only among still-active listings against V9 on those same listings at equal review volume. Reserve a later period for evaluation and report rescuer-grouped uncertainty, calibration, precision and recall. A day-seven gain cannot be claimed at publication.
