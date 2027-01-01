# Strict real data refit

The local integrity replay passed 82,696 images and ten tables. See REAL_DATA_GATE.md for the 108 exclusions and the separate 797-photo evaluation. The held-out rescuer pool remained excluded. The 10,014 training candidates have four fixed outer folds. Audit fields and outcomes never enter predictors. The numeric and lexical features use clean_v2. The fixed text and photo embeddings come from the original ID-aligned caches and were not re-encoded.

The [Mendeley dog survey](https://data.mendeley.com/datasets/39975y2t8s/1), DOI 10.17632/39975y2t8s.1, version 1, CC BY 4.0, matched the publisher SHA-256. The 1,704 unique response tokens correspond to 971 distinct id values. Responses may share respondents. The derived table corrects one spelling and retains only aggregate counts. Personality or behavior led 627 responses, breed 497 and compatibility 238. This motivates collecting temperament and compatibility at listing time. The survey lacks corresponding Malaysian exposure and adoption dates. It contributed no labels. Raw files remain private. New public searches yielded no eligible linked engagement dataset.

| Same 10,014 listings | AUC | Accuracy | Precision | Recall | F1 | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous training pool | .73818 | .67765 | .68036 | .66673 | .67348 | .20738 | .00826 |
| Strict refit | .73703 | .67765 | .68021 | .66713 | .67361 | .20776 | .00815 |

The 1,000-draw paired component bootstrap interval for AUC change was −.00263 to +.00014, conditional on saved predictions. The original model trained with more rows. No reliable improvement emerged. Speed bins 2 and 3 still yield .58878 AUC. These are development results, not independent prospective validation.

All four saved models reproduced their predictions. Simulating unavailable photos for 2,507 listings by zeroing their visual vectors and photo counts lowered AUC to .69219 and raised ECE to .06240. Test a dedicated profile fallback before using gallery inference with missing images. The simulation retained real outcomes. No synthetic adoption labels were created.

Run python -m tools.real_data_gate, python -m tools.strict_real and python -m tools.strict_replay. The private data/review/strict_real directory includes the source metadata, aggregate preferences, four fold models, metrics, predictions, stress results and SHA-256 manifest. These models require the existing feature encoders. No deployment.
