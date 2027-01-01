# V8 boundary and calibration experiments

Keep the existing app unchanged. Run python -m tools.v8_boundary. Private reports are in data/review/v8_boundary. Seventeen targeted tests passed.

## Real adoption data

On 10,122 V7 rows, a class-balanced logistic specialist trained on speed bins 2 and 3 used structured features and normalized pooled photos. Each fold excluded its own listings and rescuers. Only the original score controls the adjustment strength at prediction time. The model had no access to test speed labels. Rows were ranked separately within each fold for a 20% review budget.

| Metric | V7 | Specialist |
|---|---:|---:|
| Boundary AUC | .58480 | .58501 |
| Overall AUC | .73574 | .73469 |
| Accuracy | .67427 | .67111 |
| Precision | .67815 | .67559 |
| Recall | .65700 | .65184 |
| F1 | .66741 | .66350 |
| Brier | .20815 | .20853 |
| Calibration error | .00686 | .01191 |
| Detected among 2,025 reviews | 1,610 | 1,612 |

A small change in ranking at the review cutoff came with worse overall performance. Training on a narrower range of labels did not resolve the ambiguity.

## Real Pawpularity data

Calibration fit to 1,484 validation predictions from a 5,698-image fit favored expansion (slope 1.124), unlike the earlier diagnostic on the 797 strict test photos (slope .875). Applied to the refit model, RMSE increased from 17.551 to 17.747. Restricting the slope to at most one produced 17.591. That restriction was evaluated after seeing the first result. Neither calibration transferred. Reusing this split cannot establish independent performance.

## Synthetic day-seven fallback

No eligible linked Malaysian activity batch was found locally or in the renewed searches of Kaggle, Hugging Face and GitHub. The [competition](https://www.kaggle.com/competitions/petfinder-ai-fur-good) and [public project](https://github.com/yennle/PetFinder.my-Adoption-Prediction) did not establish a usable source. Search coverage is limited.

The simulation used 1,600 training and 800 later, rescuer-disjoint test listings. A simulated latent interest variable affected both inquiry probability and adoption outcome. AUC rose from .7223 to .7837 under that assumption. This checks that the pipeline can exploit a signal deliberately built into the simulator. It does not estimate real-world gains. No simulated records entered real model training. Independent timestamped day-seven events and mature outcomes remain necessary.
