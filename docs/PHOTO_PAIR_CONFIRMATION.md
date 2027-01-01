# Photo model confirmation (2026-12-23)

Rules were fixed before training (`tools/gate_photo_pair.py`). The models were confirmed on new grouped splits
(seed 1223) of the same development data, not on unseen data. The 15% rescuer holdout was not used.

| Measure | Today's model | Two-network pair | Single student |
|---|---|---|---|
| Pawpularity RMSE (lower is better) | 18.042 | 17.899 | 17.947 |
| Spearman | 0.4465 | 0.4600 | 0.4556 |
| Photo-to-risk ROC-AUC | 0.7096 | 0.7129 | 0.7117 |
| Average precision, four core tips | 0.791 | 0.815 | 0.816 |

95% intervals of the RMSE change against today's model: pair -0.191 to -0.091, student -0.140 to -0.054.
The gate picked the student: it passes the same rules and its RMSE is within 0.05 of the pair's. The margin is
narrow (0.048). The gain is small. The face tip clears its precision rule for the student but finds only about
19% of cases, so a missing tip says nothing about the face.

The 19% face recall above uses this gate's 0.80 precision rule. The threshold saved by the run gives 0.69 precision and
0.49 recall, so the app shows no face tip. The blur tip (0.69) is off too.

## Shipped model: full notebook run

| Measure | One teacher alone | Student (shipped) |
|---|---|---|
| Pawpularity RMSE | 18.056 | 17.947 |
| Spearman | 0.440 | 0.450 |

Photo-to-risk ROC-AUC with the student is 0.711 (profile alone 0.694). The notebook uses its own splits. The student
RMSE matching the confirmation run's 17.947 is a coincidence: Spearman differs (0.456 there, 0.450 here).
