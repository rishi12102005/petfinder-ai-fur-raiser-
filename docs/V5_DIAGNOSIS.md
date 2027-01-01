# V5 prediction diagnostics

Run `python -m tools.v5_challengers` after the corrected V4 experiment. Private results live in `data/review/v4_repairs/v5_adoption.json` and `v5_photos.json`. Nine targeted V4/V5 tests passed. No app changes.

## Adoption

The corrected model missed 3,302 of 10,208 development cases. Speed bins 2 and 3 accounted for 2,037 errors (61.7%). Even selecting the best threshold retrospectively on those scores reaches only 67.80% accuracy, or 66.93% when recall must reach 76.28%. This diagnostic in threshold_audit is optimistic and supplies no deployment threshold. Threshold changes cannot improve ranking.

Four rescuer-disjoint folds excluded fold zero. The positive outcome is AdoptionSpeed at least 3. A CatBoost challenger combined logits for speed at least 2, 3 and 4 with weights .2/.6/.2. It beat the binary tabular control on AUC (.7032 vs .6994) but trailed the corrected multimodal reference. Blending 20% ordinal logits with 80% reference logits shifted AUC .73666 to .73688, accuracy 67.65% to 67.59%, recall 66.28% to 65.93%, F1 .67125 to .66966 and ECE .00547 to .00976. Reject this blend. The next experiment needs genuinely new predictors. Collect day-zero availability and local demand, then compare a separate day-seven model using impressions and inquiries recorded before scoring on still-active listings with mature outcomes. Keep the populations and prediction times distinct.

## Pawpularity

The nonlinear ridge candidate uses an exponential similarity kernel over two unit-normalized frozen encoders. Validation selected regularization 1.5. On 2,644 reused test images pooled RMSE fell from 15.6439 to 15.5435, MAE from 11.3785 to 11.2378, equal-group RMSE from 18.1028 to 17.9453 and reserved RMSE from 17.2938 to 17.1375. The paired group bootstrap interval for RMSE change was −0.213 to −0.021. Two dominant groups and repeated evaluation limit interpretation. Mean error on actual scores of 70 or more worsened from −35.61 to −35.76. This diagnostic conditioned on outcomes cannot justify stretching all predictions.

Keep kernel.npz private. Inference also needs the original training embeddings in saved ID order. This is an offline experiment with no browser benchmark. Seek independent repeated ratings and exposure counts to separate photo appeal from visibility and assess reproducibility before targeting near-zero errors.
