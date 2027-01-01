# Evaluation and release notes

## Which number answers which question?

The profile model sets budgets and sponsor order. A visitor who supplies a usable image can see the standard adjustment. A separate opt-in runs PE-Core. The two photo scores measure potential performance if every available first photo is accepted. A visitor declining either check, an unusual image or a failed download can lead to a different mix. The browser keeps the last valid result.

The older fusion calculation set the image contribution to zero for 291 listings but still recalibrated their profile probability. The interface displays the original probability instead. Replaying that fallback on the 12,760 grouped development predictions gives 0.69417 profile AUC, 0.71176 standard AUC and 0.71924 PE-Core AUC. The corresponding Brier scores are 0.22124, 0.21597 and 0.21358. These are revised measurements of the existing weights. The historical notebook photo table is retained for comparison. Use its final section for the deployment calculation.

## Reproduce locally

1. Install the repository requirements, attach the two competition datasets and run the main notebook with a fresh PETFINDER_RUN_DIR. The final section uses the pinned PE-Core revision, exports its vision graph, computes the first-photo vectors and trains a rescuer-grouped risk head. Allow network access for pretrained weights or supply the pinned files in the local model cache. Use a clean output directory. Compare the printed encoder digest and validate any newly produced network before replacing a release.
2. For the existing private workspace only, run `python tools/append_closer.py --replay` to regenerate the final cell and refit from saved features. This updates the notebook, compares export parameters with the current head and marks the output as incremental. It cannot certify a fresh download or complete notebook run.
3. Run `python tools/audit_routes.py` to write aggregate scores and paired 99% bootstrap intervals to `data/review/route_audit`. The metric table separates young single animals and litters by species. Sampling keeps each rescuer together. A 0.50 classification threshold is illustrative. The food and sponsor policies use different decision rules.
4. Run `python tools/young_photo_experiment.py` on CUDA for the research comparison. All outer and inner splits group by rescuer. The binary and ordinal heads share fold-local profile training, scaling and percentile estimation. The ordinal head also receives a young-pet interaction, so the comparison measures both changes together. The older deployed replay has different upstream fits. Use the matched binary control to interpret the effect. Consider promotion only after a positive paired interval, at least 0.005 AUC gain, improved young recall, acceptable calibration and browser verification. Retain private predictions locally.
5. Run `python tools/verify_run.py data/review/student_run` for artifact and claim checks. Run the Chrome suite with `--real` for numerical agreement and with `--media` separately for fictional demo captures. The video renderer uses existing local narration recordings and checks the transcript before rendering.

## Remaining validation

The closer model now streams into the final network buffer and releases its worker after a result. Previous peak measurements predate that change. Report fresh cold and warm device measurements separately when available. The bandwidth calculator uses conservative raw file allowances. Its closer slider is a percentage of visitors who already check photos. The zero default models no optional checks.

Use the existing usability protocol on consenting users' devices. Include a cancelled download, no-photo prediction, a kitten with a low estimate, a high-cost litter and an exhausted sponsor pool. Record whether participants understand that the gift is simulated and that the closer estimate leaves funding unchanged. Do not count scripted tests as human participants.
