# Fresh real-photo tip-label study

## Purpose

Create independent reference labels for the four real-photo tips (Blur, Occlusion, Info, and
Collage), then evaluate a new model on groups excluded from all training and tuning. The current
Pawpularity labels are useful as training labels but do not include annotator confidence or
adjudication, so their reliability cannot be estimated from the source table alone.

The label meanings follow the [official Pawpularity competition definitions](https://www.kaggle.com/c/petfinder-pawpularity-score/data?select=train). In particular, Blur means noticeably out of focus or noisy, especially around the pet's eyes and face. The source documentation says Blur-tagged examples have `Eyes=0`; reviewers should still score Blur from the image and must not use the other source columns.

## Status for the shipped photo model

The shipped student was trained on all 9,912 Pawpularity photos, including the groups this packet reserves. The study cannot give an independent score for that model. Use it only for a model that excludes the reserved groups from all training.

## Reserved packet

Run `python tools/build_tip_adjudication_packet.py` once. It creates `data/review/tip_label_study_v1/` and refuses to overwrite it.

- The script assigns whole near-duplicate groups to the reserved holdout before any new annotation.
- It selects up to 150 positive and 150 negative groups for Blur, and up to 100 positive and 100 negative groups for each other tag. The legacy labels are used only for rare-stratum sampling.
- The packet currently reserves about 860 groups / 870 photos; exact counts are recorded in `sampling_plan.json`.
- `blind_packet/annotation_workbench.html` shows a randomized alias, photo, and label controls. It does not display legacy labels, model predictions, or Pawpularity score. It works locally and stores progress in browser local storage.
- Each reviewer should use a separate rater code and export a separate CSV. Do not share the workbench's `internal_do_not_share/` files with reviewers.
- `internal_do_not_share/legacy_label_and_identity_key.csv` maps aliases to source IDs and includes old labels, image hashes, and group inclusion probabilities. `future_training_ids.csv` and `reserved_holdout_groups.txt` define what must stay out of future training.

The page uses local relative references to original competition photos; it does not copy or upload the photos. Keep the study files on the local machine and follow the competition data terms.

## Reviewer protocol

Two reviewers label every photo independently, in randomized order, without seeing the legacy label or each other's responses. For every tag choose **Yes**, **No**, or **Unclear**, record confidence (high / medium / low), and use notes for borderline cases. Do not force a binary label for an unreadable or ambiguous image. Apply these operational definitions:

| Tag | Mark Yes when… |
|---|---|
| Blur | The pet is noticeably out of focus or noisy, particularly around eyes/face; ordinary fur texture or motion in the background alone is not enough. |
| Occlusion | An undesirable object such as a hand, cage, or fence blocks a meaningful part of the pet. A normal collar or leash alone is not enough. |
| Info | Added text, labels, or a frame overlays the photo. Text outside the image in the listing is not relevant. |
| Collage | The image combines multiple pet photos or has a digitally added photo frame. |

After both files are exported, align by alias and calculate per-label agreement, positive agreement,
negative agreement, Cohen's kappa, and uncertainty rates. Report prevalence-sensitive measures
together; kappa alone can look low for rare tags. Send disagreements and either reviewer's
`Unclear` cases to a third adjudicator. Preserve the original two ratings, adjudication, confidence,
and reason; never overwrite one rater with the adjudicated value.

## Training and evaluation rules

1. Do not train, tune thresholds, choose checkpoints, or select recipes using any reserved group.
2. Use the remaining `future_training_ids.csv` rows and existing training labels for the next model.
3. Freeze model, threshold, and evaluation code before unlocking the adjudicated holdout labels.
4. Evaluate once on the reserved holdout. Since sampling is stratified using old labels, calculate design-weighted AP and threshold metrics using inverse group inclusion probability from the internal key; also report raw counts and unweighted results.
5. Use whole groups as the resampling unit for confidence intervals. Report per-tag results and uncertainty, not only macro AP.
6. Evaluate inter-rater reliability before claiming new ground truth. If reviewers disagree materially, adjudicate and document the ambiguity before any model conclusion.

The packet itself is not new ground truth. No retraining or fresh model score is valid until the two independent ratings and adjudications have been completed and the group holdout remains untouched.
