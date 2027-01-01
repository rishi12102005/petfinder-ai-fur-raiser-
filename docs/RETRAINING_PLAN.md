# Data and retraining plan (December 20, 2026)

## Decision from the current evidence

The adoption model has modest discrimination (nested grouped OOF AUC `0.69296` for profile-only
risk). Its label is historical AdoptionSpeed, affected by listing exposure, adopter activity,
rescuer practices, and timing that the data does not fully observe. The raw data audit found no
invalid labels to remove. Fabricating adoption outcomes would teach the model invented correlations,
so synthetic profiles will not receive synthetic AdoptionSpeed targets.

The selected photo model is stronger than the old photo student (Pawpularity RMSE `18.0562`,
Spearman `0.440`) and its current photo-risk head has nested rescuer-group AUC `0.70753` with
profile fallback, versus `0.69296` profile-only. The image-tip task is the most defensible place
to test synthetic data because the transformation itself gives a known label. Current development
precision for the seven tips is at least `0.66`, leaving room to test blur, overlay, occlusion, and
collage recognition.

The [official AI Fur Good page](https://www.petfinder.my/AIFurGood) explicitly allows starter,
external, synthetic, or mixed data and prohibits querying the live PetFinder site. The additional real examples in this cycle will therefore
come from the existing licensed-for-competition starter dataset, not scraped listings. Oxford-IIIT
Pet photos have useful breed/segmentation annotations but no adoption, Pawpularity, or retake-tip
targets; adding them now would not directly test the chosen metrics. Use them only if a later
predeclared task needs pet localization and its license/attribution is recorded.

## Dataset versions and boundaries

1. **Real v2:** exact, scrubbed copies of the four competition tables plus the full real-image
   manifest from `data/processed/cleaned_v1/`. Include raw-source and clean-file SHA-256 values,
   target schemas, split membership, and licensing/provenance notes. Keep original photos in place
   and reference them by project-relative path. Do not distribute competition data.
2. **Synthetic quality v1:** generated from real Pawpularity *training* photos only. Each source
   image is assigned to one source-group split before any variants are made. Create one clean
   control and one variant of each labelable transformation: blur, opaque occlusion, information
   overlay, and collage. Keep all variants of a source in the same split; record source ID/hash,
   transform parameters, RNG seed, output dimensions/hash, and binary target. Never generate
   AdoptionSpeed or Pawpularity scores. Keep this dataset separate from real labels.
3. **Validation:** the dataset’s fixed 80/20 partition is for basic generator checks. Model
   comparisons use three outer folds over near-duplicate groups plus an inner group split for
   early stopping; no image or derivative from an inner-validation or outer-test source enters
   training. Human Pawpularity flags on outer-held-out real photos are the real-world metric.
   Synthetic held-out accuracy is a generator sanity check only and is never reported as
   real-world accuracy.

## Corrected next training plan

The first implementation exposed an evaluation flaw: `train_fit()` selected the best epoch on the
same real holdout later reported as final. Its AP and bootstrap interval therefore do not provide an
unbiased confirmation. The paired fits also shared initial weights and shuffle seeds but did not
reset the global RNG before each fit, so dropout randomness differed. Treat the current result as a
pilot/no-promotion signal; it cannot prove that synthetic augmentation harms or helps real tips.

Keep the datasets as built and run **three outer GroupKFold folds**, grouped by the saved thumbnail
cosine `0.97` near-duplicate groups. For each fold, use a separate inner group split of the outer
training groups for early stopping and threshold selection. The outer fold is evaluated once after
training and is never used to choose epochs, thresholds, or transforms. Score pooled out-of-fold
predictions and use a paired bootstrap over near-duplicate groups.

Compare three fits per outer fold (**nine fits total**):

| Recipe | Training data | Purpose |
|---|---|---|
| Real-only control | Real labels from inner-training groups | Measures the same four-tip task without synthetic additions. |
| Broad low-weight synthetic | Same real rows plus blur/occlusion/info/collage variants from inner-training source groups only; omit clean duplicates and use synthetic sample weight `0.05`. | Checks whether the earlier broad effect survives lower synthetic prevalence. |
| Blur-only low-weight | Same real rows plus only blur variants from inner-training source groups, weight `0.20` per blur variant. | Tests the one label with a meaningful positive AP delta in the pilot. |

The broad and blur-only recipes each add approximately 4% synthetic sample weight relative to the
real rows. Reset Python, NumPy, CUDA, model initialization, and data-loader RNGs before every fit;
use the same starting checkpoint and preprocessing within each fold. Synthetic variants from inner
validation or outer-test source groups are never used for training. Per-label precision/recall is
reported at thresholds selected only on the inner real validation groups.

**Promotion gate:** either candidate must improve pooled real-photo macro AP by at least `0.02`,
have a paired near-duplicate-group bootstrap 95% lower bound above zero, improve in at least 2/3
outer folds, and avoid any per-label AP loss greater than `0.02`. If neither passes, stop without a
final fit or app change. Expected runtime is about 60–75 minutes on the RTX 5050, based on the
observed 7-minute fits; record actual duration and memory.

Even a metric pass does not directly ship this standalone four-output model. It is not the current
multi-task app model, and the optional photo payload is already close to its size ceiling. A separate
integration stage would need a shared multi-task replacement/distillation, proof that Pawpularity
RMSE and adoption-risk metrics are preserved, payload review, Python/ONNX/browser parity, and the
existing browser checks. No promotion occurs before those gates.

## Integrity and management rules

- Write to a new versioned folder; never mutate raw or prior clean data.
- Validate schemas, dtypes/domains, IDs, labels, image decode, hashes, table/image joins, sample
  submission alignment, duplicates, and group boundaries before training.
- Quarantine invalid rows with explicit reasons. Do not impute targets or silently discard rows.
- Treat exact-image duplicates as one split group. The current manifest records 37 exact groups
  crossing adoption train/test and 96 between adoption and Pawpularity; inspect/group them when
  making any combined real-image split.
- Verify that synthetic outputs differ from their source where expected, retain a source link, and
  reproduce exactly from a stored seed and transform configuration.
- Store metrics, split IDs, environment versions, checkpoint hashes, and train/validation lineage
  alongside every fit. Promote only after the prespecified real-photo gates pass.

## Execution status

Both versioned datasets were built. Real v2 contains the verified clean tables, 82,696-photo
manifest, raw source hashes, and the Pawpularity near-duplicate groups. Synthetic quality v1
contains 10,240 verified images from 2,048 real training photos (clean plus four controlled
conditions), with 1,640 source photos assigned to training and 408 to validation. The four synthetic
conditions have equal counts and all variants stay with their source group.

### Corrected nested evaluation (2026-12-20)

The corrected run completed all nine paired fits in `data/review/synthetic_quality_v2_nested/`.
It used three outer GroupKFold folds over 9,912 real photos (3,304 per fold), with inner grouped
validation for epoch and threshold selection. Each group had exactly one role per outer fold;
all OOF prediction slots are populated and there are nine saved fit checkpoints. The output also
contains the initial weights, split lineage, OOF predictions, and full per-fit metrics.

| Recipe | Pooled OOF macro AP | Difference vs real-only | Paired group bootstrap 95% interval | Folds improved |
|---|---:|---:|---:|---:|
| Real-only | 0.77484 | — | — | — |
| Broad synthetic, weight 0.05 | 0.76813 | -0.00671 | [-0.01929, +0.00588] | 2/3 |
| Blur-only synthetic, weight 0.20 | 0.74558 | -0.02926 | [-0.04101, -0.01756] | 1/3 |

Neither candidate passes promotion. Broad synthetic reduces Blur AP by 0.03230 and Collage AP by
0.01494, despite a +0.02218 Info AP change. Blur-only reduces Blur AP by 0.13285. Its paired
bootstrap interval is entirely below zero. Fold deltas vary materially: broad synthetic is
[-0.03970, +0.01200, +0.01313], and Blur-only is [-0.01662, +0.01002, -0.02327]. The most
defensible conclusion is that these generated transformations, with these weights and this
auxiliary head, do not improve the real four-tip task. This does not establish that every synthetic
recipe is harmful, and it does not directly measure the shipped multi-task app model.

**Decision: no-go.** Keep the app model unchanged. Do not run a final fit or integrate this auxiliary
head. The next useful modeling action is to improve target quality and real-photo supervision for
Blur (the weakest AP at 0.5005) and evaluate any new recipe under the same grouped nested protocol.
Do not tune the recipe against these outer-fold results; treat them as consumed evaluation data.

### Follow-up real-label and preprocessing audit (2026-12-20)

`tools/audit_tip_labels.py` checked all 9,912 real Pawpularity training rows against the near-
duplicate manifest. All four targets are valid binary labels and every ID matched. Label prevalence
is Blur 7.04% (698 positives), Occlusion 17.20% (1,705), Info 6.12% (607), and Collage 4.96%
(492). Among 25 two-image near-duplicate groups, Blur and Collage labels agree in every pair;
Occlusion differs in two pairs and Info in one. This offers no direct evidence of Blur annotation
corruption, but near-duplicate agreement is not inter-rater reliability. Annotator identity,
confidence, and adjudication are unavailable. Blur also has a strong negative rank correlation with
the Eyes flag (-0.507), consistent with overlapping visual semantics; correlations do not establish
why a label was assigned.

An exploratory, three-fit real-only preprocessing ablation used the same folds, inner splits, and
seeds, changing only the image transform from the experiment's 224x224 raw [0,1] BOX resize to
torchvision's pretrained MobileNetV3 transform (resize 232, center crop 224, ImageNet mean/std).
Pooled macro AP was 0.76054 versus 0.77484 for the earlier control (delta -0.01430). Per-label
deltas were Blur -0.00841, Occlusion -0.01143, Info -0.02600, Collage -0.01135. Fold macro APs
were 0.75223, 0.77956, and 0.79113 versus 0.78624, 0.77709, and 0.78622. Since the outer photos
had already been inspected in the preceding study, this is exploratory only; it does not establish
that the standard transform is worse. It does show that normalization alone is not a demonstrated
fix. The separate report and checkpoints are in `data/review/photo_tip_preprocess_v1/`.

**Updated diagnosis:** the clearest supported limitations are sparse positive labels (especially
Blur), lack of annotator confidence/adjudication, synthetic-to-real transfer failure, and fold
variability. There is not enough evidence to call the labels invalid or scrub them. Next, improve
label evidence before a new tuned training cycle: obtain blinded second-rater/adjudicated labels for
a grouped, stratified sample (oversample Blur positives, include negatives and hard cases), record
confidence and disagreement, and reserve that newly labelled sample as an untouched confirmation
set. If new independent labels cannot be obtained, keep the current model and describe the four-tip
head as a limited prototype signal rather than claiming further accuracy improvement.

### Annotation packet prepared (2026-12-21)

Prepared `data/review/tip_label_study_v1/` with 854 reserved near-duplicate groups / 859 photos;
9,053 other rows are listed for future training. Sampling oversamples rare legacy-label strata,
but the blind workbench exposes only aliases, images, label controls, confidence, and notes. Legacy
labels and identity are kept in `internal_do_not_share/`; image files remain in their original
location. Exact design inclusion probabilities are in the sealed key for weighted evaluation.
The packet is described in `docs/TIP_LABEL_STUDY.md`.

No new reference labels have been collected yet and no training was started. Two independent human
ratings plus adjudication are needed before this can be called a fresh evaluation. The official
Pawpularity data provides the original four tags but not independent confidence/adjudication
records. Public pet datasets found in the scan offer breed/segmentation or automatically generated
quality flags, not directly aligned human labels for these four definitions, so they were not mixed
into this real-photo benchmark.

An initial ID-only paired run was marked provisional after the duplicate audit found five
near-duplicate groups crossing that split. The grouped pilot then used 7,957 real train photos and
1,955 held-out real photos, with 7,934 and 1,953 source groups respectively. The real-only control
reached macro AP `0.80753`; adding synthetic variants reached `0.81901` (+`0.01148`). Per-label AP
deltas were Blur `+0.04083`, Occlusion `+0.00727`, Info `+0.00206`, and Collage `-0.00423`. The
paired source-group bootstrap 95% interval was `[-0.00394, +0.02947]`. The gain gate failed, so no
confirmation fit or model promotion occurred. Because that same holdout selected the best epoch,
these scores are pilot evidence only, not an unbiased final comparison.

The synthetic candidate learned the generated conditions (synthetic held-out AP: Blur `0.987`,
Occlusion `0.824`, Info `0.898`, Collage `0.940`) but the gain did not transfer decisively to human
labels on real photos. At the fixed `0.5` threshold, Occlusion recall rose from `0.855` to `0.921`
while precision fell from `0.712` to `0.610`; Info recall rose from `0.872` to `0.928` while
precision fell from `0.813` to `0.758`. The generated conditions are balanced at 20% each, while
real tip prevalence is not, and their clean geometric artifacts do not match human-tagged real
photo issues. This is consistent with a synthetic-to-real prior/label-semantics gap, but the reused
holdout means it is not proven. Keep synthetic data as a controlled stress set; do not use its
synthetic scores to claim real-tip quality or replace the current app model. Full metrics and
checkpoints are under ignored `data/review/synthetic_quality_v1/metrics.json`.
