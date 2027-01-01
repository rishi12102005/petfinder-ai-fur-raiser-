# Independent real-photo labels and held-out evaluation

Research date: 2026-12-20. Purpose: identify and acquire legally usable pet photos for a fresh,
independent evaluation of the four photo-tip labels (Blur, Occlusion, Info, Collage). This is for
the AI Fur Good competition prototype. No live PetFinder.my data was queried or downloaded.

## Finding

I found no public dataset that combines shelter-pet listing photos with human annotations for the
same four Pawpularity photo flags. Existing public blur/quality datasets either contain general
scenes, use a different definition, or do not have pet-specific labels. Therefore, a genuinely
independent pet-photo evaluation requires new human ratings. Automated labels, model predictions,
and synthetic corruptions do not qualify as independent ground truth.

The licensed Oxford-IIIT Pet dataset is acquired locally as a useful, clearly separated pet-photo
source. Its official test split is reserved for evaluation and has a prepared two-rater annotation
pack. The dataset contains species and breed annotations, but **does not** contain photo-quality
labels. No model training or evaluation on this new split has occurred yet.

## Source research

| Source | Evidence and license | Use decision |
|---|---|---|
| [Oxford-IIIT Pet, official VGG page](https://www.robots.ox.ac.uk/~vgg/data/pets/) | 7,349 annotated cat/dog photos across 37 breeds; official `trainval.txt` (3,680) and `test.txt` (3,669); CC BY-SA 4.0. Oxford notes copyright remains with original image owners. | **Acquired.** Test split only is reserved for new labels and final external evaluation. Keep attribution and share-alike terms; do not copy photos into submission. |
| [Taiwan Ministry of Agriculture Animal Adoption dataset](https://data.gov.tw/en/datasets/85903) | Official, daily updated animal adoption records with image fields; Open Government Data License v1.0. This is closer to shelter-photo domain than Oxford. | Strong candidate for a later training pool, subject to privacy minimization and image-rights verification. The local government API request failed during this research due TLS/connectivity errors; no Taiwan rows or photos were downloaded. |
| [VizWiz Quality Issues](https://vizwiz.org/tasks-and-datasets/image-quality-issues/) | 39,181 photos with crowd ratings from five workers for blur, brightness, framing, obstruction and rotation. | Annotation-only feasibility audit. No pet-specific usable subset; the quality page does not display a specific data license. Do not train on or redistribute these votes until terms are clarified. |
| [VizWiz Classification](https://vizwiz.org/tasks-and-datasets/image-classification/) | 8,900 images, 200 ImageNet categories and a page-level CC BY 4.0 notice. Its local ground-truth JSON also carries binary quality-flaw fields. | Audited the official category manifest and ground truth. There are **0 domestic dog/cat categories and 0 domestic pet images**. Fourteen images map to two wild-felid categories (lion and tiger). The separately published quality-vote CSV has 196,065 worker rows / 39,213 image IDs and **0 filename overlap** with the 8,900 classification images. No rows are eligible for pet-tip training. See `data/external/vizwiz_quality_metadata_v1/pet_subset_audit.json`. |
| [LIVE In the Wild Image Quality database](https://www.colorado.edu/lab/live/live-wild-image-quality-challenge-database) | 1,162 authentic mobile photos with a mean opinion score built from about 175 ratings per image. The source permits use with its full copyright notice and attribution. | Not used for pet-tip labels: no pet-specific target or four-tip taxonomy. Could only be weak, generic quality pretraining. |
| [AI Fur Good official page](https://www.petfinder.my/AIFurGood) | Competition page explicitly permits starter, external, and synthetic data and asks that the method/results be shown. | Oxford external data is directly relevant; cite its source and license in the writeup. |

The official Pawpularity definition describes Blur as noticeable out-of-focus/noisy imagery,
especially around the pet's eyes/face, and notes that `Eyes` is always 0 for Blur. That supports
using a separate Blur label and explains why this is a specific label semantics problem, not simply
generic aesthetic quality. See the [Kaggle data page](https://www.kaggle.com/c/petfinder-pawpularity-score/data?select=train).

## Current training and data-scrub result

The external-source audit did not yield any compatible, licensed pet-quality labels to add. The
cleaned Pawpularity data and synthetic quality set remain the only training inputs. The latest
completed model comparison is the nested three-fold group-held-out experiment in
`data/review/synthetic_quality_v2_nested/metrics.json`; it used inner grouped validation for epoch
and threshold selection and never used outer test groups for selection. Current real-only OOF macro
AP is **0.77484**. Broad synthetic augmentation at weight 0.05 scored **0.76813** (delta
**-0.00671**, paired group-bootstrap 95% CI **[-0.01929, +0.00588]**); Blur-only synthetic at
weight 0.20 scored **0.74558** (delta **-0.02926**, CI **[-0.04101, -0.01756]**). The evidence
therefore supports the real-only recipe; neither synthetic recipe is promoted. This does not
produce a fresh independent real-photo test score. The Oxford test images remain reserved until
human labels are collected.

The existing training corpus integrity verifier passed: 9,912 unique real rows, 9,912 near-duplicate
group records, all 10,240 synthetic files hash/decode verified, and zero source groups crossing
partitions. The new VizWiz metadata-only audit also found zero invalid category references. No
unlabeled external photo was assigned a fabricated quality target.

After the source audit, a separate full-data real-only candidate was fitted at
`data/review/full_real_tip_candidate_v1/`. It trained on all 9,912 verified real rows for 3 epochs,
the median best epoch selected in the three real-only outer folds (5, 3, and 2). The checkpoint is
17,022,647 bytes with SHA-256
`96080fba6f51b5aa205417a32878dba64227013634ba8a85bcd5f2351f2845ae`. This is a research artifact,
not a promoted app model. Its training loss is not reported as a performance metric, and no
in-sample score is claimed. A fresh independently labeled pet-photo test is still required before
any claim of external generalization.

## Acquired data and integrity checks

Local ignored folder: `data/external/oxford_iiit_pet_v1/`.

- Downloaded official image and annotation archives: 791,918,971 B and 19,173,078 B.
- SHA-256: images archive `67195c5e1c01f1ab5f9b6a5d22b8c27a580d896ece458917e61d459337fa318d`; annotation archive `52425fb6de5c424942b7626b428656fcbd798db970a937df61750c0f1d358e91`.
- Decoded all 7,390 JPG files. The official `list.txt` has 7,349 annotated IDs; 41 additional archive JPGs are not listed and are excluded from the label pack.
- The official test split has 3,669 IDs. There are zero exact SHA-256 and zero sampled-thumbnail cosine `>0.97` matches to Pawpularity training images.
- Seven near-duplicate pairs occur within the Oxford test split. The annotation templates select one image per such group, yielding **3,662 independent photo groups**.
- `acquisition_manifest.json` and `ATTRIBUTION.txt` retain source URLs, file hashes, license, split counts, and attribution. The data folder is ignored by Git and must stay out of `dist-submission/`.

## Human annotation protocol

Two raters must work independently and must not see model scores, one another's labels, or the
Pawpularity labels. Use the separate shuffled files `rater1_blind_unique_template.csv` and
`rater2_blind_unique_template.csv`. For each image, enter 0/1 for each flag, confidence 1 (low), 2
(medium), or 3 (high), and mark uncertainty where the image does not support a confident decision.

| Flag | Positive means |
|---|---|
| Blur | Pet image is noticeably out of focus or noisy, especially around the face/eyes. |
| Occlusion | An undesirable object blocks part of the pet. |
| Info | Custom-added text or labels are overlaid on the photo. |
| Collage | Multiple photos or a digital frame/combination appear in one image. |

Adjudicate disagreements without access to model predictions. Retain both original ratings and the
adjudicated label. Report per-label prevalence, positive and negative agreement, Cohen's kappa,
confidence distribution, and adjudication rate. If a label has fewer than 100 positives, report its
held-out AP with a group-bootstrap interval as imprecise and do not use it as a promotion gate.

The test set must remain untouched for training, augmentation, model selection, and threshold
selection. Any new training labels must come from the official Oxford train/validation split or a
separate licensed shelter-photo source. If the model is retrained on that data, evaluate the final
frozen model once on these 3,662 groups. Report this as external pet-photo generalization: Oxford
breed-site photos are not equivalent to current Malaysian shelter listing photos.

## Outstanding work

The new photo-quality labels are **not yet acquired**. They require two independent human raters
and an adjudicator. No public service was hired and no external message was sent. The local rating
templates are ready; after ratings are supplied, validate all IDs/domains, freeze the test labels,
compute reliability statistics, and only then train/evaluate the next model version.
