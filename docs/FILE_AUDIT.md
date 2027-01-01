# AI Fur-Raiser file and bottleneck audit

> **Status, December 26, 2026.** Shipped run: `data/review/student_run` (RMSE 17.95, Spearman 0.450, photo-risk AUC 0.7118 standard and 0.7192 optional, five photo tips with precision of at least 0.80). First load 1,154,725 B, within the 1.2 MB budget. The app has five views (Start, Help a pet, For rescuers, For sponsors, Running costs) and is English only. `improve4_fp16`, `unified_v3` (withdrawn) and `unified_v4` (rejected) are historical only.

> History, December 19. It describes the earlier photo model and interface; `HANDOFF.md` gives the current state.

This audit covers the working tree, refreshed December 19, 2026. Raw competition data is
local and ignored by Git. Its files are checked by type and aggregate integrity;
the data is not reproduced here. The working tree already contained substantial
uncommitted changes when this audit began.
The frozen text screen used the [Apache-2.0 multilingual MiniLM model card](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
at a pinned revision.

## Measured state and causes

| Area | Evidence | Assessment |
|---|---|---|
| Long-stay risk | `full2` grouped development AUC 0.69384, Brier 0.22128; larger text vocabulary AUC 0.69431; ordinal classifier AUC 0.69372; frozen multilingual encoder blend AUC 0.69311 | Text-capacity, pretrained sentence representation, and target-form changes have not met the +0.005 AUC promotion gate. The label is a coarse historical adoption outcome, and many important influences on adoption are unobserved. |
| Rescuer grouping | 14,993 listings, 5,595 rescuers; 3,783 have one listing; 4,649 have a single observed risk class | Grouped validation is necessary. Small or single-class rescuers make individual rescuer estimates unstable. |
| Photo signal | 341 zero-photo listings have 72.4% long-stay rate versus 49.7% overall | Photo count is predictive but may reflect listing effort or other confounding. Changing a count in the UI must not be presented as changing adoption causally. |
| Photo popularity | Target standard deviation 20.59; selected FP16-storage MobileNetV3-Large RMSE 18.056, Spearman 0.440; prior Small RMSE 18.413; offline teacher about 17.2 | FP16 passed grouped metric and Chrome parity gates (0/39 tip mismatches; max real-photo gap 0.0168) and is promoted. Optional photo download is 20.99 MB, within the revised 21.1 MB target. Page-view popularity is a weak proxy for fundraising or adoption. |
| Extracted input integrity | 173,794 files decoded/parsed successfully: 82,696 JPEGs, 91,083 JSON files, 15 CSVs | The removed source ZIP prevents byte-for-byte archive comparison. There are 80,690 unique JPEG byte strings and 89,323 unique JSON byte strings; exact image overlap by dataset split is assessed separately. |
| Exact image overlap | 1,662 repeated JPEG copies in adoption train; 211 in adoption test; 80 unique images shared by adoption train and Pawpularity train; 37 shared by adoption train/test | Pawpularity train itself has no exact duplicate copies. The photo pipeline filters look-alike adoption images against Pawpularity images. |
| Photo-risk copy sensitivity | 111 unique adoption-train images occur across rescuers; 52 development first photos had an exact copy in their fold's other-rescuer training set | Removing those 52 rows changes measured photo-risk AUC gain from +0.01047 to +0.01036. Exact-copy leakage does not explain the observed gain, but future image folds should group copies by content. |
| Evaluation | Former 15% rescuer group was viewed twice | It cannot be described as a final untouched test. New independent labelled data is needed for a fresh generalization claim. |
| Product | Payment and match are simulated; no user pilot or live recipients | Impact, conversion, reviews, fraud protection, and margin remain unmeasured. No real donation outcome can be inferred from the replay. |
| Submission | Writeup is within 1,500 words; local walkthrough is 161.9 seconds (under 180 seconds) | Existing public GitHub repository is stale relative to this local tree. Static judge demo hosting, public Kaggle run, video upload, and final submission remain pending. Competition-only prototype; no real service or payment flow is deployed. |

## Source and configuration files

| File | Role and assessment |
|---|---|
| `.gitignore` | Excludes private datasets and generated local material; check before publication that new caches remain excluded. |
| `.github/workflows/validate.yml` | Runs app and model checks; optional Cloudflare Direct Upload depends on configured secrets and an existing Pages project. Not yet exercised on the public branch. |
| `LICENSE` | MIT code license. Documentation states CC BY 4.0, which should be made explicit in the published package. |
| `requirements.txt` | Exact Python and CUDA package pins improve reproduction on the recorded machine; Kaggle compatibility and public notebook runtime still need a clean run. |
| `README.md` | Explains setup and deployment; update public URLs after publication and report the actual Kaggle runtime. |
| `HANDOFF.md` | Operational history; contains exploratory former-holdout scores that must stay labelled exploratory. |
| `PROGRESS.md` | Experiment ledger; same former-holdout caveat, plus old run notes retained for traceability. |
| `notebooks/petfinder_fundraising_model.ipynb` | Canonical data, feature, grouped-validation, teacher/student, funding replay, and export pipeline. Data split comment still refers to a locked holdout although scoring was removed; update wording. Photo training is expensive and has a measurable teacher/student gap. |
| `app/index.html` | Accessible form and four product views. All donations and links must remain clearly labelled as simulated/unverified. |
| `app/styles.css` | Responsive visual system and compact donor milestone controls; browser automation covers operation, while real-user usability remains unmeasured. |
| `app/src/checks.js` | Review flags, text coverage, link migration, image checks; review thresholds are safeguards, not validated fraud detection. |
| `app/src/demoPets.js` | Synthetic demonstration profiles; do not count as user evidence. |
| `app/src/fundraising.js` | Editable care costs, food cutoffs, fee and sponsor allocation. Replays are historical simulations, not causal estimates. |
| App language | English only; there is no translation file or language switch. |
| `app/src/inference.js` | Browser LightGBM/text and photo-output parity layer; Python-to-JS checks are the key promotion gate. |
| `app/src/main.js` | UI state and draft/pledge flows. Donor milestones now expand individually, shortening the long phone view; client-only state cannot secure real payments or rescuer verification. |
| `app/src/photo.js` | Optional image preprocessing and ONNX load; downloads about 21.0 MB raw and requires consent. |
| `app/src/photoWorker.js` | Background photo inference keeps the page responsive; browser fallback is required when WASM is unsupported. |
| `app/src/safeguards.js` | Client-side input and simulated pledge limits; production money movement needs server enforcement. |
| `app/models/adoption_risk_model.json` | Deployed full-data risk export; retain until a grouped challenger clears the stated gate and parity. |
| `app/models/labels.json` | Pooled menu labels; check dataset redistribution rules whenever re-exported. |
| `app/models/photo_model.json` | Photo output schema, tip thresholds and risk head; must match ONNX and browser code. |
| `app/models/photo_model.onnx` | Promoted FP16-storage MobileNetV3-Large browser student; verified against Python and real-photo browser fixtures. |
| `app/vendor/onnxruntime/LICENSE` | Third-party license attribution. |
| `app/vendor/onnxruntime/ort.wasm.min.mjs` | Runtime loader; pinned local copy avoids external requests. |
| `app/vendor/onnxruntime/ort-wasm-simd-threaded.mjs` | SIMD runtime code; browser support and worker loading are checked. |
| `app/vendor/onnxruntime/ort-wasm-simd-threaded.wasm` | WASM inference binary; large optional download affects first photo-check experience. |

## Evaluation, demonstration, and submission files

| File | Role and assessment |
|---|---|
| `tests/test_models.py` | Notebook compilation, model contract, parity, and sponsor rule tests. It is the model export gate. |
| `tests/test_app_logic.mjs` | Simulated ledger, policy, safeguards, and UI helper checks. |
| `tests/browser_check.mjs` | Fresh-input browser flows and errors; also captures demo media. It cannot replace human usability testing. |
| `tests/browser_reference.py` | Python reference images and browser parity fixtures. |
| `tools/verify_run.py` | Recomputes main scores from saved predictions; checks writeup figures, tip table, model hash, preprocessing name and status documents against the shipped run. |
| `tools/photo_preprocess.py` | The one photo resize for trainers and tests, taken from the notebook. |
| `tools/check_preprocess_agreement.py` | Trainer input against app input on 400 unseen photos; must give identical tips. |
| `tools/train_unified_photo_v3.py` | `unified_v4` trainer on the app's input; both runs were rejected. |
| `tools/gate_photo_arm.py` | Promotion rules for those runs, committed before training. |
| `tools/simulate_abuse.py` | Catch and false-alarm rates of review flags and pledge limits, with invented attackers. |
| `tools/risk_stability.py` | Alternate grouped-split stability screen. |
| `tools/evaluate_text_vocab.py` | 2,500-word/character challenger; observed AUC 0.69431, below gate. |
| `tools/evaluate_ordinal_challenger.py` | Five-class adoption-speed challenger; observed AUC 0.69372, below gate. |
| `tools/evaluate_pretrained_text.py` | Apache-2.0 frozen multilingual MiniLM screen. Text-only AUC 0.53878; fixed 20% blend AUC 0.69311, gain interval -0.00183 to +0.00041. Rejected. |
| `tools/diagnose_data.py` | Aggregate dataset and label diagnostic, with no row output. |
| `tools/prepare_training_data.py` | Creates the schema/domain-checked clean v1 tables and image manifest, quarantines invalid rows with reasons, and has an existing-data reconciliation check. |
| `tools/build_training_datasets.py` | Creates the isolated real v2 copies and controlled synthetic photo-quality variants; fails instead of overwriting an existing version. |
| `tools/audit_paw_near_duplicate_groups.py` | Reproduces the notebook's thumbnail-cosine `0.97` grouping for Pawpularity and assigns groups before the holdout split. |
| `tools/train_synthetic_quality_challenger.py` | Paired real-only/synthetic-augmented four-tip experiment with early stopping, real-photo evaluation, paired source-group bootstrap, and a stop gate. It never writes app model files. |
| `tools/verify_training_v2.py` | Rechecks the real table hashes, duplicate-group mappings, all 10,240 synthetic image hashes/decodes, source-family partitions, and row contracts. |
| `tools/check_image_overlap.py` | Aggregate exact JPEG overlap by train/test dataset split and rescuer; no filenames or pet IDs printed. |
| `tools/check_photo_leakage.py` | Measures exact first-photo reuse across rescuer folds and recomputes AUC gain without affected rows. |
| `tools/make_large_student.py` | Creates an isolated MobileNetV3-Large notebook; does not alter the canonical pipeline. |
| `tools/compare_photo_challenger.py` | Paired photo-group bootstrap comparison, risk AUC and ONNX size check for the staged student. |
| `tools/audit_data.py` | Integrity audit of extracted raw files, including JPEG decode, JSON parse, CSV width, and duplicate bytes; repaired for the intentionally removed ZIP. |
| `tools/benchmark_runtime.mjs` | Local runtime/size measurement; re-run only if app payload or photo model changes. |
| `tools/capture_demo.mjs` | Deterministic browser screenshots for demo production. |
| `tools/render_demo.py` | Narration, editing, and length gate for final video. |
| `submission/writeup.md` | Draft with measured results and simulation caveats; links now state which public artifacts are pending, without placeholder tokens. |
| `submission/DEMO_SCRIPT.md` | Narration aligned with current evidence; compare after any model or product change. |
| `submission/media/{cover,rescuer,donor,sponsor,costs,mobile,max-render}.png` | Captured visual evidence; regenerate after relevant UI changes. |
| `submission/media/walkthrough.mp4` | 162-second local demo; upload and verify public playback before submission. |

## Local data and generated folders

| Folder | Assessment |
|---|---|
| `data/petfinder-adoption-prediction/` | Private adoption CSV, image, sentiment and metadata inputs. All extracted JPEGs decoded, JSON files parsed, and CSV widths checked; do not publish raw rows. |
| `data/petfinder-pawpularity-score/` | Private Pawpularity CSV and images. All extracted JPEGs decoded and CSV widths checked; group near-duplicate photos in validation. |
| `data/review/full2/` | Prior deployed baseline evidence, OOF predictions, splits and model exports. Preserve for comparison. |
| `data/review/improve1/`, `improve2/`, `improve3/` | Completed challengers; retain their metrics and rejects to prevent repeating failed experiments. |
| `data/review/improve4/` and `data/review/improve4_fp16/` | Completed MobileNetV3-Large FP32 challenger and FP16-storage promoted run. FP16 passed parity; five of five grouped folds improved over Small. |
| `data/review/base1/`, `ipython/` | Legacy/run environment material; inspect access and dependencies before any cleanup. |
| `data/demo-build/` | Regenerable video intermediates; not a model or submission source of truth. |
| `data/training_v2/real/` | Versioned copies of the clean real competition tables, their source hashes, the verified image manifest, and Pawpularity near-duplicate fold groups. Images remain at the raw local paths. |
| `data/training_v2/synthetic_quality_v1/` | 10,240 image variants derived from 2,048 real Pawpularity training photos. Transformation labels are only for controlled blur/occlusion/info-overlay/collage conditions; do not treat them as adoption or Pawpularity outcomes. Every image hash, decode, parent link, and grouped split was verified. |

| `data/processed/cleaned_v1/` | Local derived training input generated by `tools/prepare_training_data.py`. The raw tables had no invalid target scores or schema-validity issues, so all 28,885 train/test rows were retained. Missing names/descriptions are normalized to empty strings only; images are fully decoded, SHA-256 inventoried, and left in the original raw folders. No test labels are created or imputed. See `integrity_report.json` for exact row, score, duplicate-image, and image-join checks. The notebook supports using these cleaned tables via `PETFINDER_CLEAN_TABLES=data/processed/cleaned_v1`. |

## Next decisions from this audit

The selected app model is the FP16-storage MobileNetV3-Large. Keep requiring grouped evidence,
browser parity, and a clean notebook run before future artifact changes. For judged-score
improvement, the highest immediate gap is a published, testable end-to-end submission
and real user evidence; neither can be claimed from local browser tests.

## Focused risk-model follow-up (December 19, 2026)

Tested whether adding the existing pet `Name` field to the deployed description TF-IDF head improves
the long-stay classifier. `tools/evaluate_name_text.py` uses the same 12,760-row development cohort,
the same 5-fold `RescuerID` GroupKFold, the current LightGBM recipe, and the current text blend weight.
It writes the out-of-fold predictions and metrics to the ignored `data/review/name_text_challenger/`
directory and does not alter deployed artifacts.

| Recipe | OOF AUC | Average precision | Brier |
|---|---:|---:|---:|
| Current profile + description text | 0.694169 | 0.689485 | 0.221243 |
| Profile + name and description text | 0.694196 | 0.689058 | 0.221268 |

The AUC change was only +0.000027, average precision and Brier were slightly worse, and fold AUC
changes were mixed (-0.00112 to +0.00143). The paired 1,000-draw rescuer bootstrap 95% interval for
the AUC change was [-0.000627, +0.000685]. **Rejected; no model or app artifact was promoted.** This
is a screening result, not a fresh final evaluation: prior experiments have already used this
development cohort and its grouped folds.

The available PetFinder archive contains Google Vision sentiment and image-metadata JSON files.
Those outputs could be explored for an offline Kaggle model, but the current browser prototype cannot
reproduce Google Vision outputs for a new listing. Do not add them to the deployed predictor unless
a locally runnable, license-compatible feature extractor can match the training-time inputs and pass
the existing parity and payload gates. No external dataset was added; the candidate screen did not
identify a specific missing data source that would justify doing so.

## Nested photo-risk diagnosis (December 20, 2026)

The earlier photo-risk gain was measured with cross-fitted predictions but did not fully nest the
stacking process. A meta-model can look too optimistic if its training features are generated in a
way that does not reproduce the outer evaluation boundary. This was a validation-design risk, not a
confirmed failure of the image signal. `tools/evaluate_nested_photo_risk.py` now builds profile and
photo predictions inside each outer training-rescuer split, makes inner grouped out-of-fold features
for the stacker, and evaluates only the outer-fold rescuers. `tools/finalize_nested_photo_risk.py`
then scores the existing app coefficients without fitting them to the outer outcomes. The
app-realistic evaluation uses profile-only risk when a first photo is unavailable.

| System, nested grouped OOF | ROC-AUC | Average precision | Brier | ECE (10 bins) |
|---|---:|---:|---:|---:|
| Profile-only fallback | 0.69296 | 0.68750 | 0.22164 | 0.01652 |
| Nested stack + profile fallback | 0.70712 | 0.69962 | 0.21748 | 0.00726 |
| Existing shipped photo head + profile fallback | **0.70753** | **0.70036** | **0.21731** | **0.00905** |

For the existing app head, the paired rescuer-bootstrap 95% interval for the AUC gain is
`[+0.01026, +0.01862]`; the gain is +0.01457. The nested stack improved in all five outer folds.
Dogs and cats both improved in AUC for the existing head (+0.01633 and +0.01511 respectively). The no-first-photo subgroup (291 rows) exactly
uses profile predictions, as the UI does. The promotion criteria used here (AUC gain >= 0.005,
clustered interval above zero, overall ECE <= 0.015) are met by the already shipped head. The initial
concern is therefore resolved for this estimator: the earlier result was not overturned by properly
nested validation. Do not claim this is a fresh independent test: the same development cohort and
features informed prior experiments. Subgroup calibration is still imperfect (especially for dogs),
so communicate uncertainty and do not use this signal to change fundraising goals or sponsor order.

The main performance ceiling remains the target and data: the task is to rank listings likely to
remain longer, using a historical observational dataset with substantial unexplained variation. The
baseline AUC near 0.693 is modest; small additions such as name/text variants have not produced a
reliable gain, and the photo gain is useful but not transformative. The practical next step is a
predeclared, rescuer-grouped, untouched evaluation cohort (or a future-period dataset) before any
further tuning. Preserve the current deployed artifacts until that independent check and browser
parity are available; do not tune against the competition's locked test/holdout.
