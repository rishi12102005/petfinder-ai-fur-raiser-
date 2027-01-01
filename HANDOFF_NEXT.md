# Current state, December 31, 2026

Photo model replaced: frozen PE-Core-B16 (network `5e795ae08043…`, heads `31eac3f69cb5…`) with linear heads, run `data/review/pe_run`. RMSE 17.61, Spearman 0.476, profile plus photo AUC 0.719, 100-day 0.755 and 0.779 with a photo. The MobileNetV3 network, the separate closer check and `app/models/photo_model.onnx` are gone. Older sections below are history. Reproduce with `python tools/verify_run.py data/review/pe_run`. The demo video and screenshots in `submission/media/` still show the old app.

# December 27 update | Read this first

The December 25 notes below are historical wherever they conflict with this update. The current site uses WebGL dog and cat meshes. Read docs/DEC27_REVIEW.md and docs/breed_research/ANATOMY.md. Use data/review/site_protected.zip for local staging. Do not include private data or experiment outputs in the public site.

- Current preview is data/review/v3_preview.zip. Run node tests/browser_check.mjs --real --v3 and node tests/test_protected.mjs. See docs/PROSPECTIVE.md for independent scoring. Never treat fixture results as observed adoptions. Read the end of docs/DEC27_REVIEW.md for controls, thresholds and trade-offs.
- Release remains data/review/student_run. Reproduce with python tools/verify_run.py data/review/student_run. The local report is data/review/dec27_final_verify.json.
- Run node tests/browser_check.mjs --real with Chrome, node tests/test_app_logic.mjs and node tests/test_trust.mjs. These passed after correcting Max preset selection, stale breed edits and worker cleanup. Retest a healthy Max and change his breed before switching directly to sponsor and donor views.
- Run node tests/breed_meshes.mjs after geometry changes. All 378 builds passed before the UI fixes. Review silhouettes, occlusion and gait manually on physical devices. A successful mesh build cannot verify breed likeness.
- For the matched photo experiment use python tools/v2_screen.py --distill and python tools/v2_screen.py --first-only with cached features. Check available RAM and GPU before heavy work, wait for competing jobs and respect the user's ETA restrictions. Use python tools/compare_photo_count.py for the paired analysis. Keep development and independent evaluation separate.
- Before publication test mobile memory, loading, slow downloads, sharing and accessibility with independent users. Verify the recording matches the current interface. Complete the four pending public links in submission/writeup.md only after authorized publication.

---

# AI Fur-Raiser continuation guide | December 25, 2026 | IST

Start here before HANDOFF.md. This file supersedes older status claims. Workspace D:/petfinder-ai-fur-good, branch rebuild. Work is uncommitted. Preserve existing user changes and private runs. Do not reset, clean, publish, upload, submit or enable payments. The user requested a detailed handoff when weekly remaining reaches 1%. This checkpoint was started at 3% remaining. Recheck the current session's weekly usage metadata when available and refresh this document before the limit. No persistent monitor is installed.

## Resume safely

1. Read AGENTS.md and the local RTK notes. Use PowerShell with rtk command prefixes. Run rtk git status --short and rtk git diff --stat. Read RESULTS.md, docs/REMAINING_DIAGNOSIS.md, docs/ROUTE_EVALUATION.md, HANDOFF.md, PROGRESS.md and KAGGLE_COMPETITION_VERIFIED_DUMP.md. Verify current competition rules on Kaggle before publication. Never expose raw photos, identifiers, cached features, evaluation fixtures or private audit inventories.
2. The user authorized pre-training resource checks and Chrome peak sampling. Check before heavy work with rtk proxy nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv and rtk proxy python -c "import psutil; print(psutil.virtual_memory())". Respect any newer timing restriction. Wait for competing compute to finish without terminating other work. For long runs give an ETA after one initial progress check, then check at the ETA as requested. Avoid concurrent training. Preserve existing outputs in data/review.
3. Python 3.14, Node, Chrome, ffmpeg and local cached weights were used. Follow requirements.txt in an isolated environment. No external service is needed for the static site. Use rtk proxy python -m http.server 4173 --bind 127.0.0.1 --directory app for local inspection only. Stop your server afterward. No public deployment authorized.

## Current experiment and model priorities

- First-photo experiment finished December 25 (data/review/v2_student_first, log data/review/v2_first_rerun.log). No gain over v2_student: 8-bit student .72237 against .72214, 4-bit .71984 against .71994. This mode changes both the vector cache and the profile recipe; the two were not separated and --first --confirm was not run, because the students did not move. Do not rerun. Paired intervals: 1,000 rescuer resamples, seed 1224, from the two oof.npz files.
- Baseline training completed in data/review/cold_l0h4s7x8. All 21 notebook code cells ran, 10 of 11 files matched exactly. On 12,469 valid cached photos the refitted head moved probability at most .000063, with zero 50% decision flips. Cold reproduction command rtk proxy python tools/cold_check.py --execute takes roughly five hours and needs the original data, cached weights and disk space. Run without --execute for preflight. Keep the old 15% rescuer holdout sealed. It has already been inspected twice.
- Reproduction programs in order under tools/ are audit_routes.py, diagnose_kittens.py, diagnose_boundary.py, reserve_replay.py, young_screen.py, screen_multiphoto.py, v2_screen.py, v2_screen.py --distill, v2_screen.py --confirm, v2_routes.py and v2_puppy_review.py. Use rtk proxy python tools/NAME.py. Do not rerun expensive steps when saved predictions suffice. Source results in data/review/{route_audit,young_photo,multiphoto_run,v2,v2_student,v2_confirm}. Check units, row and PetID alignment, no overlap by rescuer, missing-photo profile fallback, training-only transforms and label timing.
- Main development sample 12,760 listings, 4,755 rescuers. Profile AUC .69417, standard .71176, optional PE-Core .71924 with 65.81% accuracy. V2 joint .72723 and 66.86%, alternate split .72890 and 67.11%. Same records on both splits. Puppy regression reversed on the second split. Avoid permanent species exceptions from this result. A 97.99 MB 8-bit encoder is still shipped. Simple 4-bit conversion scored .71609. Distilled 4-bit .71994, 8-bit .72214 on primary folds. The preview averages standard and student scores on single puppies. At 975 reviews it caught 572 versus 575. The hypothetical 49% trigger requires 17 more reviews and is not deployed.
- Future work: fit matched nested PE-Core and student references, test conditional time bands, CatBoost and TabM in isolated environments (not installed at last check), feature pooling and teacher-only versus label-mixed supervision with identical input profiles. Compare Brier, calibration error, precision, recall, F1, average precision, AUC, top-fifth recall, 50% confusion, 2 vs 3 boundary, subgroup calibration and paired rescuer intervals. Require repeatable practical improvements over the actual release, including puppy/kitten review workload, no-photo and litter coverage. Recent research used .005 AUC gain and positive 99% interval as a screening target. Evaluate funding replay with identical pools and fees. No model can promise improved accuracy on new cases without fresh validation.
- Independent validation needs permissioned listings from new rescuers with publication-time inputs, complete follow-up beyond 30 days and outcome dates. Current external image sets lack independent adoption outcomes. Do not invent labels, users or impacts. Collect exact dates and activity snapshots for future time-dependent models. Keep demographic and geography checks, subgroup sample counts and uncertainty.

## Website, visual work and skills

- app/ is the production source. Initial redesign changes app/index.html, styles.css, assets/max-studio.webp, assets/studio-tools.webp and src/ceramic.js. The Max portrait and three header illustrations are original generated images. Source PNGs in ~/.codex/generated_images/01a2a61a-f797-7841-9f8e-190ff1499c69/ with filenames beginning exec-2b6ec982 and exec-9bb089a1. ffmpeg encoded WebP at 800 square and 510x170. The custom 3D bowl is a projected lathe mesh with glaze, kibble and raised bone. Test gift changes, touch, pointer, reduced motion, keyboard, dark theme, no canvas and mobile performance. Existing donor portraits, old max-hero.webp, walkthrough and max-demo.png have separate provenance. Never assume new art clears the old assets. Check tools/make_fictional_portraits.py before regenerating.
- product-design:audit for before/after flow review, product-design:ideate for design exploration, imagegen for original visuals, computer-use:computer-use for manual accessibility/interaction checks when available. Read applicable SKILL.md and announce first use. Use the existing static HTML, CSS and JS workflow. No Streamlit conversion required. For new 3D work model actual geometry with procedural meshes or Blender if installed. Test static fallback on reduced-motion and low-power devices.
- 4-bit pilot in data/review/student_preview and student_preview.zip was created BEFORE redesign. tools/export_student_preview.py currently expects a fresh destination. Preserve it, export to a NEW directory and update tests/browser_reference.py and tests/browser_check.mjs consistently when refreshing. Check staged copy matches source except candidate head, binary parts, explicit puppy mix, size and offer text. No production promotion yet.
- Earlier checks passed 27 Python tests, JS logic and trust, real Chrome and media checks. These do not certify later UI changes. Browser peak command rtk proxy node tests/browser_check.mjs --peak with optional --student measured three sessions per build, median additional desktop RSS 353.3 vs 137.3 MB. tests/chrome_peak.py sums process RSS and may double-count shared pages. Desktop emulation cannot substitute for real Android Chrome and iOS Safari. No attached phone was available. Follow docs/USABILITY_PROTOCOL.md on consenting users, test low bandwidth, reload, cancellation, corruption, phone keyboard, safe area, language comprehension, no input leakage and payment simulation understanding.
- Review screens in order: Start, Help a pet, For rescuers, For sponsors, Running costs. Verify sticky navigation, links and back button, share sanitization, input validation, medical and age notices, formula editing and reset, draft restoration, photo permission, unusual images, retries, pledges, receipts, remaining budget, fee rounding, donor privacy, exhausted pools, filter and ranking parity, no real payments, result explanation and cost assumptions. Day-21 contingency is advisory, photo estimate never changes sponsor priority. Preserve these behaviors.

## Verification programs and release

Run from repository root. Save screenshots into an existing private folder via the SHOTS environment variable. Use a new pytest temp directory. Use browser permissions where required.

    rtk proxy python -X utf8 -m pytest tests/ -q --basetemp=data/review/pytest_next
    rtk proxy node tests/test_app_logic.mjs
    rtk proxy node --test tests/test_trust.mjs
    rtk proxy node tests/browser_check.mjs --real
    rtk proxy node tests/browser_check.mjs --student --real
    rtk proxy node tests/browser_check.mjs --media
    rtk proxy node tools/benchmark_runtime.mjs
    rtk proxy python -X utf8 tools/verify_run.py data/review/student_run
    rtk git diff --check

Check all exit codes and fix causes. Compare Python gzip-9 and raw sizes to README.md, HANDOFF.md, PROGRESS.md, RESULTS.md, docs and submission/writeup.md. Test 320/390/768/1024/1280 widths, high zoom and both color schemes. Capture fresh screenshots with tests/browser_check.mjs and tools/capture_demo.mjs as supported by those scripts. Review narration and authorizations before running tools/render_demo.py, which reuses existing WAV clips. Check H.264/AAC 1080p, duration under three minutes, truthful disclosures, writeup under 1,500 words and no external calls. Review all links and third-party licenses. Keep local model, media, notebook, results and docs consistent.

tools/export_clean_submission.py removes its existing destination. Override DEST programmatically to a new checked path under data/review and assert nonexistence. Verify every exported hash, excluded directories, private paths, licenses, archive CRC and root index.html. Old dist-submission, release_dec25, release_dec25_b, website_dec25_b.zip and student_preview.zip predate the redesign. Do not publish them as current. Public repository, CI, hosted Kaggle execution, Cloudflare Pages, YouTube, independent pilot and final Kaggle submission require separate verification and authorization. No real donation infrastructure exists.

## Update, December 25, 2026, after the first-photo run

The `--first` experiment is finished and showed no gain over `v2_student` (see the last section of RESULTS.md). Do not rerun it. pytest, JavaScript logic, trust, browser_check --real, browser_check --media and verify_run passed; browser_check --student and benchmark_runtime were not run. The sample Max now shows the same picture on the start page and the pet page, and the screenshots in submission/media were recaptured. walkthrough.mp4 predates the redesign. Still open: a real-phone test, the video, the source and licence of the older artwork (including max-demo.png), and owner approval before any commit, push or publication.

## Update, 3D interface

app/src/stage3d.js, sculpt.js, dog.js, cat.js and meshWorker.js (WebGL2, no library, no model files) draw two scenes: Max on the start page (pet, paw, ball, nose, feeding), and on Help a pet every dog or cat without an uploaded photo (pet, paw, nose, gift). The model follows species, the three colours, fur length, age under 6 months and quantity (up to three shown). Uploaded photos stay photos. With reduced motion the pet is still until the move button is pressed; the choice is remembered. Phones get fewer strands; tested by touch emulation only. The fallback pictures app/assets/max.webp, fictional-dog.webp and fictional-cat.webp are renders of an earlier version of these models; the earlier artwork is in data/review/removed_art. The video's photo check now uploads submission/media/max-render.png, a render, so its estimate illustrates the screen and says nothing about a real pet. submission/media/max-demo.png (older artwork) is still used by tests/browser_reference.py and tools/quantize_and_gate_photo.py. Max was modelled from the earlier picture and older pictures remain in git history, so the artwork licence question is narrowed, not closed. The walkthrough keeps the synthetic voice.

## Update, 2026-12-26: kittens on the start page, less memory

- Start page has a Max / Mochi’s kittens switch; price, text, gift button and still picture follow it.
- "Start again" also sits beside the sample pets, which lock after a practice gift.
- Meshes are built and handed over by a worker that closes when idle; off-screen scenes free graphics memory.
- Memory above a blank page, median of 3 headless Chrome runs at 1280x800: start page with 3D 204 to 86 MB, longest main-thread stall 297 to 156 ms. Not measured on a phone.
- First load 1,154,725 B. Browser checks (twice), media, video, verify_run, 27 pytest and JS tests passed.
- Official FAQ (discussion 772118, 2026-12-24): credit PetFinder.my as data source; no non-commercial data or pretrained models. Open: credit line in the app and writeup; confirm the MobileNetV3 ImageNet starting weights are acceptable.
- Nothing committed or pushed.

## Update, 2026-12-26: fixes from the second audit

- Fixed: trail label, Mochi still picture, review hold and receipts, clickable sponsor cards, closer cost in the server option, fair-use caution.
- Added: built-in sample photos, signed campaign links with a code, pet card, chat message, listing add-on (`app/widget.html`), sponsor CSV, young-pet backup view, live-motion video.
- Left out: Bahasa Melayu (owner chose English only), 4-bit closer model (its conditions are not met), blur sharpness meter and duplicate-photo scoring (not validated).
- Needs the owner: push, deploy, Kaggle run, YouTube upload, submission, `.venv` packages, cache cleanup.

Draft question for the Kaggle discussion, for the owner to post:

> Our photo model is a MobileNetV3-Large that starts from the torchvision ImageNet-1K weights (BSD-3-Clause code) and is then trained on the starter datasets and on features from DINOv2 and SigLIP2 (both Apache 2.0). Under the commercial-licence rule in the FAQ, are these starting weights acceptable, given that ImageNet itself has research-only terms?

## Update, 2026-12-26: caches removed and more fixes

- Deleted with the owner's approval: `data/review/confirm/cache/adoption.bin` (the notebook rebuilds it), `data/review/unified_v3/cache` (nothing reads it) and `data/review/unified_v4/cache` (`tools/train_unified_photo_v3.py` rebuilds it; needed before `tools/confirm_photo_arm.py`). `confirm/cache/photos.done` was renamed to `photos.done.old`, so the next run refills the photo file.
- Added: give button on phones, monthly projection text, sample QR place, `submission/PUBLISH.md`.
- Checks: Chrome and Edge pass; the CI commands pass in a fresh clone on Windows (26 tests, 1 skipped). `pytest` and `nbformat` are now in `.venv`.
- Duplicate-photo check measured on 2,000 competition photos (9x8 difference hash, distance 8 or less): resized and recompressed copies 100%, 2% crop 99.1%, 5% crop 59% (below the 95% catch rule), different photos matched 0.001%, and 1.6% of the 2,000 photos matched another at that distance. Not shipped: without a server it can only compare photos on one device.
