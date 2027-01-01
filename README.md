# PetFinder.my — AI Fur-Raiser

> **Status, December 31, 2026.** Shipped run: `data/review/pe_run`. Photo model: frozen PE-Core-B16 (network `5e795ae08043…`) with linear heads (`31eac3f69cb5…`), RMSE 17.61, Spearman 0.476; profile plus photo risk ROC-AUC 0.719; five photo tips with precision of at least 0.80. No weights that started from ImageNet are used. First load 1.200 MB, under the 1.2 MB budget; a first photo check downloads about 113 MB, once. An optional 100-day outlook (ROC-AUC 0.755, 0.779 with a photo; a separate question from the 30-day scores) loads on request. The app has five views (Start, Help a pet, For rescuers, For sponsors, Running costs) and is English only. A contest entry, not an official PetFinder.my service.

> **Competition prototype:** This demonstrates a simulated fundraising concept for judging. Pledges, sponsor matches, and money movement are fictional; no real service or payment flow is deployed. Any eventual public URL is intended as a static competition judge demo only.

Open-source digital fundraising prototype for the **[PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good)** Kaggle Research Hackathon. Code is licensed under the **MIT License** ([`LICENSE`](LICENSE)), and written documentation/writeup is licensed under **CC BY 4.0** ([`LICENSE-DOCS`](LICENSE-DOCS)).

## Structure
- `notebooks/petfinder_fundraising_model.ipynb` — End-to-end DS/ML notebook: EDA, grouped cross-validation, baselines, the LightGBM + word/char text risk model, and the photo model (PE-Core-B16 exported to ONNX, frozen, with linear heads). The previously viewed rescuer group is not scored as a final test.
- `app/` — Static web application (`index.html`, `styles.css`, `assets/max.webp`, `assets/fictional-*.webp`, `src/home.js`, `src/inference.js`, `src/photo.js`, `src/photoWorker.js`, `src/checks.js`, `src/fundraising.js`, `src/safeguards.js`, `src/demoPets.js`, `src/proof.js`, `src/ribbon.js`, `src/theme.js`, `src/main.js`, `src/stage3d.js`, `src/sculpt.js`, `src/dog.js`, `src/cat.js`, `src/stand.js`, `src/heads.js`, `src/breeds.js`, `src/meshWorker.js`, `models/encoder/`) performing 100% client-side browser inference across five views: Start, Help a pet, For rescuers, For sponsors (filters by species and care need) and Running costs (2-option cost and break-even comparison).
- `tests/` — Python-to-JS LightGBM parity tests (`test_models.py`), JS logic/safeguard tests (`test_app_logic.mjs`), and a headless Chrome check (`browser_check.mjs`).
- `docs/` — Supporting verification, audit, and reference records:
  - [`docs/COST_SOURCES.md`](docs/COST_SOURCES.md) — Published Billplz fees, editable care-cost references, hosting quotas, and 2-option deployment benchmark sources.
  - [`docs/RULES_VERIFIED.md`](docs/RULES_VERIFIED.md) — Verbatim rule compliance matrix, Feb 21, 2027 entry/merger cutoff, and AI tooling disclosure.
  - [`docs/HARDENING_PLAN.md`](docs/HARDENING_PLAN.md) — 18 implemented browser/security/model safeguards and 4 open server-side production boundaries.
  - [`docs/PROJECT_FLOW.md`](docs/PROJECT_FLOW.md) — End-to-end data lineage, experiment ledger (`full2`, `improve1`–`improve4`, text screens), and all external links.
  - [`docs/FILE_AUDIT.md`](docs/FILE_AUDIT.md) — Source-by-source audit, measured bottlenecks, and local data inventory.
  - [`docs/USABILITY_PROTOCOL.md`](docs/USABILITY_PROTOCOL.md) — Consent-based rescuer/donor pilot tasks, blind supporter relevance rating, and simulation-clarity checks.
  - [`docs/CLEAN_SLATE_ML.md`](docs/CLEAN_SLATE_ML.md) — Connected-component deduplicated (`0` cross-fold leaks) discrete-time survival audit, E5→TF-IDF text distillation, selective confidence bands (`<=0.28 / >=0.72`), and strict promotion gate (`tools/clean_slate_survival.py`).
  - [`docs/PRIORITY12_SHELTER_TEMPORAL.md`](docs/PRIORITY12_SHELTER_TEMPORAL.md) — Multi-city external temporal validation (Austin TX + Long Beach CA, >90k training intakes) proving `+0.0225` to `+0.0307` AUC gain from timestamps, past-only shelter velocity/congestion, and right-censored survival (`tools/priority12_shelter_temporal.py`).
  - [`docs/PRIORITY3_MULTIMODAL_FUSION.md`](docs/PRIORITY3_MULTIMODAL_FUSION.md) — Zero-leak 5-backbone vision + multi-photo diversity + multilingual E5 + sentiment/metadata + discrete survival fusion benchmark (`tools/priority3_fusion.py`).
  - [`docs/DOUBLE_DIGIT_BLUEPRINT.md`](docs/DOUBLE_DIGIT_BLUEPRINT.md) — **superseded, figures not like for like.** 5-cohort double-digit lever analysis across PetFinder.my returning-rescuer velocity (`0.768–0.773` AUC, `84%–87%` selective acc, `0.924` Speed 1 vs 4) and 4 US municipal shelters (Austin, Long Beach, Orange County, Irvine — `+2.3` to `+11.3` pts AUC from intake medical/timestamps/velocity/right-censored survival).
  - [`docs/ALL_PRIORITIES_EXECUTION.md`](docs/ALL_PRIORITIES_EXECUTION.md) & [`docs/ABOVE_80_AND_SINGLE_DIGIT_RMSE.md`](docs/ABOVE_80_AND_SINGLE_DIGIT_RMSE.md) — **superseded headline figures; see the note inside.** Unified 8-parameter benchmark, 1,825-pool sponsor + 15% medical ring-fence replay, two-stage `> 0.80` / `80%+` triage audit (`0.875` AUC / `84.2%` acc / `0.847` F1), and real-world **single-digit RMSE (`9.942`, Spearman `0.854`)** visual quality validation on `1,162` human-rated CLIVE photos using our exact browser `PE-Core-B16` ONNX encoder.
  - [`docs/partner_pilot/PARTNER_BRIEF.md`](docs/partner_pilot/PARTNER_BRIEF.md) — **Not used and not to be sent: the host asks entrants not to contact Malaysian shelters.** Earlier draft of a shelter pilot kit (bilingual EN/BM brief, Day-0/Day-7/Day-30 CSV templates, and Malaysia PDPA-scrubbing JSONL importer `tools/import_partner_csv.py`).
- `reference-backend/` — Deployable reference Cloudflare Worker + D1 schema (`cloudflare-worker.js`, `schema.sql`, `wrangler.toml`) for production Billplz DuitNow QR HMAC-SHA256 webhook verification, milestone escrow state machine, and Malaysian ROS/SSM NGO verification (strictly separate from the zero-server static demo in `app/`).
- `submission/writeup.md` — Kaggle Writeup draft (<= 1,500 words).

## Photo model

`app/models/encoder/` holds PE-Core-B16-224 by Meta (Apache License 2.0; see the `LICENSE.txt` and `NOTICE.txt` there, not this repository's MIT licence) and this project's linear heads (`heads.bin`, `head.json`). It is downloaded only when a visitor adds a photo and agrees.

## Retraining with new data

The models are retrained by running the one notebook. No private code or framework is needed.

1. Put new listings in the columns of `petfinder-adoption-prediction/train/train.csv` and new scored photos in the layout of `petfinder-pawpularity-score`. `RescuerID` must identify the same rescuer across rows, so that validation can keep each rescuer's pets together.
2. Run the notebook (step 2 below). It refits the risk model, the photo heads and the range check, and picks penalties inside the training folds. PE-Core itself is not trained.
3. Copy `adoption_risk_model.json`, `labels.json`, `photo_model.json`, `slow/model.json` and the whole `encoder/` folder from the run's `models/` folder into `app/models/`. Copy the encoder files together: the app checks their hashes.
4. Compare the new scores with the old ones before shipping, then update the figures quoted in the app and writeup. `python tools/verify_run.py <run folder>` stops at the first one that differs.

## AI Tooling Disclosure
AI coding and research assistants (including Claude Code and Google Antigravity) were used during development for code reviews, refactoring drafts, test authoring, and documentation checks (`Discussion #768803`). `tools/verify_run.py` recomputes the main scores from saved predictions and checks the writeup, notebook and app against each other. `pytest`, `tests/test_app_logic.mjs` and `tests/browser_check.mjs` check behaviour and Python-to-browser agreement.

## Setup & Execution
1. Join the hackathon on Kaggle and download `petfinder-adoption-prediction` and `petfinder-pawpularity-score` into `data/` (or run the notebook directly on Kaggle).
2. Execute the notebook to train and export `adoption_risk_model.json`, `labels.json`, `photo_model.json`, `slow/` and `encoder/`. The photo section needs `torch`, `timm`, `onnx`, ONNX Runtime and internet access for the pinned PE-Core weights; on a CPU it takes a few hours. Set up a virtual environment first (`requirements.txt` pins the CUDA 12.8 builds used here):
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   python -m nbconvert --to notebook --execute notebooks/petfinder_fundraising_model.ipynb --inplace --ExecutePreprocessor.timeout=14400
   ```
3. Run automated tests:
   ```powershell
   python -m pytest tests -v
   node tests/test_app_logic.mjs
   node tests/browser_check.mjs
   ```
   The browser check needs Chrome. It uses synthetic photos, and `--base-url <address>` checks a deployed site.
   The validation workflow (`.github/workflows/validate.yml`) runs these checks without the competition dataset. It clones with plain `git`, because `actions/checkout` cannot fetch this repository's SHA-256 commits.
4. For a local preview, run `python -m http.server 8080 --directory app`. If preparing a static competition judge demo after finalization, use Cloudflare Pages **Direct Upload**; no site is currently deployed. Its Git integration cannot clone this repository's SHA-256 object format. Create a Pages project named `ai-fur-raiser` with production branch `main`, then run:
   ```powershell
   npx wrangler@4.176.0 pages deploy .\app --project-name=ai-fur-raiser --branch=main
   ```
   Authenticate with `npx wrangler@4.176.0 login` first. The GitHub workflow can deploy after tests pass when manually dispatched with `deploy=true`, after `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` are configured as repository secrets. Avoid GitHub Pages for this fundraising-oriented demo: its free-hosting rules exclude sites principally directed at facilitating financial transactions ([GitHub Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits)). Cloudflare's [Direct Upload](https://developers.cloudflare.com/pages/get-started/direct-upload/) supports CLI uploads.
