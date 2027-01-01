# End-to-End Project Flow & Data Lineage

> **Status, December 26, 2026.** Shipped run: `data/review/student_run` (RMSE 17.95, Spearman 0.450, photo-risk AUC 0.7118 standard and 0.7192 optional, five photo tips with precision of at least 0.80). First load 1,154,725 B, within the 1.2 MB budget. The app has five views (Start, Help a pet, For rescuers, For sponsors, Running costs) and is English only. `improve4_fp16`, `unified_v3` (withdrawn) and `unified_v4` (rejected) are historical only.

> Everything below this line is a ledger from December 19, 2026. Its sponsor figures are still current; text about `improve4_fp16` and other figures are history. Where it differs from `README.md`, `RESULTS.md` or `submission/writeup.md`, those are current.

Updated December 19, 2026. This document traces every dataset, model experiment, app module, verification check, external reference, and deployment step in **PetFinder.my — AI Fur-Raiser**.

> Competition prototype only: pledges and money movement are simulated. No real service, payment flow, public demo, public Kaggle run, or video upload is currently deployed/published. A future hosted URL is intended as a static judge demo.

## 1. System Architecture Flow

```text
[Local Private Datasets (gitignored: data/)]
  ├─ petfinder-adoption-prediction (14,993 profiles, 5,595 rescuers)
  └─ petfinder-pawpularity-score   (9,912 photos + 12 binary flags)
          │
          ▼  (tools/audit_data.py: 173,794 files checked; 0 row leaks)
[Canonical Training Pipeline: notebooks/petfinder_fundraising_model.ipynb]
  ├─ Model 1: Long-Stay Risk (AdoptionSpeed >= 3, >30 days)
  │    • 5-fold GroupKFold(RescuerID) development validation
  │    • LightGBM (36 tabular/care features) + Word/Char_WB TF-IDF text blend (alpha=0.275)
  │    • Dev ROC-AUC 0.69417 | Brier 0.22124 | ECE 0.011
  │    • Note: Former 15% rescuer split (0.707) was viewed twice during dev → exploratory only
  ├─ Model 2: Photo Popularity, 7 Retake Tips, Photo-Risk Head & Out-of-Range Check
  │    • Frozen DINOv2 + SigLIP2 teacher ensemble (OOF teacher RMSE 17.26)
  │    • Promoted MobileNetV3-Large FP16-storage student (6.06 MB ONNX, RMSE 18.06, Spearman 0.440)
  │    • Chrome parity: 0/39 tip mismatches; max gap 0.0168 on 30 real photos
  │    • Cross-fitted photo-risk AUC 0.7091 vs profile-only 0.6942
  └─ Care-Goal & Sponsor Replay (integer sen)
       • Cut-off food budgeting (1–4 months): +17.0 pp long waits covered at +1.1% budget
       • 1,825-pool replay (RM 1,500/pool): Risk-first 67.8%, Balanced 67.2%, Efficiency 56.2%, Shuffled 54.8%
          │
          ▼  (Exported JSON/ONNX artifacts -> app/models/)
[Static Browser Application: app/ (0 external requests, MIT)]
  ├─ Rescuer Plan   → Long-stay risk, logit drivers, optional Web Worker photo check, editable RM costs
  ├─ Donor Pledge   → Unverified Care Passport, generated fictional portrait fallback, expandable milestones, simulated fees
  ├─ Sponsor Studio → Risk / Balanced / Efficiency allocation + supporter species & care-need filter
  └─ Costs & Funds  → proposed static judge-demo hosting assumptions + 2-Option Cost & Break-Even (Browser ONNX vs Cloud API)
          │
          ▼  (Automated Verification Gates)
  ├─ pytest tests/ -v                 (Python parity, notebook schema, contract tests)
  ├─ node tests/test_app_logic.mjs    (JS inference, fees, break-even, filters, safeguards)
  ├─ node tests/browser_check.mjs     (Headless Chrome parity, CSP, WCAG AA, 390px mobile, 6x CPU throttle)
  └─ python tools/verify_run.py       (SHA-256 manifest, writeup <= 1,500 words, notebook-to-writeup parity)
          │
          ▼  (.github/workflows/validate.yml → Cloudflare Pages Direct Upload)
[Public Submission Artifacts]
  ├─ GitHub Repo: https://github.com/rishi12102005/petfinder-ai-fur-raiser-
  ├─ Live Static Demo: Cloudflare Pages Direct Upload (pending account secrets)
  ├─ Public Kaggle Notebook: notebooks/petfinder_fundraising_model.ipynb
  └─ Demo Video (<= 3:00): submission/media/walkthrough.mp4 + Writeup (<= 1,500 words)
```

## 2. Completed Experiment Ledger (Zero Unverified Claims)

| Run / Screen | Scope | Result | Decision |
|---|---|---|---|
| `full2` (Prior baseline) | LightGBM + Word/Char text + MobileNetV3-Small | Verification risk AUC `0.69384` (Brier `0.22128`), photo RMSE `18.4134`, photo-risk AUC `0.70431`, `3.83 MB` ONNX | Superseded for photo inference by FP16 model |
| `improve1` (Full rerun, no holdout) | Same architecture rerun | Risk `0.694169`, Photo RMSE `18.4134` (byte-identical ONNX), Photo-risk `-0.00067` vs deployed | Not promoted |
| `improve2` (Direct MSE loss) | Photo popularity loss change | Photo RMSE `18.5076` (`+0.0942`, 5/5 folds worse) | Rejected |
| `improve3` (100% teacher targets) | Popularity target mix | Photo RMSE `18.3821` (CI `[-0.097, +0.031]` includes 0) | Not promoted |
| `improve4_fp16` (`MobileNetV3-Large`, FP16-storage) | Promoted larger student | Photo RMSE **`18.0562`** (`-0.3572`, 5/5 folds better), Spearman `0.440`, photo-risk AUC **`0.7091`**, all tips `>= 0.66`; ONNX `6.06 MB` | **Selected app model; parity and payload gates passed** |
| Text vocab (`2.5k / 3k / 5k`) | Larger TF-IDF head | AUC `0.69431 / 0.69442 / 0.69461` (`5k` bloated JSON to `1.02 MB`) | Rejected (payload gate) |
| Ordinal 5-class target | AdoptionSpeed ordinal | AUC `0.69372` | Rejected |
| Multilingual MiniLM (`paraphrase-multilingual-MiniLM-L12-v2`) | Frozen text encoder blend | Text-only AUC `0.53878`; blend `0.69311` (`[-0.0018, +0.0004]`) | Rejected |
| `photo_tip_repair_v1` (10 fits, `MobileNetV3-Large`) | Isolated `control_raw` vs `norm_only` vs `external_blur_pretrain` (Kaggle Blur → 4-tip FT) | Macro AP `0.7576` / `0.7621` / **`0.7753`** (`+0.0177`, CI `[+0.0069, +0.0287]`); Blur AP `0.4699` / `0.4527` / `0.4856` (`+0.0157`) | Dev gate (`+0.020` Blur AP) not met; `app/` unchanged; `tools/evaluate_sealed_oxford.py` ready for human-labeled `sealed_600` |

### One photo preprocessing for training and serving

The photo network receives the whole photo squashed to 224x224 by area averaging (`whole-photo-area-224-v1`). The notebook's `shared-features` cell defines it, `tools/photo_preprocess.py` gives the same code to trainers and tests, and `photoInput()` in `app/src/inference.js` repeats it in the browser. `photo_model.json` names it, and the app refuses a model that names another.

This rule exists because `unified_v3` (briefly in the app on December 21, 2026) was trained and scored on a centre crop. With the app's input, 28.0% of 400 unseen photos got different tips. It was withdrawn. `python tools/check_preprocess_agreement.py` repeats that comparison, and `tests/test_models.py` fails on the old crop.

`unified_v4` repeated the recipe on the correct input, with promotion rules committed before training (`tools/gate_photo_arm.py`). Neither run passed: RMSE 18.131 without and 18.094 with external tip photos, against 18.056 for `improve4_fp16` (97.5% intervals for the change: -0.040 to +0.185 and -0.087 to +0.151). Both ranked photo problems better (four-tip average precision 0.816 and 0.814 against 0.788), but popularity error was a required gain.

## 3. Nested Local Reference Folder (`/Kaggle/` — Gitignored)

During planning (December 19, 2026), an alternative local prototype (`CareMatch`, in `/Kaggle/`) was audited line-by-line across all 31 files. Its hand-weighted synthetic heuristic (`nDCG@3 = 0.7644` on developer-authored queries, zero real data) was **rejected** as a model replacement, while its best reusable assets were harvested into **AI Fur-Raiser**:
- Verbatim rules metadata and **Feb 21, 2027** operational entry/merger cutoff (`https://www.petfinder.my/AIFurGood`),
- Cloudflare Pages / Workers quota documentation and 2-option cost/economics assumptions,
- Blind `0–3` supporter relevance & simulation-clarity questions merged into [USABILITY_PROTOCOL.md](USABILITY_PROTOCOL.md),
- Supporter cause/need discovery filtering in Sponsor Studio,
- Generated fictional pet portraits (`app/assets/*.webp`, zero competition dataset photo redistribution).

`/Kaggle/` is listed in [.gitignore](../.gitignore) so it never pollutes the public GitHub repository.

## 4. Complete External Source Links

- Competition Page: [https://www.kaggle.com/competitions/petfinder-ai-fur-good](https://www.kaggle.com/competitions/petfinder-ai-fur-good)
- Organizer Briefing: [https://www.petfinder.my/AIFurGood](https://www.petfinder.my/AIFurGood)
- Adoption Prediction Data: [https://www.kaggle.com/competitions/petfinder-adoption-prediction/data](https://www.kaggle.com/competitions/petfinder-adoption-prediction/data)
- Pawpularity Data: [https://www.kaggle.com/competitions/petfinder-pawpularity-score/data](https://www.kaggle.com/competitions/petfinder-pawpularity-score/data)
- Billplz Pricing & Terms: [https://main.billplz.com/pricing](https://main.billplz.com/pricing) · [https://main.billplz.com/terms](https://main.billplz.com/terms)
- Care Cost Guides: [RinggitPlus Cat](https://ringgitplus.com/en/blog/financial-planning/are-you-kitten-me-the-real-cost-of-a-cat-in-malaysia.html) · [RinggitPlus Dog](https://ringgitplus.com/en/blog/personal-finance-news/from-puppy-love-to-financial-planning-the-cost-of-dog-ownership-in-malaysia.html) · [Super Pawers](https://qmed.asia/spac/) · [SPCA Selangor](https://www.spca.org.my/what-we-do/spay-neuter/) · [Malaysia4U Vet Guide](https://malaysia4u.com/vet-guide)
- Hosting Docs: [Cloudflare Pages Limits](https://developers.cloudflare.com/pages/platform/limits/) · [Cloudflare Pages Functions Pricing](https://developers.cloudflare.com/pages/functions/pricing/) · [Cloudflare Developer Pricing](https://www.cloudflare.com/plans/developer-platform-pricing/) · [GitHub Pages Limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits)
- Research Literature: [Karlan & List Matching Grant (J-PAL)](https://www.povertyactionlab.org/print/pdf/node/1448?lang=en) · [M+R Benchmarks 2026](https://mrbenchmarks.com/website-performance/) · [Multilingual MiniLM Model Card](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
- Licenses: [MIT License](../LICENSE) · [CC BY 4.0](../LICENSE-DOCS)
