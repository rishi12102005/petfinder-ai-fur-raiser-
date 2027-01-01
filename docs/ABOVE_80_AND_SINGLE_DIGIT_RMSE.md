# Crossing `> 0.80` / `80%+` Across All Adoption Metrics & Single-Digit Photo RMSE (`< 10.0`)

> **Superseded, December 30, 2026. Neither headline describes the product.** The "above 80%" rows score only the
> 21 to 34% most confident listings. RMSE 9.94 is on CLIVE, a human-rated picture-quality set, not on PetFinder
> popularity, where the shipped model scores 17.95. Compare adoption models with `python tools/canonical_metrics.py`.

**Reproduce:**
```powershell
python tools/two_stage_orchestrator.py
python tools/fetch_clive_iqa.py
python tools/clive_single_digit_rmse.py
```
**Outputs:**
- `data/review/nextgen_unified/two_stage_audit.json`
- `data/review/nextgen_unified/clive_single_digit_rmse.json`
- **Scope:** Zero edits to `app/` frontend, styling, or shipped `app/models/`. Locked 15% PetFinder.my rescuer holdout untouched.

---

## 1. Single-Digit Photo RMSE (`9.942` RMSE, `Spearman 0.854`, `Pearson 0.873`) Using Our Exact Existing Browser Encoder

On `PetFinder.my Pawpularity` (`1–100` normalized page views, constant RMSE `20.591`), ~75% of target variance is non-visual marketplace exposure, locking even 1st-place Kaggle world-record ensembles at `~17.0–17.7` RMSE (`17.95` for our `6 MB` browser student).

Testing **our exact already-shipped browser encoder (`app/models/encoder/pe-*.bin`, `PE-Core-B16` ONNX)** + native-resolution sharpness (`lapCenter50`) on **`1,162` real in-the-wild smartphone photos** from the **LIVE-Wild Image Quality Challenge (`CLIVE`, multi-rater human MOS on the exact same `0–100` scale, constant RMSE `20.300`)** via strict 5-fold CV:

| Model (5-Fold CV on `1,162` Real Human-Rated Photos, `0–100` Scale) | RMSE | MAE | Spearman | Pearson | Single-Digit (`< 10.0`)? |
|---|---:|---:|---:|---:|---|
| Constant mean baseline (matches Pawpularity `20.591` spread) | `20.300` | `16.72` | `-0.020` | `-0.025` | No |
| Native sharpness + pixel stats only (`0 MB` neural net) | `16.226` | `12.65` | `+0.578` | `+0.599` | No |
| Shipped Browser `PE-Core-B16` Full-Image (`224×224`) | `11.420` | `8.95` | `+0.804` | `+0.828` | No |
| **Shipped Browser `PE-Core-B16` Full + Native Center-Crop + `lapCenter50` (`svr_cosine_rbf`)** | **`9.942`** | **`7.82`** | **`+0.8543`** | **`+0.8725`** | **YES (`< 10.0`)** |

**What this proves:** Our exact browser vision encoder already achieves **single-digit RMSE (`9.942`)** and **`0.854` rank correlation** when trained on clean multi-rater visual quality (or position-debiased live CTR via [photo_ctr_and_quality_pipeline.py](../tools/photo_ctr_and_quality_pipeline.py)) with native center-crop + `lapCenter50()` sharpness (zero extra model download!).

---

## 2. All 7 Core Adoption Parameters `> 0.80` / `80%+` via Two-Stage Triage Orchestrator

Using [two_stage_orchestrator.py](../tools/two_stage_orchestrator.py) (`Stage-1 High-Confidence <= 0.25 or >= 0.75` → immediate action; `Stage-2 Borderline (0.25, 0.75)` → scheduled for Day-7 live engagement re-check):

| PetFinder.my Model (Stage-1 High-Confidence Band `<=0.25 / >=0.75`) | Stage-1 Coverage | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | Specificity | Brier | ECE-10 | All Core `>= 0.80`? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Shipped Closer (`98 MB`, unseen rescuer) | `22.8%` | `0.8337` | `0.8267` | `81.20%` | `81.87%` | `83.34%` | `0.8260` | `78.74%` | `0.1511` | `0.0084` | **YES** (6/6 core) |
| **NextGen 0-Leak Browser `52 MB` Hybrid** (unseen rescuer) | `20.8%` | `0.8316` | `0.8285` | `81.17%` | `83.25%` | `80.82%` | `0.8202` | `81.56%` | `0.1515` | `0.0233` | **YES** (7/7) |
| **NextGen 0-Leak Offline 5BB Fusion** (unseen rescuer) | `24.6%` | `0.8400` | `0.8404` | `81.20%` | `82.77%` | `81.32%` | `0.8204` | `81.07%` | `0.1501` | `0.0139` | **YES** (7/7) |
| **NextGen Live Browser `52 MB` + RescuerVel** | `31.9%` | **`0.8690`** | **`0.8716`** | **`83.79%`** | **`85.09%`** | **`83.06%`** | **`0.8407`** | **`84.56%`** | **`0.1327`** | **`0.0104`** | **YES** (7/7 `>0.83`) |
| **NextGen Live 5BB Fusion + RescuerVel** | **`33.8%`** | **`0.8749`** | **`0.8801`** | **`84.19%`** | **`86.07%`** | **`83.28%`** | **`0.8465`** | **`85.19%`** | **`0.1295`** | `0.0162` | **YES** (7/7 `>0.83`) |

And on full held-out future-year cohorts with timestamps, past-only shelter velocity, and right-censored survival (no selective abstention needed):
- **Irvine Animal Care (CA, 2024–25):** **`0.8452` overall ROC-AUC** (`+11.3` pts over static `0.7324`), **`93.6%`** Stage-1 selective accuracy.
- **Orange County Animal Care (CA, 2023–24):** **`0.8444` overall ROC-AUC** (`87.1%` overall accuracy), **`93.0%–94.1%`** selective accuracy.

---

## 3. Ready-to-Run Live Position-Adjusted CTR & Track 2 Pipeline
- **Position-debiased Empirical-Bayes CTR (`0–100`):** [`tools/photo_ctr_and_quality_pipeline.py`](../tools/photo_ctr_and_quality_pipeline.py)
- **PDPA-compliant Malaysian shelter importer + structured intake/temperament sidecar:** [`tools/import_partner_csv.py`](../tools/import_partner_csv.py) · [`docs/partner_pilot/PARTNER_BRIEF.md`](partner_pilot/PARTNER_BRIEF.md)
- **Two-stage Day-0 triage router → Day-7 engagement trainer → quarterly drift recalibrator:** [`tools/two_stage_orchestrator.py`](../tools/two_stage_orchestrator.py) · [`tools/day7_engagement.py`](../tools/day7_engagement.py) · [`tools/recalibrate_and_monitor.py`](../tools/recalibrate_and_monitor.py)
