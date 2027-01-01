# All Priorities Execution Report — Unified 8-Parameter & Sponsor Impact Audit

> **Superseded, December 30, 2026. Do not quote the history or sponsor gains below.** The "RescuerVel" rows and the
> +290 to +306 funded plans used random folds, so later listings and litter siblings could count as history.
> The past-only replay is in [SLOW_RISK.md](SLOW_RISK.md) and the notebook.

**Reproduce:**
```powershell
python tools/unified_survival_pipeline.py
python tools/sponsor_upgrade_replay.py
node --test tests/test_backend_escrow.mjs
python -m pytest tests/ --ignore=tests/test_v8.py -q
```
**Outputs:** `data/review/nextgen_unified/metrics.json`, `oof.npz`, `sponsor_replay.json`  
**Scope:** Zero edits to `app/` frontend, styling, or shipped `app/models/`. Locked 15% rescuer holdout untouched.

---

## 1. Unified 8-Parameter Comparison (`12,760` PetFinder.my Development Listings)

| Model / Tier | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | Brier | ECE-10 | Kitten Recall @ 50% | Kitten Day-21 Adv @ 35% (FPR) | Malay AUC | Sel 25/75 Acc @ Cov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Shipped Profile (`LGBM + Text`) | `0.6942` | `0.6895` | `64.37%` | `65.20%` | `61.14%` | `0.6310` | `0.2212` | `0.0111` | `9.0%` | `35.9%` (`21.6%`) | `0.662` | `79.5% @ 18.6%` |
| Shipped Closer (`98 MB` PE-Core) | `0.7192` | `0.7124` | `65.81%` | `66.14%` | `64.30%` | `0.6520` | `0.2136` | `0.0070` | `12.1%` | `43.4%` (`23.2%`) | `0.675` | `81.2% @ 22.8%` |
| **NextGen 0-Leak Browser `52 MB` Hybrid** (47% smaller) | `0.7169` | `0.7119` | `66.04%` | `66.62%` | `63.84%` | `0.6520` | `0.2144` | `0.0096` | `15.4%` | `48.7%` (`27.2%`) | `0.693` | `81.2% @ 20.8%` |
| **NextGen 0-Leak Offline 5BB Fusion** | `0.7258` | `0.7222` | `66.98%` | `68.03%` | `63.65%` | `0.6577` | `0.2114` | `0.0095` | `16.7%` | `46.9%` (`25.4%`) | `0.697` | `81.2% @ 24.6%` |
| **NextGen Live Browser `52 MB` + RescuerVel** | **`0.7618`** | **`0.7621`** | **`68.91%`** | **`69.74%`** | **`66.42%`** | **`0.6804`** | **`0.1982`** | `0.0107` | **`22.2%`** | **`52.6%` (`21.1%`)** | **`0.783`** | **`83.8% @ 31.9%`** |
| **NextGen Live 5BB Fusion + RescuerVel** | **`0.7682`** | **`0.7701`** | **`69.88%`** | **`70.42%`** | **`68.20%`** | **`0.6929`** | **`0.1956`** | **`0.0089`** | **`26.4%`** | **`52.1%` (`19.3%`)** | **`0.783`** | **`84.2% @ 33.8%`** |

---

## 2. Downstream Fundraising Impact Across `1,825` Simulated `RM 1,500` Sponsor Pools
*Replayed directly through the exact JS `allocateSponsorPool` (`app/src/fundraising.js`) at fixed profile costs:*

| Ranking Model | Risk-First Share (`Long Covered`) | Protected Litter Share (`Long Covered`, `Litter %`) | **Protected + 15% Medical Ring-Fence** (`Long Covered`, `Litter %`, `Serious Med %`) | Balanced (`Long Covered`) |
|---|---:|---:|---:|---:|
| Shipped Profile (`0.694`) | `67.80%` (`1,994`) | `67.79%` (`2,023`, `21.2%`) | `67.79%` (`2,018`, `21.2%`, `44.6%` vs `40.1%`) | `67.20%` (`2,304`) |
| Shipped Closer (`0.719`) | `69.91%` (`2,170`) | `69.88%` (`2,207`, `19.8%`) | `69.86%` (`2,202`, `19.7%`, `48.4%` vs `43.1%`) | `69.30%` (`2,498`) |
| NextGen 0-Leak Browser `52 MB` | `69.87%` (`2,130`) | `69.69%` (`2,167`, `21.3%`) | `69.68%` (`2,162`, `21.3%`, `46.0%` vs `44.6%`) | `68.89%` (`2,468`) |
| NextGen 0-Leak Offline 5BB | `71.18%` (`2,170`) | `71.03%` (`2,190`, `21.7%`) | `71.02%` (`2,188`, `21.7%`, **`50.5%`** vs `44.4%`) | `70.11%` (`2,481`) |
| NextGen Live `52 MB` + RescuerVel | `72.96%` (`2,290`) | `73.02%` (`2,329`, `21.5%`) | `72.98%` (`2,323`, `21.5%`, `40.7%` vs `35.2%`) | `72.35%` (`2,594`) |
| **NextGen Live 5BB + RescuerVel** | **`73.35%`** (`2,287`) | **`73.36%`** (`2,318`, **`22.1%`**) | **`73.35%`** (`2,313`, `22.0%`, `40.4%` vs `33.4%`) | **`72.81%`** (**`2,596`**) |

- Feeding live returning-rescuer + survival scores into the sponsor allocator increases fully funded long-stay plans by **`+290` to `+306`** at the exact same `RM 1,500` budget while **raising** litter coverage (`21.2% → 22.1%`), and the **15% medical ring-fence** lifts serious-injury coverage by **`+4.5` to `+7.0` percentage points** with virtually zero drop in long-stay share (`<= 0.04%`).

---

## 3. Infrastructure & Readiness Upgrades Completed

1. **Track 2 Structured Schema + Weekly Active Confirmation:** Upgraded [`DAY0_LISTING_TEMPLATE.csv`](partner_pilot/DAY0_LISTING_TEMPLATE.csv) and [`tools/import_partner_csv.py`](../tools/import_partner_csv.py) to capture PDPA-scrubbed intake condition, weight, temperament, good-with-kids/pets, vet severity tier, and `last_confirmed_active_at` in `enrichment.jsonl` without breaking `prospective.py`.
2. **Quarterly Rolling Recalibration & Subgroup Drift Monitor:** Added [`tools/recalibrate_and_monitor.py`](../tools/recalibrate_and_monitor.py) (Platt/temperature scaling + isotonic recalibration + global `ECE <= 0.03` & subgroup bias alerts).
3. **Production Escrow Worker Upgrades:** Added `computeMedicalRingFenceBudget()` (15% emergency medical split) and authenticated `POST /api/admin/recalibration-audit` to [`reference-backend/cloudflare-worker.js`](../reference-backend/cloudflare-worker.js) (`8/8` tests passing in `tests/test_backend_escrow.mjs`).
4. **Native-Resolution Blur/Face Tip Gate:** `lapCenter50()` is already deployed in `app/src/photo.js` (`0.85` in-domain precision in `verified_photo_tips_v2/paw_in_domain_calibration.json`); Blur & Face tips properly remain disabled until two-reviewer human labeling of `pilot_200` and `sealed_600` passes `>= 0.80` precision in `tools/evaluate_sealed_oxford.py` (never fabricated).
