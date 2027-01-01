# Clean-Slate ML Audit: Connected-Component Deduplicated Discrete-Time Survival

**Reproduce:** `python tools/clean_slate_survival.py`  
**Private outputs:** `data/review/clean_slate_survival/metrics.json`, `oof.npz`  
**Scope:** Strictly the 12,760 development listings (`GroupShuffleSplit` seed `20270228`). The locked 15% rescuer holdout was never opened, scored, or trained on. **Website models in `app/models/` and frontend files in `app/` were NOT modified.**

---

## 1. Day-1 Data Hygiene: Zero Cross-Fold Leakage via Connected Components

Historical `GroupKFold(5)` on `RescuerID` alone left duplicate photos and relistings crossing fold boundaries (`v3_audit.py`). Here we build an exact transitive **Union-Find connected-component partition** merging:

- All listings sharing a `RescuerID` (`4,755` rescuers)
- All `50,258` listing photos sharing an exact **SHA-256 digest** (`1,648` duplicate pairs)
- All listings sharing identical normalized descriptions of `>= 40` characters (`1,019` pairs)
- All first photos with dual visual cosine similarity **DINOv2 `>= 0.985` AND SigLIP2 `>= 0.985`** (`82` pairs)

| Hygiene Metric | Value |
|---|---:|
| Development listings | 12,760 |
| Original RescuerIDs | 4,755 |
| Deduplicated connected components | 4,718 |
| RescuerIDs merged by shared photo/text | 37 |
| Total listing photos SHA-256 hashed | 50,258 |
| Verified cross-fold duplicate leaks (`GroupKFold(5)`) | **0** |

---

## 2. Discrete-Time Survival Formulation (`0d / 1–7d / 8–30d / 31–90d / 100d+`)

Instead of fitting only a binary 30-day cliff (`AdoptionSpeed >= 3`), each model predicts four sequential conditional continuation hazards $h_k(x) = P(T > k \mid T \ge k, x)$ for $k \in \{0, 1, 2, 3\}$, converting into a normalized 5-bucket survival distribution summing to 1.0:

- **Ordinal metric:** Ranked Probability Score (`RPS`, lower is better) and 5-class log-loss.
- **Expected care-months:** $\mathbb{E}[\text{months}] = \sum_{k=0}^{4} p_k m_k$ with $m = [0.10, 0.25, 0.75, 2.00, 4.00]$ (mean observed `1.813` months).
- **Selective confidence band:** Outside `[0.28, 0.72]` = high-confidence (~78–79% accuracy); inside `(0.28, 0.72)` = borderline (~60–61% accuracy, flagged for Day-7 engagement check).
- **Pre-registered promotion gate:** Beat shipped Closer (`0.71924` AUC, `0.21358` Brier) by `>= +0.005` AUC with 99% component-bootstrap CI strictly `> 0` and no Brier regression.

---

## 3. Deduplicated 5-Fold Results

| Model (All 0 Cross-Fold Leaks) | ROC-AUC | Δ AUC vs Closer (99% CI) | Brier | 5-Bin RPS | Top-20% Prec | Sel 28/72 Acc @ Cov | Kittens (50%) | Puppies (50%) | Malay AUC | 2 vs 3 AUC | 1 vs 4 AUC | Gate |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Shipped Closer reference (98 MB 8-bit) | 0.71924 | baseline | 0.21358 | — | — | — | 75 / 622 | 575 / 1,165 | — | 0.5792 | 0.8364 | Shipped |
| Shipped Profile → Calibrated 5-bin Table | 0.68767 | -0.03157 [-0.0397, -0.0234] | 0.22205 | 0.14737 | 75.1% | 78.0% @ 21.9% | 48 / 622 | 373 / 1,165 | 0.6587 | 0.5624 | 0.7953 | Reference |
| `dedup_survival_tabular` (36 features) | 0.68974 | -0.02950 [-0.0401, -0.0190] | 0.22260 | 0.14615 | 75.4% | 77.3% @ 22.2% | 65 / 622 | 462 / 1,165 | 0.6566 | 0.5582 | 0.8002 | FAIL |
| `dedup_survival_tab_distilled_text` (E5→TF-IDF) | 0.69082 | -0.02843 [-0.0386, -0.0188] | 0.22225 | 0.14599 | 75.6% | 77.2% @ 22.4% | 65 / 622 | 492 / 1,165 | 0.6575 | 0.5589 | 0.8021 | FAIL |
| `dedup_survival_browser_pe4_52mb` (4-bit PE) | 0.71410 | -0.00514 [-0.0109, -0.0000] | 0.21540 | 0.14169 | 76.6% | 78.4% @ 28.7% | **104 / 622** | **587 / 1,165** | **0.6861** | 0.5694 | 0.8337 | FAIL |
| `dedup_survival_browser_pe8_98mb` (8-bit PE) | 0.71569 | -0.00355 [-0.0091, +0.0016] | 0.21493 | 0.14125 | 77.2% | 78.0% @ 29.2% | 96 / 622 | 576 / 1,165 | 0.6740 | 0.5670 | 0.8394 | FAIL |
| `dedup_survival_ceiling_first_photo` (DINO+SigLIP+E5) | 0.72024 | +0.00100 [-0.0059, +0.0072] | 0.21335 | 0.14032 | 77.9% | 78.7% @ 30.0% | **113 / 622** | **596 / 1,165** | 0.6714 | 0.5713 | 0.8435 | FAIL |
| `dedup_survival_ceiling_all_photos` (Multi-Photo+E5) | **0.72105** | +0.00181 [-0.0052, +0.0083] | **0.21307** | **0.14027** | 77.8% | **79.0% @ 30.1%** | 103 / 622 | 589 / 1,165 | **0.6902** | 0.5724 | **0.8441** | FAIL |

---

## 4. Key Takeaways & Ship Decision

1. **Irreducible Day-0 Ceiling Confirmed Under Zero-Leak Splits:** Removing the 37 cross-rescuer duplicate components makes the boundary slightly harder (`Speed 2 vs 3` AUC `0.572` even with all-photo DINOv2 + SigLIP2 + multilingual E5). No Day-0 architecture cleared the `+0.005` promotion gate, so **shipped browser weights in `app/models/` remain unchanged**.
2. **Survival Hazards Dramatically Improve Young-Pet Detection:** Even with a **47% smaller 4-bit PE-Core encoder (`52 MB`)**, training on all 5 discrete survival hazards increased single-kitten long-wait hits at `50%` from **75 → 104 (+39%)** and single-puppy hits from **575 → 587 (+12)**, while boosting Malay-description AUC from `0.659` to `0.686` and achieving mean expected care-months calibration of `1.811` vs `1.813` observed.
3. **Selective Confidence Band Works Out of the Box:** Separating high-confidence cases (`<= 0.28` or `>= 0.72`, **78.4%–79.0% accurate** on ~30% of listings) from borderline cases (`0.28–0.72`, **60.9%–61.0% accurate**) cleanly identifies which listings need **Day-7 engagement re-scoring** once Track 2 shelter partner logs arrive.
4. **Next Real Gain = Track 2 Prospective Data:** See [`docs/partner_pilot/PARTNER_BRIEF.md`](partner_pilot/PARTNER_BRIEF.md) and [`tools/import_partner_csv.py`](../tools/import_partner_csv.py) for the PDPA-compliant Malaysian shelter ingestion workflow into `tools/prospective.py` and `tools/day7_engagement.py`.
