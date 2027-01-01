# Priority 3 Report: Zero-Leak Multimodal Fusion, Multi-Photo Diversity & Discrete-Time Survival

**Reproduce:** `python tools/priority3_fusion.py`  
**Private outputs:** `data/review/priority3_fusion/metrics.json`, `oof.npz`  
**Scope:** Strictly the `12,760` PetFinder.my development listings partitioned into **`4,718` connected components with `0` cross-fold leaks** (exact SHA-256 photo, near-duplicate DINO+SigLIP, exact description `>=40` chars, and `RescuerID` merged). Locked 15% rescuer holdout untouched; `app/` and `app/models/` untouched.

> **Integrity Note:** An initial exploratory pass accidentally ran the full-data deployed `app/models/photo_model.onnx` on development rows (leaking its in-sample `PhotoRisk` training weights). That cache was immediately deleted and replaced with 100% leak-free deterministic multi-photo pixel statistics (resolution, aspect ratio, brightness, contrast, saturation, sharpness across photos 1–3) alongside strictly frozen pretrained vision/text encoders.

---

## 1. Zero-Leak 5-Fold Comparison Across Browser & Research Tiers

| Model (All 0 Cross-Fold Leaks) | ROC-AUC | Δ AUC vs Closer (99% CI) | Brier | 5-Bin RPS | Acc @ 50% | Top-20% | Sel 28/72 Acc @ Cov | Sel 25/75 Acc @ Cov | Kittens (50%) | Malay AUC | 1 vs 4 AUC | Gate |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Shipped Closer reference (98 MB 8-bit) | `0.71924` | baseline | `0.21358` | — | `65.81%` | — | — | — | `75` | — | `0.8364` | Shipped |
| `p3_browser_6mb_multiphoto` (pixel stats + tab + text) | `0.69760` | `-0.02165 [-0.0306, -0.0143]` | `0.22013` | `0.14567` | `64.37%` | `76.4%` | `78.4% @ 23.6%` | `80.5% @ 15.8%` | `55` | `0.674` | `0.8098` | FAIL |
| `p3_browser_52mb_4bit_multiphoto` (4-bit PE + MP + surv) | `0.71729` | `-0.00196 [-0.0074, +0.0033]` | `0.21419` | `0.14148` | `66.04%` | `78.0%` | `79.1% @ 29.0%` | **`81.3% @ 20.8%`** | `83` | **`0.699`** | `0.8353` | FAIL |
| `p3_browser_98mb_8bit_multiphoto` (8-bit PE + MP + surv) | `0.71852` | `-0.00073 [-0.0060, +0.0045]` | `0.21382` | `0.14110` | `66.18%` | `77.8%` | `78.9% @ 29.5%` | `81.3% @ 21.1%` | `86` | `0.688` | `0.8402` | FAIL |
| `p3_browser_98mb_plus_e5` (+ dense multilingual E5) | `0.71915` | `-0.00009 [-0.0053, +0.0053]` | `0.21365` | `0.14102` | `66.44%` | `78.0%` | `78.8% @ 30.0%` | `80.9% @ 21.6%` | `82` | `0.689` | `0.8425` | FAIL |
| `p3_full_research_pure_survival` (5-BB + All-Photo + E5 + Meta) | `0.72455` | `+0.00530 [+0.0000, +0.0114]` | `0.21192` | `0.14009` | `66.87%` | `78.4%` | `79.0% @ 32.3%` | `81.2% @ 24.5%` | `101` | `0.693` | `0.8480` | **PASS** (offline) |
| **`p3_full_research_ceiling_0leak`** (5-BB + All-Photo + Div + E5 + Meta + Hybrid) | **`0.72580`** | **`+0.00655 [+0.0013, +0.0122]`** | **`0.21138`** | **`0.13978`** | **`66.98%`** | **`78.6%`** | **`79.2% @ 32.5%`** | **`81.2% @ 24.6%`** | **`104`** | `0.697` | **`0.8500`** | **PASS** (offline) |

---

## 2. Key Conclusions Across Priorities 1, 2 & 3

1. **Offline Day-0 Zero-Leak Ceiling Cleared `+0.005` (`0.72580` AUC, `99% CI [+0.0013, +0.0122]`):** Combining all 5 frozen vision backbones (`DINOv2 + SigLIP2 + PE-Core + EVA-02 + ConvNeXt`), all-photo pooling + within-listing photo diversity (`photo1 − mean`), multilingual `E5`, Google Vision/NLP JSON features, and our discrete-time survival + non-linear meta-stack reached **`0.72580` AUC**, **`0.21138` Brier**, **`0.13978` 5-bin RPS**, **`0.8500` Speed 1 vs 4 AUC**, **`104` single-kitten hits (+39%)**, and **`81.2%` selective accuracy** (`<=0.25 / >=0.75`).
2. **Browser-Sized Day-0 Models Stayed Below Gate (`app/` Unchanged):** Even with multi-photo pixel statistics, survival hazards, and non-linear stacking, single-encoder browser models plateaued at `0.7173–0.7192` on zero-leak splits (though the 52 MB 4-bit survival stack matched 98 MB Closer's accuracy at `66.04%` with `0.699` Malay AUC and `81.3%` selective `25/75` accuracy).
3. **Comparing Priority 2 vs Priority 3 Proves the Diagnosis Quantitatively:**
   - **Priority 3 (squeezing 5 huge vision backbones + E5 + Google Vision/NLP on static Day-0 data):** `+0.00655` AUC (`0.7192 → 0.7258`), `Speed 2 vs 3` still stuck at `0.577`.
   - **Priority 2 (adding exact intake timestamps + past-only shelter congestion/velocity + right-censored survival on real Austin & Long Beach shelters, [PRIORITY12_SHELTER_TEMPORAL.md](PRIORITY12_SHELTER_TEMPORAL.md)):** **`+0.0225` to `+0.0307` AUC** (`3.5x–4.7x` larger gain than 5 giant neural encoders!), Brier cut by **`-0.014`**, ECE cut nearly in half!
   - **Priority 1 (Track 2 live Malaysian Week-1 views/inquiries/reply-time):** Not available in any public dataset due to PDPA/platform privacy; ready to collect via [PARTNER_BRIEF.md](partner_pilot/PARTNER_BRIEF.md) and [import_partner_csv.py](../tools/import_partner_csv.py).
