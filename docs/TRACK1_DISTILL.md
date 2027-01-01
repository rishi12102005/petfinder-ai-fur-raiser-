# Track 1: Leak-Free Inner-Fold V4 Distillation into Browser-Sized Student

## Protocol, fixed on 28 December 2026 before any Track 1 score

- **Rows & Folds:** The 12,760 development listings (`development_rows()`). Outer `GroupKFold(5)` by `RescuerID`, inner `GroupKFold(3)` by `RescuerID`. The 15% rescuer holdout is **not** read or touched.
- **Zero-Leakage Teacher:** Inside each outer training split `tr`, the V4 multimodal teacher (all-photo `dino` + `siglip`, first-photo `vision224`, `pe_browser`, `e5`, `language256`, 5-speed LGBM, and direct + boundary-MoE stacks) is fitted strictly via inner `GroupKFold(3)` over `tr`. Outer validation fold `va` labels and rows are never seen by the teacher, projections, scalers, or student.
- **Browser-Available Student Inputs (Zero Extra Model Downloads):**
  1. Shipped `LightGBM + Text Blend` profile probability (`profile_logit`), already loaded on initial visit.
  2. Shipped 6 MB MobileNetV3-Large standard photo shift (`std_shift`), already computed when a user checks a photo.
  3. Fold-local 4-target multi-speed Ridge projections (`[y, speed==2, speed==3, speed==4]`) of the browser PE-Core embedding (`pe_browser` for 8-bit 98 MB or `int4_block128` for 4-bit 52 MB).
  4. Compact browser-tabular conditional timing probabilities (`P(>0d), P(>7d), P(>30d), P(>90d)`) fitted strictly on `tr` using the exact 36 browser tabular features.
  5. Explicit bilinear interactions between visual signals and key profile subgroups (`is_cat`, `log1p(Age)`, `is_kitten`, `is_puppy`, `is_litter`, `has_injury`, `profile_logit`).
- **Pre-Registered Student Heads (Trained on Inner-Fold V4 Soft Logits + Ground Truth):**
  - `linear_plus`: Regularized `Ridge` distilling inner V4 teacher logits + `LogisticRegression` calibration on outer training split.
  - `gbdt`: Shallow `LGBMRegressor` (`num_leaves=8, n_estimators=120, learning_rate=0.04, min_child_samples=60, colsample_bytree=0.7`) distilling inner V4 teacher logits (exportable to the existing JS LightGBM evaluator in `app/src/inference.js`).
  - `mlp`: 3-seed averaged `MLPRegressor((48, 24), alpha=0.5, early_stopping=True)` distilling inner V4 teacher logits.
  - **Primary Pre-Registered Candidate:** `student8_blend` (`0.5 * linear_plus + 0.5 * gbdt` on 8-bit PE-Core, 98 MB).
  - **Compact Pre-Registered Candidate:** `student4_blend` (`0.5 * linear_plus + 0.5 * gbdt` on 4-bit PE-Core, 52 MB — 47% smaller download).
  - Listings without photos (`PhotoAmt == 0`) always retain their exact shipped profile probability.

### Promotion Gate (All 4 Must Hold vs Shipped Closer: AUC 0.71924, Brier 0.21358)

1. **ROC-AUC ≥ 0.72424** (`≥ +0.0050` above shipped Closer) on all 12,760 development listings.
2. **Paired 99% rescuer-bootstrap interval** (2,000 draws over unique `RescuerID`s) of `(AUC_candidate - AUC_closer)` is strictly above `0`.
3. **Brier score ≤ 0.21358** and **10-bin ECE ≤ 0.015**.
4. **Subgroup safety:** Solo kitten (`Age < 4, Quantity == 1, Type == 2`) and solo puppy (`Age < 4, Quantity == 1, Type == 1`) long-wait hits at `0.50` cutoff (and top-20% review capacity) are not fewer than shipped Closer.

If the gate fails, the shipped website models in `app/models/` remain unchanged.

## Result: gate failed, website model unchanged

Run with `python tools/track1_distill.py`. Private outputs are in `data/review/track1_distill/` (`metrics.json`, `oof.npz`). Every outer fold used a strictly inner-fold (`GroupKFold(3)`) V4 teacher (`inner OOF AUCs: 0.73315, 0.72338, 0.71864, 0.72655, 0.72375`) and strictly inner-fold student projections and Platt calibration.

| Model | Encoder | ROC-AUC | Delta vs Closer | 99% Rescuer CI | Brier | ECE | Acc | Top-20% Prec | Kitten TP (`75`) | Puppy TP (`575`) | Gate |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| Shipped Closer (`pe.onnx`) | 98 MB (8-bit) | .71924 | — | — | .21358 | .0070 | 65.81% | 77.78% | 75 | 575 | Shipped |
| `student8_linear_plus` | 98 MB (8-bit) | .72121 | +.00197 | [-.00164, +.00545] | .21299 | .0093 | 66.46% | 78.33% | 99 | 569 | Failed |
| `student8_gbdt` | 98 MB (8-bit) | .72052 | +.00128 | [-.00200, +.00440] | .21318 | .0099 | 66.53% | 78.13% | 93 | 555 | Failed |
| `student8_mlp` | 98 MB (8-bit) | .72134 | +.00210 | [-.00178, +.00573] | .21295 | .0081 | 66.48% | 78.17% | 97 | 559 | Failed |
| **`student8_blend` (primary)** | **98 MB (8-bit)** | **.72118** | **+.00193** | **[-.00144, +.00512]** | **.21296** | **.0090** | **66.47%** | **78.13%** | **96** | **562** | **Failed** |
| `student8_blend3` | 98 MB (8-bit) | .72134 | +.00209 | [-.00149, +.00542] | .21292 | .0098 | 66.48% | 78.21% | 94 | 562 | Failed |
| `student4_linear_plus` | 52 MB (4-bit) | .71924 | -.00000 | [-.00363, +.00377] | .21361 | .0082 | 66.62% | 78.25% | 95 | 562 | Failed |
| `student4_gbdt` | 52 MB (4-bit) | .71909 | -.00016 | [-.00366, +.00338] | .21366 | .0121 | 66.50% | 77.19% | 86 | 544 | Failed |
| `student4_mlp` | 52 MB (4-bit) | .71975 | +.00050 | [-.00344, +.00446] | .21346 | .0137 | 66.72% | 77.39% | 94 | 560 | Failed |
| **`student4_blend` (compact)** | **52 MB (4-bit)** | **.71951** | **+.00027** | **[-.00331, +.00393]** | **.21350** | **.0124** | **66.62%** | **77.74%** | **92** | **558** | **Failed** |
| `student4_blend3` | 52 MB (4-bit) | .71967 | +.00043 | [-.00324, +.00417] | .21345 | .0127 | 66.71% | 77.59% | 94 | 560 | Failed |
| V4 Teacher (reference, >1 GB) | Multi-encoder | .73180 | +.01255 | — | .20944 | .0126 | 67.45% | 79.27% | 110 | 573 | Research only |

### Diagnostic Takeaways

1. **Consistent but sub-threshold distillation transfer:** `student8_blend` beat shipped Closer in **all 5 outer rescuer folds** (`+.00082` to `+.00275`), improving Brier (`.21358 → .21296`), overall accuracy (`65.81% → 66.47%`), top-20% precision (`77.78% → 78.13%`), and solo kitten detection (`75 → 96` hits, `+28%`), while keeping ECE at `0.0090`. However, overall AUC gain (`+.00193`, 99% CI `[-.00144, +.00512]`) fell short of the `+.005` gate and solo puppy hits dipped (`575 → 562`).
2. **Boundary remains immovable without engagement data:** Categories 2 vs 3 AUC stayed flat at `.574–.576` (vs `.579` closer and `.580` V4).
3. **4-bit compression takeaway:** `student4_mlp` (`52 MB` encoder, 47% smaller download) matched shipped 98 MB Closer on AUC (`.71975` vs `.71924`) and Brier (`.21346` vs `.21358`) with higher accuracy (`66.72%`) and kitten hits (`94` vs `75`), but did not clear the `+.005` AUC gate or puppy-hit parity (`560` vs `575`).
4. **Conclusive decision:** Both Track 1 distillation (`.7213` ceiling on single-photo PE-Core) and V8 / V8-Photo fine-tuning (`.7198`) confirm that **further modeling on the same 12,760 static listings yields only `+.001` to `+.002` AUC**. Keep the shipped website models unchanged and prioritize **Track 2** (prospective fresh listings + days 1–7 engagement telemetry with Malaysian shelter partners via `tools/prospective.py` and `tools/day7_engagement.py`).

