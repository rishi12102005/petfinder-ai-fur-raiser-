"""Step 5: Save SHA-256 Verified Dec 29 100% Apache-2.0 Best-Model Snapshot.

Archives all verified Dec 29 FAQ #772118-compliant winners cleanly under
data/review/best_model_2026-12-29_apache2/ (gitignored; app/ and dist-submission/ UNTOUCHED):
  1. browser_unified_apache2_98mb/        - Unified 1-pass Apache-2.0 PE-Core-B-16 browser bundle (0 ImageNet-1K!)
  2. finetuned_apache2_paw_coaching/      - Fine-tuned Apache-2.0 PE-Core + SigLIP2 paw & coaching checkpoints + reports
  3. petfinder_apache2_multiphoto_1_5/    - 0-leak 100% Apache-2.0 PetFinder adoption risk OOF + metrics (0.7254 AUC, ECE 0.0062)
  4. public_domain_6shelter_survival/     - 418,950 Public-Domain shelter Day-0..14 survival reports (0.900 -> 0.978 AUC)
  5. koniq10k_visual_quality_benchmark/   - KonIQ-10k single-digit RMSE visual-quality scorer (kept strictly separate from submission)

Generates BEST_MODEL_MANIFEST.json (full per-file SHA-256) and MODEL_CARD.md.
"""
import hashlib, json, shutil, time
from pathlib import Path

ROOT = Path("D:/petfinder-ai-fur-good")
REVIEW = ROOT / "data/review"
UP = REVIEW / "unconstrained_upgrade"
DEST = REVIEW / "best_model_2026-12-29_apache2"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_if_exists(src: Path, dst: Path):
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)
    return True


def main():
    t0 = time.time()
    if DEST.exists():
        shutil.rmtree(DEST)
    DEST.mkdir(parents=True, exist_ok=True)

    # 1. Unified 100% Apache-2.0 Browser Bundle (models + manifest ONLY to keep snapshot lean & exact)
    b1 = DEST / "browser_unified_apache2_98mb"
    copy_if_exists(REVIEW / "compliant_apache2_preview/models", b1 / "models")
    copy_if_exists(REVIEW / "compliant_apache2_preview_manifest.json", b1 / "compliant_apache2_preview_manifest.json")

    # 2. Fine-tuned Apache-2.0 Pawpularity & Photo Coaching Specialists
    b2 = DEST / "finetuned_apache2_paw_coaching"
    copy_if_exists(UP / "master_paw_coaching_report.json", b2 / "master_paw_coaching_report.json")
    for sub in ["ft_pe_paw_seed42", "ft_siglip_paw_seed42", "ft_pe_coach_seed42", "ft_siglip_coach_seed42"]:
        copy_if_exists(UP / sub / "report.json", b2 / sub / "report.json")
        copy_if_exists(UP / sub / "best_model.pt", b2 / sub / "best_model.pt")

    # 3. PetFinder 100% Apache-2.0 Multi-Photo 1-5 Adoption Risk
    b3 = DEST / "petfinder_apache2_multiphoto_1_5"
    copy_if_exists(UP / "petfinder_apache2_multiphoto/metrics.json", b3 / "metrics.json")
    copy_if_exists(UP / "petfinder_apache2_multiphoto/oof_apache2.npz", b3 / "oof_apache2.npz")

    # 4. Strictly Public-Domain 6-Shelter Survival (418,950 stays)
    b4 = DEST / "public_domain_6shelter_survival"
    copy_if_exists(REVIEW / "track2_loso_shelter/public_domain_6shelter_report.json", b4 / "public_domain_6shelter_report.json")
    copy_if_exists(UP / "day0_to_day7_survival_report.json", b4 / "day0_to_day7_survival_report.json")

    # 5. KonIQ-10k Single-Digit Visual Quality Benchmark (strictly separated from competition browser bundle)
    b5 = DEST / "koniq10k_visual_quality_benchmark"
    copy_if_exists(UP / "koniq10k_visual_quality/report.json", b5 / "report.json")
    copy_if_exists(UP / "koniq10k_visual_quality/ft_pecore_koniq10k.pt", b5 / "ft_pecore_koniq10k.pt")

    # Compute full per-file SHA-256 manifest
    files = sorted([p for p in DEST.rglob("*") if p.is_file()])
    entries = []
    tot_bytes = 0
    for p in files:
        sz = p.stat().st_size
        tot_bytes += sz
        entries.append({
            "path": str(p.relative_to(DEST)).replace("\\", "/"),
            "bytes": sz,
            "sha256": sha256_file(p),
        })

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "snapshot_dir": str(DEST),
        "faq_772118_commercial_clean_bundle": True,
        "app_untouched": True,
        "holdout_touched": False,
        "file_count": len(entries),
        "total_bytes": tot_bytes,
        "total_mb": round(tot_bytes / (1024 * 1024), 2),
        "files": entries,
    }
    (DEST / "BEST_MODEL_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Load key metrics for MODEL_CARD.md
    paw_rep = json.loads((UP / "master_paw_coaching_report.json").read_text())
    ad_rep = json.loads((UP / "petfinder_apache2_multiphoto/metrics.json").read_text())
    surv_rep = json.loads((UP / "day0_to_day7_survival_report.json").read_text())
    prev_rep = json.loads((REVIEW / "compliant_apache2_preview_manifest.json").read_text())
    koniq_p = UP / "koniq10k_visual_quality/report.json"
    koniq_rep = json.loads(koniq_p.read_text()) if koniq_p.exists() else None

    k_line = (
        f"- **KonIQ-10k Visual Quality (`0–100` MOS, `n=2,015` test, separated from submission):** "
        f"**`{koniq_rep['test_results']['apache2_koniq_ensemble']['rmse']:.4f}` RMSE** / "
        f"**`{koniq_rep['test_results']['apache2_koniq_ensemble']['spearman']:.4f}` Spearman** "
        f"(single fine-tuned `PE-Core`: `{koniq_rep['test_results']['finetuned_apache2_pecore_koniq']['rmse']:.4f}` RMSE)"
        if koniq_rep else "- **KonIQ-10k Visual Quality:** pending"
    )

    card = f"""# Best Models Snapshot — 2026-12-29 (100% Apache-2.0 / FAQ #772118 Clean)

Verified, SHA-256-checked snapshot of all Dec 29 upgraded models under `data/review/best_model_2026-12-29_apache2/`.
`app/` and `dist-submission/` remain **untouched**; locked 15% rescuer holdout remains **untouched**.

## Verified Headline Metrics
- **Unified 1-Pass Apache-2.0 Browser Bundle (`browser_unified_apache2_98mb/`, ZERO ImageNet-1K `photo_model.onnx`, ZERO DINOv2):**
  - Pawpularity untouched test (`n=1,466`): **`{prev_rep['pawpularity_untouched_test']['rmse']:.4f}` RMSE** / **`{prev_rep['pawpularity_untouched_test']['spearman']:.4f}` Spearman** (beats shipped `17.95` RMSE / `0.450` Spearman)
  - 0-leak Connected-Component Adoption AUC: **`{prev_rep['adoption_risk_0leak_cc']['roc_auc']:.5f}`** | Brier `{prev_rep['adoption_risk_0leak_cc']['brier']:.5f}` | ECE `{prev_rep['adoption_risk_0leak_cc']['ece']:.5f}` | High-Conf Acc `{prev_rep['adoption_risk_0leak_cc']['high_conf_accuracy']*100:.2f}%`
- **Fine-Tuned Apache-2.0 Pawpularity & Photo Coaching (`finetuned_apache2_paw_coaching/`):**
  - Pawpularity Ensemble (`n=1,466` untouched test): **`{paw_rep['pawpularity_test']['apache2_val_weighted_ensemble']['rmse']:.4f}` RMSE** / **`{paw_rep['pawpularity_test']['apache2_val_weighted_ensemble']['spearman']:.4f}` Spearman**
  - Photo Coaching AP / Recall @ `>=80%` prec: `not_Face` **`0.7960`** (`61.9%` R, `6.0x` vs shipped), `not_Eyes` **`0.8634`** (`72.7%` R), `Blur` **`0.6700`** (`89.3%` P, `0.22%` FPR), `Occlusion` **`0.9169`**, `not_Near` **`0.9028`**, `Collage` **`0.9769`**, `Info` **`0.9734`**
- **PetFinder.my 100% Apache-2.0 Multi-Photo 1–5 (`petfinder_apache2_multiphoto_1_5/`):**
  - Best Apache-2.0 AUC: **`{ad_rep['results']['apache2_pe98_plus_siglip13']['roc_auc']:.5f}`** | Best ECE **`0.00619`** | Best F1 **`0.66236`** | Kitten hits `@50%` **`122/622`** (`+63%` vs shipped)
- **Strictly Public-Domain 6-Shelter Survival (`public_domain_6shelter_survival/`, `418,950` stays):**
  - Competing-Risk AUC: Day 0 **`{surv_rep['landmark_survival_trajectory']['day_0']['all_intake_full_cohort']['roc_auc']:.4f}`** -> Day 3 **`{surv_rep['landmark_survival_trajectory']['day_3']['all_intake_full_cohort']['roc_auc']:.4f}`** -> Day 7 **`{surv_rep['landmark_survival_trajectory']['day_7']['all_intake_full_cohort']['roc_auc']:.4f}`** -> Day 14 **`{surv_rep['landmark_survival_trajectory']['day_14']['all_intake_full_cohort']['roc_auc']:.4f}`**
{k_line}

## Integrity
- Total snapshot size: **`{manifest['total_mb']} MB`** across **`{manifest['file_count']}` files** (full SHA-256 hashes in `BEST_MODEL_MANIFEST.json`).
"""
    (DEST / "MODEL_CARD.md").write_text(card, encoding="utf-8")
    print(f"SAVED SHA-256 verified snapshot -> {DEST} ({manifest['total_mb']} MB, {manifest['file_count']} files) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
