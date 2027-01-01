"""Step 6: 100% Apache-2.0 Multi-Photo (Photos 1-5) + Pawpularity/Coaching-Finetuned PE-Core + SigLIP2
Adoption Risk Upgrade on PetFinder.my (Strictly Nested 5x4 Zero-Leak Connected-Component CV).

Zero DINOv2, zero ImageNet-1K, zero ConvNeXt/EVA, zero non-commercial weights (100% FAQ #772118 clean).
Uses ONLY Apache-2.0 PE-Core-B-16 + Apache-2.0 SigLIP2-base-patch16-224 on PetFinder.my starter data.

Evaluates on exact Track-1 5-fold connected-component split (n=12,760, 0 cross-fold leaks):
  1. Baseline Track-1 Pure Apache-2.0 PE-Core (1-3) + Tabular/Text
  2. + PE-Core Photos 4 & 5 (extending to full Photos 1-5)
  3. + Pawpularity-FT PE-Core [paw] (Photos 1-3, trained ONLY on Pawpularity -> 0 adoption leak)
  4. + Coaching-FT PE-Core [coach] (Photos 1-3, Blur/Face/Eyes/Occlusion/Near/Collage/Info scores + embs)
  5. + Apache-2.0 SigLIP2-base (Photos 1-3)
  6. Full 100% Apache-2.0 Ensemble vs Old 5-Backbone Ceiling (0.72816) + Solo-Kitten (<4m) Recall Recovery

Outputs saved to data/review/unconstrained_upgrade/petfinder_apache2_multiphoto/ (app/ untouched).
"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT / "tools"))
from clean_slate_survival import build_connected_components
from verify_run import DATA, development_rows

IMG_DIR = DATA / "petfinder-adoption-prediction/train_images"
ENC_DIR = DATA / "review/encoders"
TRACK1_DIR = DATA / "review/track1_multiphoto_distill"
FT_PAW_CKPT = DATA / "review/unconstrained_upgrade/ft_pe_paw_seed42/best_model.pt"
FT_COACH_CKPT = DATA / "review/unconstrained_upgrade/ft_pe_coach_seed42/best_model.pt"
DEST = DATA / "review/unconstrained_upgrade/petfinder_apache2_multiphoto"
DEST.mkdir(parents=True, exist_ok=True)


def decode_224(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)


def extract_photos_with_model(model, mean_v, std_v, pet_ids, photo_nums, cache_path: Path, is_multitask=False, bs=64):
    import torch
    import torch.nn.functional as F
    if cache_path.exists():
        z = np.load(cache_path)
        print(f"[cached] {cache_path.name}", flush=True)
        return {k: z[k] for k in z.files}

    t0 = time.time()
    device = "cuda"
    model = model.to(device).eval()
    mean_t = torch.tensor(mean_v, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std_v, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    n = len(pet_ids)
    out = {}
    for pnum in photo_nums:
        paths, valid_idx = [], []
        for i, pid in enumerate(pet_ids):
            fp = IMG_DIR / f"{pid}-{pnum}.jpg"
            if fp.exists():
                paths.append(fp)
                valid_idx.append(i)
        valid_idx = np.array(valid_idx, dtype=np.int32)
        emb = np.zeros((n, 768), dtype=np.float32)
        paw_pred = np.full(n, np.nan, dtype=np.float32)
        aux_pred = np.full((n, 12), np.nan, dtype=np.float32)
        print(f"  Extracting photo-{pnum} ({len(paths):,} imgs) -> {cache_path.name}...", flush=True)

        with ThreadPoolExecutor(max_workers=8) as pool:
            for s in range(0, len(paths), bs):
                e = min(s + bs, len(paths))
                arrs = list(pool.map(decode_224, paths[s:e]))
                x = torch.from_numpy(np.stack(arrs)).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                x = (x - mean_t) / std_t
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if is_multitask:
                        pl, al, fe = model(x, return_emb=True)
                        paw_pred[valid_idx[s:e]] = (torch.sigmoid(pl) * 100.0).float().cpu().numpy()
                        aux_pred[valid_idx[s:e]] = torch.sigmoid(al).float().cpu().numpy()
                        emb[valid_idx[s:e]] = F.normalize(fe.float(), dim=-1).cpu().numpy()
                    else:
                        fe = model(x)
                        emb[valid_idx[s:e]] = F.normalize(fe.float(), dim=-1).cpu().numpy()

        out[f"emb_{pnum}"] = emb
        out[f"has_{pnum}"] = np.isin(np.arange(n), valid_idx)
        if is_multitask:
            out[f"paw_{pnum}"] = paw_pred
            out[f"aux_{pnum}"] = aux_pred

    np.savez_compressed(cache_path, **out)
    print(f"Saved {cache_path.name} in {time.time()-t0:.1f}s", flush=True)
    return out


def l2n(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def pool_embs(embs_list, has_list):
    n, d = embs_list[0].shape
    sum_e = np.zeros((n, d), dtype=np.float32)
    cnt = np.zeros((n, 1), dtype=np.float32)
    for e, h in zip(embs_list, has_list):
        m = h.astype(np.float32)[:, None]
        sum_e += l2n(e) * m
        cnt += m
    mean_e = l2n(sum_e / np.maximum(cnt, 1.0))
    e1 = l2n(embs_list[0])
    cos_1m = np.sum(e1 * mean_e, axis=1, keepdims=True)
    return e1, mean_e, cos_1m, cnt


def nested_logreg_oof(X, y, has, groups, fold_ids, cs=(0.0005, 0.002, 0.008)):
    oof = np.zeros(len(y), dtype=np.float64)
    for f in range(5):
        va = np.where(fold_ids == f)[0]
        tr = np.where(fold_ids != f)[0]
        tr_h = tr[has[tr]]
        va_h = va[has[va]]
        inner = list(GroupKFold(4).split(tr_h, y[tr_h], groups[tr_h]))
        best_c, best_auc = cs[0], -1.0
        for c in cs:
            ioof = np.zeros(len(tr_h))
            for a, b in inner:
                sc = StandardScaler().fit(X[tr_h[a]])
                m = LogisticRegression(C=c, max_iter=200).fit(sc.transform(X[tr_h[a]]), y[tr_h[a]])
                ioof[b] = m.decision_function(sc.transform(X[tr_h[b]]))
            auc = roc_auc_score(y[tr_h], ioof)
            if auc > best_auc:
                best_auc, best_c = auc, c
        sc = StandardScaler().fit(X[tr_h])
        m = LogisticRegression(C=best_c, max_iter=200).fit(sc.transform(X[tr_h]), y[tr_h])
        mu = m.decision_function(sc.transform(X[tr_h])).mean()
        oof[va_h] = m.decision_function(sc.transform(X[va_h])) - mu
    return oof


def eval_full(y, p, rows):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for i in range(10):
        m = (p >= bins[i]) & (p < bins[i+1] if i < 9 else p <= bins[i+1])
        if m.sum() > 0:
            ece += float(m.mean() * abs(y[m].mean() - p[m].mean()))
    kittens = (rows.Type.to_numpy() == 2) & (rows.Age.to_numpy() < 4) & (rows.Quantity.to_numpy() == 1)
    puppies = (rows.Type.to_numpy() == 1) & (rows.Age.to_numpy() < 4) & (rows.Quantity.to_numpy() == 1)
    top20 = p >= np.percentile(p, 80)
    hc = (p <= 0.25) | (p >= 0.75)
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 5),
        "pr_auc": round(float(average_precision_score(y, p)), 5),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "ece_10": round(float(ece), 5),
        "accuracy": round(float(accuracy_score(y, p >= 0.5)), 5),
        "f1": round(float(f1_score(y, p >= 0.5)), 5),
        "top20_precision": round(float(y[top20].mean()), 5),
        "high_conf_cov": round(float(hc.mean()), 4),
        "high_conf_auc": round(float(roc_auc_score(y[hc], p[hc])), 5),
        "high_conf_acc": round(float(accuracy_score(y[hc], p[hc] >= 0.5)), 5),
        "kitten_hits_50": int(((p >= 0.5) & (y == 1) & kittens).sum()),
        "kitten_hits_35": int(((p >= 0.35) & (y == 1) & kittens).sum()),
        "kitten_total_pos": int(((y == 1) & kittens).sum()),
        "puppy_hits_50": int(((p >= 0.5) & (y == 1) & puppies).sum()),
        "puppy_total_pos": int(((y == 1) & puppies).sum()),
    }


def main():
    t0 = time.time()
    rows = development_rows()
    pet_ids = rows.PetID.to_numpy()
    y = (rows.AdoptionSpeed.to_numpy() >= 3).astype(int)
    has_photo = rows.PhotoAmt.to_numpy() > 0

    t1_oof = np.load(TRACK1_DIR / "oof.npz", allow_pickle=True)
    assert np.array_equal(t1_oof["pet"].astype(str), pet_ids.astype(str)), "PetID alignment mismatch!"
    fold_ids = t1_oof["folds"].astype(int)
    groups = build_connected_components(rows)[0]

    # 1. Extract PE-Core Photos 4 & 5 (extend Track 1's Photos 1-3 -> Photos 1-5)
    c_pe45 = DEST / "pe_photos_45.npz"
    if c_pe45.exists():
        pe_45 = {k: np.load(c_pe45)[k] for k in np.load(c_pe45).files}
        print(f"[cached] {c_pe45.name}", flush=True)
    else:
        pe_bb, pe_m, pe_s = load_pinned_encoder("pe")
        pe_45 = extract_photos_with_model(pe_bb, pe_m, pe_s, pet_ids, [4, 5], c_pe45, is_multitask=False)
        del pe_bb
        torch.cuda.empty_cache()

    # 2. Extract Pawpularity-FT PE-Core [paw] on Photos 1-3 (zero adoption leak!)
    c_ftpaw = DEST / "ft_pe_paw_123.npz"
    if c_ftpaw.exists():
        z = np.load(c_ftpaw)
        ft_paw_123 = {k: z[k] for k in z.files}
        print(f"[cached] {c_ftpaw.name}", flush=True)
    else:
        ft_bb, pe_m, pe_s = load_pinned_encoder("pe")
        ft_paw = MultiTaskPetNet(ft_bb, dim=768, n_aux=12)
        ft_paw.load_state_dict(torch.load(FT_PAW_CKPT, map_location="cpu", weights_only=True))
        ft_paw_123 = extract_photos_with_model(ft_paw, pe_m, pe_s, pet_ids, [1, 2, 3], c_ftpaw, is_multitask=True)
        del ft_paw
        torch.cuda.empty_cache()

    # 3. Extract Coaching-FT PE-Core [coach] on Photos 1-3 (gives 0.86+ AP Blur/Face/Eyes/Occlusion/Near/Collage/Info!)
    c_ftcoach = DEST / "ft_pe_coach_123.npz"
    if c_ftcoach.exists():
        z = np.load(c_ftcoach)
        ft_coach_123 = {k: z[k] for k in z.files}
        print(f"[cached] {c_ftcoach.name}", flush=True)
    else:
        ft_bb2, pe_m, pe_s = load_pinned_encoder("pe")
        ft_coach = MultiTaskPetNet(ft_bb2, dim=768, n_aux=12)
        ft_coach.load_state_dict(torch.load(FT_COACH_CKPT, map_location="cpu", weights_only=True))
        ft_coach_123 = extract_photos_with_model(ft_coach, pe_m, pe_s, pet_ids, [1, 2, 3], c_ftcoach, is_multitask=True)
        del ft_coach
        torch.cuda.empty_cache()

    # 4. Extract Apache-2.0 SigLIP2-base on Photos 2 & 3 (Photo-1 already cached in encoders/siglip.npy!)
    c_sig23 = DEST / "siglip_photos_23.npz"
    if c_sig23.exists():
        z = np.load(c_sig23)
        sig_23 = {k: z[k] for k in z.files}
        print(f"[cached] {c_sig23.name}", flush=True)
    else:
        sig_bb, sig_m, sig_s = load_pinned_encoder("siglip")
        sig_23 = extract_photos_with_model(sig_bb, sig_m, sig_s, pet_ids, [2, 3], c_sig23, is_multitask=False)
        del sig_bb
        torch.cuda.empty_cache()

    # Build visual feature matrices
    pe1 = np.load(ENC_DIR / "pe.npy").astype(np.float32)
    sig1 = np.load(ENC_DIR / "siglip.npy").astype(np.float32)
    mp123 = np.load(TRACK1_DIR / "pe_multiphoto_123.npz")

    # Photos 4 & 5 pooled signal (strictly additive to Track-1 PE 1-3)
    has45 = pe_45["has_4"] | pe_45["has_5"]
    e45_mean = l2n(
        l2n(pe_45["emb_4"]) * pe_45["has_4"][:, None] + l2n(pe_45["emb_5"]) * pe_45["has_5"][:, None]
    )
    X_pe45 = np.hstack([e45_mean, l2n(pe1) - e45_mean, np.sum(l2n(pe1) * e45_mean, axis=1, keepdims=True)])

    # Pawpularity-FT PE-Core 1-3
    fp_e1, fp_m3, fp_cos3, _ = pool_embs(
        [ft_paw_123["emb_1"], ft_paw_123["emb_2"], ft_paw_123["emb_3"]],
        [ft_paw_123["has_1"], ft_paw_123["has_2"], ft_paw_123["has_3"]],
    )
    paw_s1 = np.nan_to_num(ft_paw_123["paw_1"], nan=38.0)[:, None] / 100.0
    paw_sm = np.nan_to_num(np.nanmean(np.stack([ft_paw_123["paw_1"], ft_paw_123["paw_2"], ft_paw_123["paw_3"]], axis=1), axis=1), nan=38.0)[:, None] / 100.0
    X_ftpaw = np.hstack([fp_e1, fp_m3, fp_m3 - fp_e1, fp_cos3, paw_s1, paw_sm])

    # Coaching-FT PE-Core 1-3 (embeddings + 12 photo quality defect probs)
    fc_e1, fc_m3, fc_cos3, _ = pool_embs(
        [ft_coach_123["emb_1"], ft_coach_123["emb_2"], ft_coach_123["emb_3"]],
        [ft_coach_123["has_1"], ft_coach_123["has_2"], ft_coach_123["has_3"]],
    )
    aux_m = np.nan_to_num(np.nanmean(np.stack([ft_coach_123["aux_1"], ft_coach_123["aux_2"], ft_coach_123["aux_3"]], axis=1), axis=1), nan=0.0)
    aux_1 = np.nan_to_num(ft_coach_123["aux_1"], nan=0.0)
    X_ftcoach = np.hstack([fc_e1, fc_m3, fc_m3 - fc_e1, fc_cos3, aux_1, aux_m])

    # SigLIP2 1-3
    sg_e1, sg_m3, sg_cos3, _ = pool_embs(
        [sig1, sig_23["emb_2"], sig_23["emb_3"]],
        [has_photo, sig_23["has_2"], sig_23["has_3"]],
    )
    X_sig13 = np.hstack([sg_e1, sg_m3, sg_m3 - sg_e1, sg_cos3])

    vis_cache = DEST / "visual_oofs.npz"
    if vis_cache.exists():
        vz = np.load(vis_cache)
        z_pe45, z_ftpaw, z_ftcoach, z_sig13, z_qual_only = (
            vz["z_pe45"], vz["z_ftpaw"], vz["z_ftcoach"], vz["z_sig13"], vz["z_qual_only"]
        )
        print("[cached] visual_oofs.npz", flush=True)
    else:
        print("Running strictly nested 5x4 zero-leak visual heads...", flush=True)
        z_pe45 = nested_logreg_oof(X_pe45, y, has45, groups, fold_ids)
        z_ftpaw = nested_logreg_oof(X_ftpaw, y, has_photo, groups, fold_ids)
        z_ftcoach = nested_logreg_oof(X_ftcoach, y, has_photo, groups, fold_ids)
        z_sig13 = nested_logreg_oof(X_sig13, y, has_photo, groups, fold_ids)
        z_qual_only = nested_logreg_oof(np.hstack([paw_s1, paw_sm, aux_1, aux_m]), y, has_photo, groups, fold_ids, cs=(0.01, 0.1, 1.0))
        np.savez_compressed(vis_cache, z_pe45=z_pe45, z_ftpaw=z_ftpaw, z_ftcoach=z_ftcoach, z_sig13=z_sig13, z_qual_only=z_qual_only)

    print(
        f"  Visual-only OOF AUC (has_photo): FT_PawPE(1-3)={roc_auc_score(y[has_photo], z_ftpaw[has_photo]):.5f} | "
        f"FT_CoachPE(1-3)={roc_auc_score(y[has_photo], z_ftcoach[has_photo]):.5f} | "
        f"SigLIP2(1-3)={roc_auc_score(y[has_photo], z_sig13[has_photo]):.5f} | "
        f"QualityScoresOnly={roc_auc_score(y[has_photo], z_qual_only[has_photo]):.5f}",
        flush=True,
    )

    # Convert Track-1 5-class speed probabilities (12760, 5) -> P(AdoptionSpeed >= 3) = p3 + p4
    def slow_prob(arr):
        a = np.asarray(arr, dtype=np.float64)
        return a[:, 3:].sum(axis=1) if a.ndim == 2 else a

    p_t1_52 = slow_prob(t1_oof["t1_browser_52mb_multiphoto_pe"])
    p_t1_98 = slow_prob(t1_oof["t1_browser_98mb_multiphoto_pe"])
    old_5bb = slow_prob(t1_oof["t1_offline_5bb_cb_multiphoto_ceiling"])
    base_pe98 = logit(np.clip(p_t1_98, 1e-5, 1 - 1e-5))
    base_pe52 = logit(np.clip(p_t1_52, 1e-5, 1 - 1e-5))

    def stack_oof(cols):
        Z = np.column_stack(cols)
        oof_p = np.zeros(len(y), dtype=np.float64)
        for f in range(5):
            tr, va = fold_ids != f, fold_ids == f
            m = LogisticRegression(C=0.5, max_iter=500).fit(Z[tr], y[tr])
            oof_p[va] = m.predict_proba(Z[va])[:, 1]
        return oof_p

    results = {
        "ref_track1_52mb_pe13": eval_full(y, p_t1_52, rows),
        "ref_track1_98mb_pe13": eval_full(y, p_t1_98, rows),
        "ref_old_5bb_with_dinov2_ceiling": eval_full(y, old_5bb, rows),
    }
    configs = [
        ("apache2_pe98_plus_photos45", [base_pe98, z_pe45]),
        ("apache2_pe98_plus_ft_paw_coach", [base_pe98, z_pe45, z_ftpaw, z_ftcoach]),
        ("apache2_pe98_plus_siglip13", [base_pe98, z_pe45, z_sig13]),
        ("apache2_full_clean_ensemble", [base_pe98, z_pe45, z_ftpaw, z_ftcoach, z_sig13, z_qual_only]),
        ("apache2_browser52_plus_ft_qual_scores", [base_pe52, z_pe45, z_qual_only]),
    ]
    saved = {"y": y, "folds": fold_ids}
    for cname, cols in configs:
        p = stack_oof(cols)
        saved[cname] = p
        ev = eval_full(y, p, rows)
        results[cname] = ev
        print(
            f"  [{cname:38s}] AUC={ev['roc_auc']:.5f} | Brier={ev['brier']:.5f} | Acc={ev['accuracy']:.4f} "
            f"| Top20={ev['top20_precision']:.4f} | Kittens@50={ev['kitten_hits_50']}/{ev['kitten_total_pos']}",
            flush=True,
        )

    # Subgroup calibration check for solo kittens <4m
    best_name = max([c[0] for c in configs], key=lambda k: results[k]["roc_auc"])
    p_best = saved[best_name]
    kittens = (rows.Type.to_numpy() == 2) & (rows.Age.to_numpy() < 4) & (rows.Quantity.to_numpy() == 1)
    y_hat_k36 = np.where(kittens, p_best >= 0.36, p_best >= 0.50)
    results["solo_kitten_threshold_recovery"] = {
        "base_model": best_name,
        "global_50_acc": round(float(accuracy_score(y, p_best >= 0.50)), 5),
        "stratified_kitten36_acc": round(float(accuracy_score(y, y_hat_k36)), 5),
        "global_50_kitten_hits": int(((p_best >= 0.50) & (y == 1) & kittens).sum()),
        "stratified_kitten36_hits": int((y_hat_k36 & (y == 1) & kittens).sum()),
        "kitten_total_pos": int(((y == 1) & kittens).sum()),
    }

    np.savez_compressed(DEST / "oof_apache2.npz", **saved)
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "license_compliance": "100% Apache-2.0 (PE-Core-B-16 1-5 + Paw/Coach-FT PE-Core 1-3 + SigLIP2-base 1-3; ZERO DINOv2, ZERO ImageNet-1K)",
        "results": results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (DEST / "metrics.json").write_text(json.dumps(out, indent=2))
    print(f"DONE in {out['elapsed_s']}s -> {DEST / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
