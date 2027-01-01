"""Track 1 Step 1: Extract pinned PE-Core-B-16 embeddings + native sharpness for Photos 2 & 3
across all 12,760 PetFinder.my development rows (17,756 extra photos).

Combines with cached photo-1 embeddings (`pe.npy`, `pe_browser.npy`, `int4_block128/pe_browser.npy`)
to compute multi-photo mean, diversity, pairwise cosine similarity, and sharpness stats.
Never touches app/ or the 15% locked holdout.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

from screen_encoders import encoder as load_pinned_encoder
from verify_run import DATA, development_rows

IMG_DIR = DATA / 'petfinder-adoption-prediction/train_images'
DEST = DATA / 'review/track1_multiphoto_distill'
DEST.mkdir(parents=True, exist_ok=True)


def lap_sharpness(rgb_arr: np.ndarray) -> float:
    h, w = rgb_arr.shape[:2]
    y0, x0 = h // 4, w // 4
    crop = rgb_arr[y0:h - y0, x0:w - x0]
    if crop.shape[0] < 3 or crop.shape[1] < 3:
        return 0.0
    luma = (0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]) / 255.0
    lap = luma[:-2, 1:-1] + luma[2:, 1:-1] + luma[1:-1, :-2] + luma[1:-1, 2:] - 4.0 * luma[1:-1, 1:-1]
    return float(np.log1p(np.var(lap) * 1e4))


def decode_photo(path: Path):
    with Image.open(path) as src:
        rgb = ImageOps.exif_transpose(src).convert('RGB')
        arr_orig = np.asarray(rgb, dtype=np.float32)
        sharp = lap_sharpness(arr_orig)
        luma_mean = float((0.299 * arr_orig[:, :, 0] + 0.587 * arr_orig[:, :, 1] + 0.114 * arr_orig[:, :, 2]).mean() / 255.0)
        resized = np.asarray(rgb.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)
    return resized, sharp, luma_mean


@torch.no_grad()
def main():
    t0 = time.time()
    out_npz = DEST / 'pe_multiphoto_123.npz'
    rows = development_rows().reset_index(drop=True)
    pet_ids = rows.PetID.to_numpy(str)
    n = len(rows)

    if out_npz.exists():
        z = np.load(out_npz, allow_pickle=True)
        if np.array_equal(z['pet'], pet_ids):
            print(f'[cached] {out_npz} ({n:,} rows)', flush=True)
            return

    # Load existing photo-1 FP32 PE-Core embeddings
    e1 = np.load(DATA / 'review/encoders/pe.npy').astype(np.float32)
    assert len(e1) == n

    # Collect all existing photos 1 (for sharpness only), 2, and 3
    p2_jobs, p3_jobs = [], []
    p1_paths = []
    for i, pid in enumerate(pet_ids):
        p1 = IMG_DIR / f'{pid}-1.jpg'
        p2 = IMG_DIR / f'{pid}-2.jpg'
        p3 = IMG_DIR / f'{pid}-3.jpg'
        if p1.exists():
            p1_paths.append((i, p1))
        if p2.exists():
            p2_jobs.append((i, p2))
        if p3.exists():
            p3_jobs.append((i, p3))

    print(f'Extracting sharpness for photo 1 ({len(p1_paths):,}) and PE-Core GPU embeddings for photos 2+3 ({len(p2_jobs)+len(p3_jobs):,})...', flush=True)

    # Fast sharpness for photo 1 (no GPU needed since e1 is cached)
    sharp1 = np.zeros(n, dtype=np.float32)
    luma1 = np.zeros(n, dtype=np.float32)
    has1 = np.zeros(n, dtype=bool)

    def _s1(item):
        i, p = item
        with Image.open(p) as src:
            arr = np.asarray(ImageOps.exif_transpose(src).convert('RGB'), dtype=np.float32)
        luma = float((0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).mean() / 255.0)
        return i, lap_sharpness(arr), luma

    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, s, lm in pool.map(_s1, p1_paths):
            sharp1[i] = s
            luma1[i] = lm
            has1[i] = True
    print(f'  Photo-1 sharpness done ({time.time() - t0:.1f}s)', flush=True)

    # GPU PE-Core-B-16 extraction for photos 2 & 3
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, mean_t, std_t = load_pinned_encoder('pe')
    model = model.to(device).eval()
    mean = torch.tensor(mean_t, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std_t, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    e2 = np.zeros((n, 768), dtype=np.float32)
    e3 = np.zeros((n, 768), dtype=np.float32)
    sharp2 = np.zeros(n, dtype=np.float32)
    sharp3 = np.zeros(n, dtype=np.float32)
    luma2 = np.zeros(n, dtype=np.float32)
    luma3 = np.zeros(n, dtype=np.float32)
    has2 = np.zeros(n, dtype=bool)
    has3 = np.zeros(n, dtype=bool)

    all_jobs = [(2, i, p) for i, p in p2_jobs] + [(3, i, p) for i, p in p3_jobs]
    bs = 128
    with ThreadPoolExecutor(max_workers=8) as pool:
        for s in range(0, len(all_jobs), bs):
            chunk = all_jobs[s:s + bs]
            decoded = list(pool.map(lambda j: decode_photo(j[2]), chunk))
            imgs = np.stack([d[0] for d in decoded])
            x = torch.from_numpy(imgs).to(device).permute(0, 3, 1, 2) / 255.0
            x = (x - mean) / std
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                emb = model(x).float().cpu().numpy()
            for off, (slot, idx, _) in enumerate(chunk):
                if slot == 2:
                    e2[idx] = emb[off]
                    sharp2[idx] = decoded[off][1]
                    luma2[idx] = decoded[off][2]
                    has2[idx] = True
                else:
                    e3[idx] = emb[off]
                    sharp3[idx] = decoded[off][1]
                    luma3[idx] = decoded[off][2]
                    has3[idx] = True
            done = s + len(chunk)
            if done % 2560 == 0 or done == len(all_jobs):
                print(f'  Photos 2+3: {done:,}/{len(all_jobs):,} ({time.time() - t0:.1f}s)', flush=True)

    # Compute L2-normalized multi-photo mean, diversity, and pairwise cosine scalars
    def l2n(a):
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)

    u1 = np.where(has1[:, None], l2n(e1), 0.0)
    u2 = np.where(has2[:, None], l2n(e2), 0.0)
    u3 = np.where(has3[:, None], l2n(e3), 0.0)
    cnt = has1.astype(np.float32) + has2.astype(np.float32) + has3.astype(np.float32)
    e_mean = (e1 * has1[:, None] + e2 * has2[:, None] + e3 * has3[:, None]) / np.maximum(cnt[:, None], 1.0)
    u_mean = (u1 + u2 + u3) / np.maximum(cnt[:, None], 1.0)
    e_diff = e1 - e_mean
    div_l2 = np.linalg.norm(e_diff, axis=1).astype(np.float32)

    cos12 = np.where(has1 & has2, np.sum(u1 * u2, axis=1), 1.0).astype(np.float32)
    cos13 = np.where(has1 & has3, np.sum(u1 * u3, axis=1), 1.0).astype(np.float32)
    cos23 = np.where(has2 & has3, np.sum(u2 * u3, axis=1), 1.0).astype(np.float32)
    min_cos = np.minimum(cos12, np.minimum(cos13, cos23))
    mean_cos = np.where(has3, (cos12 + cos13 + cos23) / 3.0, np.where(has2, cos12, 1.0)).astype(np.float32)

    # Elementwise max across available photos (captures strongest visual cue across gallery)
    big_neg = -1e9
    e_max = np.maximum(
        np.where(has1[:, None], e1, big_neg),
        np.maximum(np.where(has2[:, None], e2, big_neg), np.where(has3[:, None], e3, big_neg)),
    )
    e_max = np.where(has1[:, None], e_max, 0.0).astype(np.float32)

    # Sharpness & brightness summary across photos 1..3
    s_stack = np.stack([sharp1, np.where(has2, sharp2, -1.0), np.where(has3, sharp3, -1.0)], axis=1)
    s_max = np.maximum(s_stack.max(axis=1), 0.0).astype(np.float32)
    s_mean = ((sharp1 + np.where(has2, sharp2, 0.0) + np.where(has3, sharp3, 0.0)) / np.maximum(cnt, 1.0)).astype(np.float32)
    s_gain = (s_max - sharp1).astype(np.float32)  # >0 if a later photo is sharper than photo 1!
    l_mean = ((luma1 + np.where(has2, luma2, 0.0) + np.where(has3, luma3, 0.0)) / np.maximum(cnt, 1.0)).astype(np.float32)
    l_std = np.where(
        has3, np.std(np.stack([luma1, luma2, luma3], axis=1), axis=1),
        np.where(has2, np.abs(luma1 - luma2) * 0.5, 0.0)
    ).astype(np.float32)

    scalars = np.column_stack([
        cnt, has2.astype(np.float32), has3.astype(np.float32),
        div_l2, cos12, cos13, cos23, min_cos, mean_cos,
        sharp1, s_max, s_mean, s_gain, luma1, l_mean, l_std,
    ]).astype(np.float32)

    np.savez_compressed(
        out_npz,
        pet=pet_ids,
        e_mean=e_mean.astype(np.float32),
        e_max=e_max.astype(np.float32),
        e_diff=e_diff.astype(np.float32),
        u_mean=u_mean.astype(np.float32),
        scalars=scalars,
        has2=has2,
        has3=has3,
    )
    print(f'Saved {out_npz} in {time.time() - t0:.1f}s (scalars shape={scalars.shape})', flush=True)


if __name__ == '__main__':
    main()
