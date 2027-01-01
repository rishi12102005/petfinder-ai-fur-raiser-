"""Step 2A: Native-Resolution 3x3 Spatial Grid Sharpness, Focus, Exposure & Geometry Extractor.

Runs on all 9,912 Pawpularity images in exact verified_photo_tips_v2 (train/val/test) order.
Captures high-frequency detail destroyed by 224x224 downsampling:
  - 3x3 spatial patch Laplacian variance (max, p90, median, min, std, center, max/median bokeh ratio)
  - 3x3 spatial patch Tenengrad gradient energy (max, p90, median, center, max/median ratio)
  - High-frequency 2D FFT energy ratio (native full + center crop)
  - Local contrast, dark/bright clipping, saturation, color entropy
  - Exact native width, height, aspect ratio, log area, portrait/landscape flag

100% deterministic, zero external data, zero modification to app/.
"""
import json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path("D:/petfinder-ai-fur-good")
PAW_DIR = ROOT / "data/petfinder-pawpularity-score"
PAW_IMG = PAW_DIR / "train"
TIPS_V2 = ROOT / "data/review/verified_photo_tips_v2"
DEST = ROOT / "data/review/unconstrained_upgrade"
DEST.mkdir(parents=True, exist_ok=True)

FEAT_NAMES = [
    "log_w", "log_h", "aspect", "log_area", "is_portrait", "min_side_log",
    "lap_max", "lap_p90", "lap_med", "lap_min", "lap_std", "lap_center", "lap_bokeh_ratio", "lap_global",
    "ten_max", "ten_p90", "ten_med", "ten_center", "ten_bokeh_ratio", "ten_global",
    "fft_hf_full", "fft_hf_center", "fft_hf_ratio",
    "luma_mean", "luma_std", "dark_clip", "bright_clip", "sat_mean", "sat_std", "edge_density",
]

def extract_one(path: Path) -> np.ndarray:
    with Image.open(path) as src:
        rgb = ImageOps.exif_transpose(src).convert("RGB")
        w, h = rgb.size
        # Cap at 1024px longest side to preserve native sharpness while keeping FFT/Sobel fast
        max_side = max(w, h)
        if max_side > 1024:
            scale = 1024.0 / max_side
            rgb_work = rgb.resize((max(16, int(w * scale)), max(16, int(h * scale))), Image.Resampling.BILINEAR)
        else:
            rgb_work = rgb
        arr = np.asarray(rgb_work, dtype=np.float32) / 255.0

    H, W, _ = arr.shape
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # Laplacian (3x3 discrete)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1] + gray[2:, 1:-1]
        + gray[1:-1, :-2] + gray[1:-1, 2:]
    )
    # Sobel / Tenengrad gradient magnitude squared
    gx = (
        -gray[:-2, :-2] + gray[:-2, 2:]
        - 2.0 * gray[1:-1, :-2] + 2.0 * gray[1:-1, 2:]
        - gray[2:, :-2] + gray[2:, 2:]
    )
    gy = (
        -gray[:-2, :-2] - 2.0 * gray[:-2, 1:-1] - gray[:-2, 2:]
        + gray[2:, :-2] + 2.0 * gray[2:, 1:-1] + gray[2:, 2:]
    )
    grad2 = gx * gx + gy * gy

    # 3x3 spatial grid pooling (detects off-center sharp pet + separates bokeh background!)
    gh, gw = lap.shape
    ys = np.linspace(0, gh, 4, dtype=int)
    xs = np.linspace(0, gw, 4, dtype=int)
    lap_cells = []
    ten_cells = []
    for r in range(3):
        for c in range(3):
            y0, y1 = ys[r], max(ys[r] + 1, ys[r + 1])
            x0, x1 = xs[c], max(xs[c] + 1, xs[c + 1])
            lap_cells.append(float(np.var(lap[y0:y1, x0:x1])))
            ten_cells.append(float(np.mean(grad2[y0:y1, x0:x1])))
    lap_cells = np.log1p(np.array(lap_cells, dtype=np.float32) * 1e4)
    ten_cells = np.log1p(np.array(ten_cells, dtype=np.float32) * 1e3)

    lap_max, lap_p90, lap_med, lap_min, lap_std = (
        float(lap_cells.max()),
        float(np.percentile(lap_cells, 90)),
        float(np.median(lap_cells)),
        float(lap_cells.min()),
        float(lap_cells.std()),
    )
    lap_center = float(lap_cells[4])
    lap_bokeh = float(lap_max - lap_med)
    lap_global = float(np.log1p(np.var(lap) * 1e4))

    ten_max, ten_p90, ten_med = float(ten_cells.max()), float(np.percentile(ten_cells, 90)), float(np.median(ten_cells))
    ten_center = float(ten_cells[4])
    ten_bokeh = float(ten_max - ten_med)
    ten_global = float(np.log1p(np.mean(grad2) * 1e3))

    # 2D FFT high-frequency energy ratio on 128x128 downsampled full & native 128x128 center crop
    def fft_hf(patch):
        p = patch - patch.mean()
        mag = np.abs(np.fft.fftshift(np.fft.fft2(p))) ** 2
        ph, pw = mag.shape
        yy, xx = np.ogrid[:ph, :pw]
        cy, cx = ph // 2, pw // 2
        r2 = ((yy - cy) / max(cy, 1)) ** 2 + ((xx - cx) / max(cx, 1)) ** 2
        tot = float(mag.sum()) + 1e-12
        hf = float(mag[r2 >= 0.20].sum())
        return float(np.log1p(100.0 * hf / tot))

    g_small = np.asarray(Image.fromarray((gray * 255).astype(np.uint8)).resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    fft_full = fft_hf(g_small)
    cs = min(H, W, 192)
    cy0, cx0 = (H - cs) // 2, (W - cs) // 2
    g_cent = gray[cy0:cy0 + cs, cx0:cx0 + cs]
    fft_cent = fft_hf(g_cent)
    fft_ratio = fft_cent - fft_full

    # Exposure, saturation, edge density
    luma_mean = float(gray.mean())
    luma_std = float(gray.std())
    dark_clip = float((gray < 0.04).mean())
    bright_clip = float((gray > 0.96).mean())
    cmax = arr.max(axis=2)
    cmin = arr.min(axis=2)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
    sat_mean = float(sat.mean())
    sat_std = float(sat.std())
    edge_density = float((grad2 > 0.08).mean())

    return np.array([
        np.log1p(w), np.log1p(h), w / max(h, 1), np.log1p(w * h), float(h > w), np.log1p(min(w, h)),
        lap_max, lap_p90, lap_med, lap_min, lap_std, lap_center, lap_bokeh, lap_global,
        ten_max, ten_p90, ten_med, ten_center, ten_bokeh, ten_global,
        fft_full, fft_cent, fft_ratio,
        luma_mean, luma_std, dark_clip, bright_clip, sat_mean, sat_std, edge_density,
    ], dtype=np.float32)

def main():
    t0 = time.time()
    paw = pd.read_csv(PAW_DIR / "train.csv")
    val_npz = np.load(TIPS_V2 / "val_predictions.npz", allow_pickle=True)
    test_npz = np.load(TIPS_V2 / "test_predictions.npz", allow_pickle=True)
    val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    val_set, test_set = set(val_ids), set(test_ids)
    paw = paw.set_index("Id")
    train_ids = [pid for pid in paw.index if pid not in val_set and pid not in test_set]
    all_ids = train_ids + val_ids + test_ids
    paths = [PAW_IMG / f"{pid}.jpg" for pid in all_ids]

    print(f"Extracting 30 native-res 3x3 sharpness/FFT/geometry features for {len(paths):,} Pawpularity images...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        feats = np.stack(list(pool.map(extract_one, paths)), axis=0)

    out_path = DEST / "paw_native_3x3_features.npz"
    np.savez_compressed(
        out_path,
        ids=np.array(all_ids),
        n_train=len(train_ids),
        n_val=len(val_ids),
        n_test=len(test_ids),
        feat_names=np.array(FEAT_NAMES),
        X=feats,
    )
    print(f"DONE in {time.time() - t0:.1f}s -> {out_path} shape={feats.shape}", flush=True)

if __name__ == "__main__":
    main()
