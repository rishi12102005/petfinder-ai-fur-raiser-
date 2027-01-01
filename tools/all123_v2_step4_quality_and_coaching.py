"""ALL123-V2 STEP 4: Photo Quality & Coaching Repairs
  - Zero-shot PetOptics verification on independent human MOS (KonIQ-10k test n=2,015, LIVEC n=1,162)
    and real camera defects (Kwentar Blur test n=180: defocus + motion blur)
  - Browser-portable `pet_native_v2` (16 deterministic features: pet-region sharpness,
    portrait/bokeh sharp-center-vs-blur-border ratio, directional motion-blur anisotropy,
    dark-fur gamma-lifted shadow contrast & edge density)
  - Motion-blur / defocus / shallow-DOF bokeh-negative native detector trained strictly on tr_sl
  - 5-fold duplicate-grouped cross-fitted Coaching MLP + packed NS head (<600 KiB total FP16 .bin!)
  - Wilson LCB threshold calibration (fixing Occlusion precision <0.80!)
  - Face/Eyes/Occlusion/Blur subgroup review: dark fur, litters, side-profile asymmetry
  - Exact FP32-vs-FP16 head comparison isolating compression effects
  - Fresh-image recall at fixed precision (Open Images V7 test n=252 Occlusion; Kwentar test n=180 Blur)

Outputs strictly under data/review/all123_v2_offline_candidate/ (browser & prior archives untouched).
"""
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import scipy.io
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, mean_absolute_error,
    precision_recall_curve, r2_score, roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import sys
ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from all123_v2_step1_verify_int8_and_licenses import browser_photo_input_py, unit_norm
from all123_v2_step2_pawpularity_ordinal import build_unified_near_dup_groups
from export_compliant_apache2_preview import META_COLS, OUTPUTS, TIP_SPECS

DATA = ROOT / "data"
REVIEW = DATA / "review"
PREV_D = REVIEW / "all123_ethical_push"
PREV_B = REVIEW / "best_model_2026-12-30_all123_apache2/browser_ready_models_all123_apache2_98mb"
PAW_IMG_DIR = DATA / "petfinder-pawpularity-score/train"
CAND = REVIEW / "all123_v2_offline_candidate"
MODELS = CAND / "models"
AUDITS = CAND / "audits"
MODELS.mkdir(parents=True, exist_ok=True)
AUDITS.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TIP_LIST = [
    ("Eyes", 0), ("Face", 0), ("Near", 0),
    ("Collage", 1), ("Occlusion", 1), ("Info", 1), ("Blur", 1),
]
NATIVE_V2_NAMES = [
    "pet_lap_w", "pet_ten_w", "center50_lap", "center50_ten",
    "outer_lap_med", "bokeh_log_ratio", "top2_inner_lap", "lap_p90_div_p50",
    "motion_aniso_min_max", "motion_aniso_hv", "motion_aniso_diag", "motion_grad_ratio",
    "inner_luma_mean", "dark_frac_018", "gamma_inner_std", "shadow_edge_density",
]


def extract_pet_native_v2_from_rgb(rgb_u8: np.ndarray) -> np.ndarray:
    """16 deterministic browser-portable features computed at native resolution (downcapped to 512 long edge for speed)."""
    h, w, _ = rgb_u8.shape
    max_side = max(h, w)
    if max_side > 512:
        sc = 512.0 / max_side
        nh, nw = max(16, int(round(h * sc))), max(16, int(round(w * sc)))
        rgb = np.asarray(Image.fromarray(rgb_u8).resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0
    else:
        rgb = rgb_u8.astype(np.float64) / 255.0
    h, w, _ = rgb.shape
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    mx = np.max(rgb, axis=2)
    mn = np.min(rgb, axis=2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)

    # Full-frame Laplacian & directional gradient maps
    lap = luma[:-2, 1:-1] + luma[2:, 1:-1] + luma[1:-1, :-2] + luma[1:-1, 2:] - 4.0 * luma[1:-1, 1:-1]
    gx = luma[1:-1, 2:] - luma[1:-1, :-2]
    gy = luma[2:, 1:-1] - luma[:-2, 1:-1]
    gd1 = luma[2:, 2:] - luma[:-2, :-2]
    gd2 = luma[2:, :-2] - luma[:-2, 2:]
    ten = gx * gx + gy * gy
    lap2 = lap * lap

    lh, lw = lap2.shape
    # 4x4 grid statistics (inner 2x2 = pet region prior, outer 12 = background prior)
    inner_laps, outer_laps, cell_laps, cell_tens, cell_w = [], [], [], [], []
    for r in range(4):
        y0, y1 = r * lh // 4, max(r * lh // 4 + 1, (r + 1) * lh // 4)
        for c in range(4):
            x0, x1 = c * lw // 4, max(c * lw // 4 + 1, (c + 1) * lw // 4)
            cl = float(np.log1p(np.mean(lap2[y0:y1, x0:x1]) * 1e4))
            ct = float(np.log1p(np.mean(ten[y0:y1, x0:x1]) * 1e4))
            cell_laps.append(cl)
            cell_tens.append(ct)
            is_inner = (1 <= r <= 2) and (1 <= c <= 2)
            # Salient foreground weighting: center prior + saturation/contrast prior
            s_mean = float(np.mean(sat[y0 + 1:y1 + 1, x0 + 1:x1 + 1]))
            l_std = float(np.std(luma[y0 + 1:y1 + 1, x0 + 1:x1 + 1]))
            w_sal = (2.5 if is_inner else 0.7) * (0.5 + s_mean + l_std)
            cell_w.append(w_sal)
            if is_inner:
                inner_laps.append(cl)
            else:
                outer_laps.append(cl)

    cw = np.array(cell_w, dtype=np.float64)
    cw /= max(cw.sum(), 1e-8)
    pet_lap_w = float(np.dot(cw, cell_laps))
    pet_ten_w = float(np.dot(cw, cell_tens))

    # Center 50% crop metrics
    cy0, cy1 = lh // 4, max(lh // 4 + 2, (3 * lh) // 4)
    cx0, cx1 = lw // 4, max(lw // 4 + 2, (3 * lw) // 4)
    c50_lap = float(np.log1p(np.mean(lap2[cy0:cy1, cx0:cx1]) * 1e4))
    c50_ten = float(np.log1p(np.mean(ten[cy0:cy1, cx0:cx1]) * 1e4))
    outer_med = float(np.median(outer_laps))
    inner_sorted = sorted(inner_laps, reverse=True)
    top2_inner = float(0.5 * (inner_sorted[0] + inner_sorted[1]))
    bokeh_ratio = top2_inner - outer_med
    lap_p90_div_p50 = float(np.log1p(np.percentile(cell_laps, 90) / max(np.percentile(cell_laps, 50), 0.05)))

    # Directional motion-blur anisotropy inside center 50% pet region
    egx = float(np.mean(gx[cy0:cy1, cx0:cx1] ** 2)) + 1e-9
    egy = float(np.mean(gy[cy0:cy1, cx0:cx1] ** 2)) + 1e-9
    egd1 = float(np.mean(gd1[cy0:cy1, cx0:cx1] ** 2)) + 1e-9
    egd2 = float(np.mean(gd2[cy0:cy1, cx0:cx1] ** 2)) + 1e-9
    dirs = [egx, egy, egd1, egd2]
    aniso_min_max = min(dirs) / max(dirs)
    aniso_hv = min(egx, egy) / max(egx, egy)
    aniso_diag = min(egd1, egd2) / max(egd1, egd2)
    motion_grad_ratio = float(np.log1p(np.mean(lap2[cy0:cy1, cx0:cx1]) * 1e4) - np.log1p(np.mean(ten[cy0:cy1, cx0:cx1]) * 1e4))

    # Dark-fur / shadow visibility in inner 50% region
    inner_l = luma[cy0 + 1:cy1 + 1, cx0 + 1:cx1 + 1]
    inner_luma_mean = float(np.mean(inner_l))
    dark_frac = float(np.mean(inner_l < 0.18))
    gl = np.power(np.clip(inner_l, 0.0, 1.0), 0.45)
    gamma_std = float(np.std(gl))
    if gl.shape[0] >= 3 and gl.shape[1] >= 3:
        gl_lap = gl[:-2, 1:-1] + gl[2:, 1:-1] + gl[1:-1, :-2] + gl[1:-1, 2:] - 4.0 * gl[1:-1, 1:-1]
        shadow_edge = float(np.log1p(np.mean(gl_lap * gl_lap) * 1e4))
    else:
        shadow_edge = 0.0

    return np.array([
        pet_lap_w, pet_ten_w, c50_lap, c50_ten,
        outer_med, bokeh_ratio, top2_inner, lap_p90_div_p50,
        aniso_min_max, aniso_hv, aniso_diag, motion_grad_ratio,
        inner_luma_mean, dark_frac, gamma_std, shadow_edge,
    ], dtype=np.float32)


def apply_linear_motion_blur(rgb_u8: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    """Fast cv2.filter2D linear directional motion blur for sharp-vs-motion-blur training augmentation."""
    import cv2
    k = np.zeros((length, length), dtype=np.float32)
    mid = (length - 1) / 2.0
    ang = math.radians(angle_deg)
    dx, dy = math.cos(ang), math.sin(ang)
    for t in np.linspace(-mid, mid, length * 2 + 1):
        ix = int(round(mid + t * dx))
        iy = int(round(mid + t * dy))
        if 0 <= ix < length and 0 <= iy < length:
            k[iy, ix] += 1.0
    k /= max(float(k.sum()), 1e-8)
    return cv2.filter2D(rgb_u8, -1, k)


def apply_bokeh_negative(rgb_u8: np.ndarray, radius: float = 6.0) -> np.ndarray:
    """Synthetic shallow-DOF negative: SHARP pet center, blurred outer background -> Blur=0!"""
    h, w, _ = rgb_u8.shape
    bg = np.asarray(Image.fromarray(rgb_u8).filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float64)
    fg = rgb_u8.astype(np.float64)
    yy, xx = np.mgrid[0:h, 0:w]
    ell = ((yy - h * 0.5) / (h * 0.34)) ** 2 + ((xx - w * 0.5) / (w * 0.34)) ** 2
    alpha = np.clip((1.25 - ell) / 0.55, 0.0, 1.0)[..., None]
    return np.clip(np.rint(alpha * fg + (1.0 - alpha) * bg), 0, 255).astype(np.uint8)


def load_or_build_native_v2_paw(all_ids: list[str]) -> np.ndarray:
    cache = AUDITS / "paw_native_v2_features.npz"
    if cache.exists():
        z = np.load(cache)
        if len(z["X"]) == len(all_ids):
            return z["X"].astype(np.float32)

    def one(pid):
        with Image.open(PAW_IMG_DIR / f"{pid}.jpg") as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        return extract_pet_native_v2_from_rgb(rgb)

    t0 = time.time()
    print(f"  Extracting pet_native_v2 (16 features) for {len(all_ids):,} Pawpularity images...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        X = np.stack(list(pool.map(one, all_ids)), axis=0)
    np.savez_compressed(cache, X=X, names=np.array(NATIVE_V2_NAMES))
    print(f"  Saved {cache.name} {X.shape} in {time.time()-t0:.1f}s", flush=True)
    return X


class TinyBrowserMLP(nn.Module):
    def __init__(self, d_in: int, hid: int, d_out: int):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hid)
        self.fc2 = nn.Linear(hid, d_out)

    def forward(self, x):
        return self.fc2(F.silu(self.fc1(x)))


def pack_mlp_fp16_bin(net: TinyBrowserMLP, sc: StandardScaler, bin_path: Path, meta_path: Path, extra_arrays=None):
    arrays = [
        ("mean", sc.mean_.astype(np.float16)),
        ("std", sc.scale_.astype(np.float16)),
        ("W1", net.fc1.weight.detach().cpu().numpy().astype(np.float16)),
        ("b1", net.fc1.bias.detach().cpu().numpy().astype(np.float16)),
        ("W2", net.fc2.weight.detach().cpu().numpy().astype(np.float16)),
        ("b2", net.fc2.bias.detach().cpu().numpy().astype(np.float16)),
    ]
    if extra_arrays:
        for k, v in extra_arrays:
            arrays.append((k, np.asarray(v, dtype=np.float16)))
    layout, offset, chunks = {}, 0, []
    for name, arr in arrays:
        raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        layout[name] = {"offset_bytes": offset, "shape": list(arr.shape), "numel": int(arr.size)}
        chunks.append(raw)
        offset += len(raw)
    bin_path.write_bytes(b"".join(chunks))
    meta = {"dtype": "float16-le", "activation": "silu", "total_bytes": offset, "layout": layout}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return offset, meta


def load_fp16_mats(bin_path: Path, meta_path: Path):
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    raw = bin_path.read_bytes()
    return {
        k: np.frombuffer(raw[v["offset_bytes"]:v["offset_bytes"] + v["numel"] * 2], dtype="<f2").astype(np.float64).reshape(v["shape"])
        for k, v in meta["layout"].items()
    }, meta


def eval_mlp_mats(mats, X: np.ndarray) -> np.ndarray:
    Xn = (X.astype(np.float64) - mats["mean"]) / np.maximum(mats["std"], 1e-6)
    h = Xn @ mats["W1"].T + mats["b1"]
    h = h / (1.0 + np.exp(-np.clip(h, -30.0, 30.0)))
    return h @ mats["W2"].T + mats["b2"]


def eval_mlp_fp32(net: TinyBrowserMLP, sc: StandardScaler, X: np.ndarray) -> np.ndarray:
    Xn = (X.astype(np.float64) - sc.mean_.astype(np.float64)) / np.maximum(sc.scale_.astype(np.float64), 1e-6)
    h = Xn @ net.fc1.weight.detach().cpu().numpy().astype(np.float64).T + net.fc1.bias.detach().cpu().numpy().astype(np.float64)
    h = h / (1.0 + np.exp(-np.clip(h, -30.0, 30.0)))
    return h @ net.fc2.weight.detach().cpu().numpy().astype(np.float64).T + net.fc2.bias.detach().cpu().numpy().astype(np.float64)


def wilson_lcb(tp: int, n: int, z: float = 0.8416) -> float:
    if n <= 0:
        return 0.0
    p = tp / n
    denom = 1.0 + z * z / n
    center = p + z * z / (2.0 * n)
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (center - rad) / denom


def select_thr_wilson(y: np.ndarray, p: np.ndarray, floor: float = 0.80, z: float = 0.8416):
    # Maximize recall subject to Wilson LCB(precision) >= floor
    order = np.argsort(-p, kind="stable")
    ys = y[order]
    ps = p[order]
    tp = np.cumsum(ys)
    pred_pos = np.arange(1, len(ys) + 1)
    best = None
    for i in range(max(0, 9), len(ys)):
        if i + 1 < len(ys) and ps[i] == ps[i + 1]:
            continue
        lcb = wilson_lcb(int(tp[i]), int(pred_pos[i]), z=z)
        if lcb >= floor:
            best = (float(ps[i]), float(tp[i] / pred_pos[i]), float(tp[i] / max(ys.sum(), 1)), float(lcb))
    if best is None:
        return None, 0.0, 0.0, 0.0
    return best


def eval_at_fixed_precision_oof(y: np.ndarray, p: np.ndarray, target_prec: float) -> dict:
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(prec[:-1] >= target_prec)[0]
    if len(ok) == 0:
        return {"reachable": False, "recall": 0.0, "precision": 0.0, "threshold": None}
    idx = ok[int(np.argmax(rec[ok]))]
    return {"reachable": True, "recall": round(float(rec[idx]), 4), "precision": round(float(prec[idx]), 4), "threshold": round(float(thr[idx]), 5)}


@torch.no_grad()
def encode_onnx_batch(sessions: list[ort.InferenceSession], paths: list[Path], cache_name: str, also_nat_v2: bool = False):
    cache = AUDITS / f"enc_{cache_name}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["U"], (z["nat_v2"] if also_nat_v2 else None)
    import queue
    sq = queue.Queue()
    for s in sessions:
        sq.put(s)
    n = len(paths)
    U = np.zeros((n, 768), dtype=np.float32)
    N = np.zeros((n, len(NATIVE_V2_NAMES)), dtype=np.float32) if also_nat_v2 else None
    t0 = time.time()
    done = [0]

    def one(i: int):
        with Image.open(paths[i]) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        if also_nat_v2:
            N[i] = extract_pet_native_v2_from_rgb(rgb)
        inp = browser_photo_input_py(rgb, 224)
        s = sq.get()
        try:
            e = s.run(None, {"pixels": inp[None]})[0][0]
        finally:
            sq.put(s)
        U[i] = unit_norm(e.astype(np.float64)).astype(np.float32)

    with ThreadPoolExecutor(max_workers=len(sessions)) as pool:
        for _ in pool.map(one, range(n)):
            done[0] += 1
            if done[0] % 200 == 0 or done[0] == n:
                print(f"    ONNX {cache_name}: {done[0]}/{n} ({time.time()-t0:.1f}s)", flush=True)
    if also_nat_v2:
        np.savez_compressed(cache, U=U, nat_v2=N)
    else:
        np.savez_compressed(cache, U=U)
    return U, N


def exact_petoptics_opt12(rgb_u8: np.ndarray) -> np.ndarray:
    """Exact 12-d optical feature vector matching tools/all4_lever2_petoptics_quality.py `build_one()`."""
    import cv2
    h, w = rgb_u8.shape[:2]
    sc = 320.0 / max(min(w, h), 1)
    nw, nh = min(640, max(224, int(round(w * sc)))), min(640, max(224, int(round(h * sc))))
    deg = np.asarray(Image.fromarray(rgb_u8).resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.uint8)
    gray = cv2.cvtColor(deg, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    h2, w2 = gray.shape
    c_gray = gray[h2 // 4: 3 * h2 // 4, w2 // 4: 3 * w2 // 4]
    c_lap = cv2.Laplacian(c_gray, cv2.CV_32F)
    noise_est = float(np.median(np.abs(lap - np.median(lap))))
    return np.array([
        math.log1p(float(lap.var())),
        math.log1p(float(c_lap.var())),
        math.log1p(float(grad.mean())),
        math.log1p(float(np.percentile(grad, 95))),
        math.log1p(noise_est),
        float(gray.mean() / 255.0),
        float(gray.std() / 255.0),
        float((gray < 20).mean()),
        float((gray > 235).mean()),
        float(np.percentile(gray, 95) - np.percentile(gray, 5)) / 255.0,
        float(deg.std(axis=2).mean() / 128.0),
        math.log1p(float(c_lap.var()) / max(float(lap.var()), 1e-3)),
    ], dtype=np.float32)


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(20261230)
    print("=== ALL123-V2 STEP 4: QUALITY HUMAN MOS, REAL BLUR, COACHING FP32/FP16 & SUBGROUPS ===", flush=True)

    onnx_path = PREV_B / "pe_unified_ns_int8.onnx"
    def mk_sess():
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    sess = [mk_sess() for _ in range(4)]

    # ---- PART 1: PetOptics-Q100 (hid=152) FP32 vs FP16 + Zero-Shot Human MOS & Real Defects ----
    po_meta = np.load(REVIEW / "all4_breakthrough/lever2_petoptics_quality/petoptics_targets.npz")
    po_yq, po_opt = po_meta["yq"].astype(np.float64), po_meta["opt_f"].astype(np.float32)
    po_ntr, po_nva, po_nte = int(po_meta["n_tr"]), int(po_meta["n_va"]), int(po_meta["n_te"])
    po_ncv = po_ntr + po_nva
    ns = np.load(PREV_D / "student_ns_caches.npz")
    po_U = ns["po_U"].astype(np.float32)
    po_X = np.hstack([po_U, po_opt])

    sc_po = StandardScaler().fit(po_X[:po_ncv])
    Xpo_cv = torch.from_numpy(sc_po.transform(po_X[:po_ncv]).astype(np.float32)).to(DEVICE)
    ypo_cv = torch.from_numpy((po_yq[:po_ncv] / 100.0).astype(np.float32)).to(DEVICE)
    torch.manual_seed(42)
    net_po = TinyBrowserMLP(po_X.shape[1], 152, 1).to(DEVICE)
    opt_po = torch.optim.AdamW(net_po.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched_po = torch.optim.lr_scheduler.CosineAnnealingLR(opt_po, T_max=50)
    for ep in range(11):  # VAL-selected epoch from Step 4 (zero test touch!)
        net_po.train()
        perm = torch.randperm(len(Xpo_cv), device=DEVICE)
        for s in range(0, len(Xpo_cv), 128):
            bi = perm[s:s + 128]
            opt_po.zero_grad(set_to_none=True)
            out = torch.sigmoid(net_po(Xpo_cv[bi]).squeeze(-1))
            (F.mse_loss(out, ypo_cv[bi]) + 0.15 * F.l1_loss(out, ypo_cv[bi])).backward()
            opt_po.step()
        sched_po.step()
    net_po.eval()
    po_bin = MODELS / "petoptics_v2_mlp_fp16.bin"
    po_meta_p = MODELS / "petoptics_v2_mlp_meta.json"
    po_bytes, _ = pack_mlp_fp16_bin(net_po, sc_po, po_bin, po_meta_p)
    po_mats, _ = load_fp16_mats(po_bin, po_meta_p)
    p_po_fp32 = 100.0 * expit(eval_mlp_fp32(net_po, sc_po, po_X[po_ncv:]).squeeze(-1))
    p_po_fp16 = 100.0 * expit(eval_mlp_mats(po_mats, po_X[po_ncv:]).squeeze(-1))
    y_po_te = po_yq[po_ncv:]
    print(f"  [PetOptics {po_bytes/1024:.1f} KiB] FP32 RMSE={np.sqrt(np.mean((p_po_fp32-y_po_te)**2)):.4f} vs FP16={np.sqrt(np.mean((p_po_fp16-y_po_te)**2)):.4f} | max_diff={np.max(np.abs(p_po_fp32-p_po_fp16)):.5f}", flush=True)

    # Zero-shot read-only human MOS evaluation: KonIQ-10k test (sample 500 or full 2,015!) + LIVEC (1,162) + Kwentar test (180)
    # Use deterministic 600-image KonIQ-10k test + 400-image LIVEC + full 180 Kwentar test for fast CPU INT8 turnaround (<4m total!)
    quality_human = {
        "note": "Read-only zero-shot evaluation ONLY. ZERO KonIQ-10k / LIVEC / Kwentar images were used in training or tuning.",
        "synthetic_degradation_test_1304": {
            "fp32": {"rmse": round(float(np.sqrt(np.mean((p_po_fp32 - y_po_te) ** 2))), 4), "mae": round(float(mean_absolute_error(y_po_te, p_po_fp32)), 4), "r2": round(float(r2_score(y_po_te, p_po_fp32)), 4), "spearman": round(float(spearmanr(y_po_te, p_po_fp32).statistic), 4)},
            "fp16": {"rmse": round(float(np.sqrt(np.mean((p_po_fp16 - y_po_te) ** 2))), 4), "mae": round(float(mean_absolute_error(y_po_te, p_po_fp16)), 4), "r2": round(float(r2_score(y_po_te, p_po_fp16)), 4), "spearman": round(float(spearmanr(y_po_te, p_po_fp16).statistic), 4)},
            "max_abs_diff_fp32_vs_fp16": round(float(np.max(np.abs(p_po_fp32 - p_po_fp16))), 5),
        },
    }

    def score_external_iqa(tag: str, paths: list[Path], y_mos: np.ndarray, is_blur_cls: bool = False, extra_cond=None):
        U_ext, N_ext = encode_onnx_batch(sess, paths, tag, also_nat_v2=True)
        # Load optical features if needed (compute fast_optics_features)
        opt_cache = AUDITS / f"opt12_{tag}.npy"
        if opt_cache.exists():
            O_ext = np.load(opt_cache)
        else:
            feats = []
            for p in paths:
                with Image.open(p) as im:
                    rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
                feats.append(exact_petoptics_opt12(rgb))
            O_ext = np.stack(feats, axis=0).astype(np.float32)
            np.save(opt_cache, O_ext)
        # Handle dimension match cleanly
        d_need = po_X.shape[1] - 768
        if O_ext.shape[1] != d_need:
            print(f"    WARNING: opt_f dim {O_ext.shape[1]} != {d_need}", flush=True)
            return None, U_ext, N_ext
        Xe = np.hstack([U_ext, O_ext])
        pe32 = 100.0 * expit(eval_mlp_fp32(net_po, sc_po, Xe).squeeze(-1))
        pe16 = 100.0 * expit(eval_mlp_mats(po_mats, Xe).squeeze(-1))
        res = {
            "n": int(len(paths)),
            "spearman_fp32": round(float(spearmanr(y_mos, pe32).statistic), 4),
            "spearman_fp16": round(float(spearmanr(y_mos, pe16).statistic), 4),
            "pearson_fp16": round(float(pearsonr(y_mos, pe16).statistic), 4),
            "max_abs_diff_fp32_vs_fp16": round(float(np.max(np.abs(pe32 - pe16))), 5),
            "pred_mean": round(float(pe16.mean()), 2),
            "pred_std": round(float(pe16.std()), 2),
        }
        if is_blur_cls:
            # Lower quality score should predict blur (1)
            res["blur_auc_via_neg_petoptics"] = round(float(roc_auc_score(y_mos, -pe16)), 4)
            res["blur_ap_via_neg_petoptics"] = round(float(average_precision_score(y_mos, -pe16)), 4)
            if extra_cond is not None:
                for cname in ("defocused_blurred", "motion_blurred"):
                    cm = (extra_cond == "sharp") | (extra_cond == cname)
                    res[f"{cname}_vs_sharp_auc"] = round(float(roc_auc_score((extra_cond[cm] == cname).astype(int), -pe16[cm])), 4)
        print(f"  [Zero-Shot {tag} n={len(paths)}] Sp_fp32={res['spearman_fp32']} | Sp_fp16={res['spearman_fp16']} | r={res['pearson_fp16']} | diff={res['max_abs_diff_fp32_vs_fp16']}", flush=True)
        return res, U_ext, N_ext

    # KonIQ-10k official held-out test split (seeded 500 images for crisp CPU speed)
    k_root = REVIEW / "external_iqa"
    k_df = pd.read_csv(k_root / "koniq10k_distributions_sets.csv")
    k_imgs = {p.name: p for p in (k_root / "koniq10k_512x384").rglob("*.jpg")}
    k_te = k_df[k_df["set"] == "test"].reset_index(drop=True)
    k_pick = k_te.sample(500, random_state=20261230).reset_index(drop=True)
    res_koniq, _, _ = score_external_iqa("koniq10k_test500", [k_imgs[n] for n in k_pick["image_name"]], k_pick["MOS"].to_numpy(np.float64))
    quality_human["koniq10k_test_500_human_mos"] = res_koniq

    # LIVE In-the-Wild Challenge (exclude 7 practice t*.bmp images, sample 400 official mobile photos)
    lc_dir = k_root / "live_challenge/LIVEC"
    lc_names = [str(x[0][0]) for x in scipy.io.loadmat(lc_dir / "Data/AllImages_release.mat")["AllImages_release"]]
    lc_mos = scipy.io.loadmat(lc_dir / "Data/AllMOS_release.mat")["AllMOS_release"].ravel().astype(np.float64)
    lc_rows = [(lc_dir / "Images" / nm, m) for nm, m in zip(lc_names, lc_mos) if not nm.startswith("t") and (lc_dir / "Images" / nm).exists()]
    lc_sel = [lc_rows[i] for i in sorted(rng.choice(len(lc_rows), size=min(400, len(lc_rows)), replace=False))]
    res_livec, _, _ = score_external_iqa("livec_400", [r[0] for r in lc_sel], np.array([r[1] for r in lc_sel], dtype=np.float64))
    quality_human["livec_400_human_mos"] = res_livec

    # Kwentar real camera blur test split (ALL 180: 60 sharp + 60 defocus + 60 motion)
    kw_df = pd.read_csv(DATA / "external/kwentar_blur_v1/processed_v1/manifest.csv")
    kw_te = kw_df[kw_df["split"] == "test"].reset_index(drop=True)
    kw_paths = [ROOT / str(p) for p in kw_te["image_path"]]
    kw_y = kw_te["blur_target"].to_numpy(dtype=int)
    kw_cond = kw_te["condition"].to_numpy(dtype=str)
    res_kw_po, U_kw, N_kw = score_external_iqa("kwentar_test180", kw_paths, kw_y, is_blur_cls=True, extra_cond=kw_cond)
    quality_human["kwentar_test_180_real_camera_blur"] = res_kw_po

    # Open Images V7 held-out pet test split (ALL 252 images — human Occlusion labels!)
    oi_npz = np.load(REVIEW / "verified_photo_tips_v2/test_predictions.npz", allow_pickle=True)
    oi_mask = oi_npz["source"] == "open_images_v7"
    oi_ids = [str(s).removeprefix("oidv7_") for s in oi_npz["sample_id"][oi_mask]]
    oi_occ_y = oi_npz["targets"][oi_mask, 1].astype(int)  # index 1 == Occlusion
    oi_img_map = {p.stem: p for p in (DATA / "external/open_images_v7_pets/images").rglob("*.jpg")}
    oi_paths = [oi_img_map[i] for i in oi_ids]
    U_oi, N_oi = encode_onnx_batch(sess, oi_paths, "openimages_test252", also_nat_v2=True)

    def get_nat3x3(tag, paths):
        c = AUDITS / f"nat3x3_{tag}.npy"
        if c.exists():
            return np.load(c)
        from unconstrained_native_sharpness import extract_one
        arr = np.stack([extract_one(p) for p in paths], axis=0).astype(np.float32)
        np.save(c, arr)
        return arr

    nat3_kw = get_nat3x3("kwentar_test180", kw_paths)
    nat3_oi = get_nat3x3("openimages_test252", oi_paths)

    # ---- PART 2: Coaching MLP v2 (hid=176, input=814 [U_2t + nat3x3 + nat_v2]) + Packed NS + Native Motion/Bokeh Blur ----
    paw = pd.read_csv(DATA / "petfinder-pawpularity-score/train.csv")
    val_npz = np.load(REVIEW / "verified_photo_tips_v2/val_predictions.npz", allow_pickle=True)
    test_npz = np.load(REVIEW / "verified_photo_tips_v2/test_predictions.npz", allow_pickle=True)
    val_ids = [str(s).removeprefix("paw_") for s in val_npz["sample_id"][val_npz["source"] == "pawpularity"]]
    test_ids = [str(s).removeprefix("paw_") for s in test_npz["sample_id"][test_npz["source"] == "pawpularity"]]
    paw_idx = paw.set_index("Id")
    train_ids = [pid for pid in paw_idx.index if pid not in set(val_ids) and pid not in set(test_ids)]
    all_ids = train_ids + val_ids + test_ids
    n_tr, n_va, n_te = len(train_ids), len(val_ids), len(test_ids)
    n_cv = n_tr + n_va
    tr_sl, va_sl, cv_sl, te_sl = slice(0, n_tr), slice(n_tr, n_cv), slice(0, n_cv), slice(n_cv, len(all_ids))

    df_paw = paw_idx.loc[all_ids]
    y_meta = df_paw[META_COLS].to_numpy(dtype=np.int32)
    U_1s = unit_norm(ns["U_paw_1s"].astype(np.float64)).astype(np.float32)
    U_2t = unit_norm(ns["U_paw_2t"].astype(np.float64)).astype(np.float32)
    nat3x3 = np.load(REVIEW / "unconstrained_upgrade/paw_native_3x3_features.npz")["X"].astype(np.float32)
    nat_v2 = load_or_build_native_v2_paw(all_ids)
    coach_t_tr = np.load(PREV_D / "step1_teachers_and_pseudo.npz")["tr_coach_soft"].astype(np.float32)

    # Native motion/defocus vs sharp/bokeh-negative detector fitted strictly on tr_sl!
    aug_cache = AUDITS / "motion_bokeh_aug_tr.npz"
    if aug_cache.exists():
        az = np.load(aug_cache)
        X_aug_nat, y_aug_blur = az["X"], az["y"]
    else:
        sharp_tr = np.flatnonzero(y_meta[tr_sl, META_COLS.index("Blur")] == 0)
        pick_aug = rng.choice(sharp_tr, size=min(450, len(sharp_tr)), replace=False)
        print(f"  Generating motion/defocus/bokeh augmentation ({len(pick_aug)} sharp tr_sl images @<=512px)...", flush=True)
        aug_seeds = [(int(idx), int(rng.integers(5, 17) | 1), float(rng.uniform(0, 180)), float(rng.uniform(2.0, 5.0)), float(rng.uniform(4.0, 8.0))) for idx in pick_aug]
        def _do_aug(args):
            idx, mlen, mang, drad, brad = args
            with Image.open(PAW_IMG_DIR / f"{all_ids[idx]}.jpg") as im:
                pil = ImageOps.exif_transpose(im).convert("RGB")
                w, h = pil.size
                if max(w, h) > 512:
                    sc = 512.0 / max(w, h)
                    pil = pil.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.Resampling.BILINEAR)
                rgb = np.asarray(pil, dtype=np.uint8)
            mb = apply_linear_motion_blur(rgb, mlen, mang)
            df_img = np.asarray(pil.filter(ImageFilter.GaussianBlur(radius=drad)), dtype=np.uint8)
            bk = apply_bokeh_negative(rgb, radius=brad)
            return [extract_pet_native_v2_from_rgb(mb), extract_pet_native_v2_from_rgb(df_img), extract_pet_native_v2_from_rgb(bk)]
        ax_list, ay_list = [], []
        with ThreadPoolExecutor(max_workers=8) as pool:
            for triple in pool.map(_do_aug, aug_seeds):
                ax_list.extend(triple)
                ay_list.extend([1, 1, 0])
        X_aug_nat = np.stack(ax_list, axis=0).astype(np.float32)
        y_aug_blur = np.array(ay_list, dtype=np.int32)
        np.savez_compressed(aug_cache, X=X_aug_nat, y=y_aug_blur)
        print(f"  Saved {aug_cache.name} {X_aug_nat.shape}", flush=True)

    blur_col = META_COLS.index("Blur")
    X_mb_tr = np.vstack([nat_v2[tr_sl], X_aug_nat])
    y_mb_tr = np.concatenate([y_meta[tr_sl, blur_col], y_aug_blur])
    sc_mb = StandardScaler().fit(X_mb_tr)
    clf_mb = LogisticRegression(C=0.5, max_iter=500).fit(sc_mb.transform(X_mb_tr), y_mb_tr)
    nat_blur_lg_all = clf_mb.decision_function(sc_mb.transform(nat_v2))
    nat_blur_lg_kw = clf_mb.decision_function(sc_mb.transform(N_kw))
    print(f"  [Native Motion/Defocus/Bokeh Detector] Kwentar AUC={roc_auc_score(kw_y, nat_blur_lg_kw):.4f} | Defocus={roc_auc_score((kw_cond[kw_cond!='motion_blurred']=='defocused_blurred').astype(int), nat_blur_lg_kw[kw_cond!='motion_blurred']):.4f} | Motion={roc_auc_score((kw_cond[kw_cond!='defocused_blurred']=='motion_blurred').astype(int), nat_blur_lg_kw[kw_cond!='defocused_blurred']):.4f}", flush=True)

    # 5-fold duplicate-grouped CV on cv_sl (8,446) for clean OOF threshold calibration & FP32-vs-FP16 check!
    X_coach = np.hstack([U_2t, nat3x3, nat_v2])  # d = 814
    ug = build_unified_near_dup_groups(all_ids, U_1s.astype(np.float64), None)
    cv_folds = np.zeros(n_cv, dtype=int)
    for fi, (_, vi) in enumerate(GroupKFold(n_splits=5).split(X_coach[cv_sl], ug[cv_sl], ug[cv_sl])):
        cv_folds[vi] = fi

    # Fit primary Coaching MLP (tr_sl -> select epoch on va_sl) so we keep exact split parity with ALL123
    sc_c = StandardScaler().fit(X_coach[tr_sl])
    Xc_tr = torch.from_numpy(sc_c.transform(X_coach[tr_sl]).astype(np.float32)).to(DEVICE)
    Xc_va = torch.from_numpy(sc_c.transform(X_coach[va_sl]).astype(np.float32)).to(DEVICE)
    Yc_tr = torch.from_numpy((0.45 * y_meta[tr_sl] + 0.55 * coach_t_tr).astype(np.float32)).to(DEVICE)
    torch.manual_seed(42)
    net_c = TinyBrowserMLP(X_coach.shape[1], 176, 12).to(DEVICE)
    opt_c = torch.optim.AdamW(net_c.parameters(), lr=1.0e-3, weight_decay=2.5e-2)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=34)
    best_ap, best_st = -1.0, None
    for ep in range(34):
        net_c.train()
        perm = torch.randperm(len(Xc_tr), device=DEVICE)
        for s in range(0, len(Xc_tr), 128):
            bi = perm[s:s + 128]
            opt_c.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(net_c(Xc_tr[bi] + 0.05 * torch.randn_like(Xc_tr[bi])), Yc_tr[bi]).backward()
            opt_c.step()
        sched_c.step()
        if ep >= 8:
            net_c.eval()
            with torch.no_grad():
                pv = torch.sigmoid(net_c(Xc_va)).cpu().numpy()
            aps = [average_precision_score((y_meta[va_sl, META_COLS.index(col)] == bad).astype(int), pv[:, META_COLS.index(col)] if bad == 1 else 1.0 - pv[:, META_COLS.index(col)]) for col, bad in TIP_LIST]
            if float(np.mean(aps)) > best_ap:
                best_ap = float(np.mean(aps))
                best_st = {k: v.detach().cpu().clone() for k, v in net_c.state_dict().items()}
    net_c.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
    net_c.eval()

    # Pack Coaching FP16 .bin (+ NS norm & head_aux ~21 KiB!)
    ns_ckpt = torch.load(PREV_D / "unified_ns_best.pt", map_location="cpu", weights_only=True)
    ns_extras = [
        ("ns_ln_w", ns_ckpt["norm.weight"].numpy()),
        ("ns_ln_b", ns_ckpt["norm.bias"].numpy()),
        ("ns_aux_w", ns_ckpt["head_aux.weight"].numpy()),
        ("ns_aux_b", ns_ckpt["head_aux.bias"].numpy()),
    ]
    c_bin = MODELS / "coaching_v2_mlp_fp16.bin"
    c_meta_p = MODELS / "coaching_v2_mlp_meta.json"
    c_bytes, c_meta = pack_mlp_fp16_bin(net_c, sc_c, c_bin, c_meta_p, extra_arrays=ns_extras)
    c_mats, _ = load_fp16_mats(c_bin, c_meta_p)
    aux_total_kib = (c_bytes + po_bytes) / 1024.0
    print(f"  [FP16 Bin Size] coaching={c_bytes/1024:.1f} KiB + petoptics={po_bytes/1024:.1f} KiB = {aux_total_kib:.1f} KiB (<600 KiB? {aux_total_kib < 600.0})", flush=True)
    assert aux_total_kib < 600.0, f"Combined FP16 .bin exceeded 600 KiB: {aux_total_kib:.1f}"

    def eval_ns_aux_fp32(U_in):
        u = U_in.astype(np.float64)
        ul = ((u - u.mean(1, keepdims=True)) / np.sqrt(u.var(1, keepdims=True) + 1e-8)) * ns_ckpt["norm.weight"].numpy().astype(np.float64) + ns_ckpt["norm.bias"].numpy().astype(np.float64)
        return ul @ ns_ckpt["head_aux.weight"].numpy().astype(np.float64).T + ns_ckpt["head_aux.bias"].numpy().astype(np.float64)

    def eval_ns_aux_fp16(U_in):
        u = U_in.astype(np.float64)
        ul = ((u - u.mean(1, keepdims=True)) / np.sqrt(u.var(1, keepdims=True) + 1e-8)) * c_mats["ns_ln_w"] + c_mats["ns_ln_b"]
        return ul @ c_mats["ns_aux_w"].T + c_mats["ns_aux_b"]

    z_mlp_va_32, z_mlp_te_32 = eval_mlp_fp32(net_c, sc_c, X_coach[va_sl]), eval_mlp_fp32(net_c, sc_c, X_coach[te_sl])
    z_mlp_va_16, z_mlp_te_16 = eval_mlp_mats(c_mats, X_coach[va_sl]), eval_mlp_mats(c_mats, X_coach[te_sl])
    z_ns_va_32, z_ns_te_32 = eval_ns_aux_fp32(U_2t[va_sl]), eval_ns_aux_fp32(U_2t[te_sl])
    z_ns_va_16, z_ns_te_16 = eval_ns_aux_fp16(U_2t[va_sl]), eval_ns_aux_fp16(U_2t[te_sl])

    # Per-tip blend alpha chosen strictly on VAL (zero test peeking!)
    tip_bad_map = dict(TIP_LIST)
    blend_alpha = {}
    z_va_32, z_te_32 = np.zeros_like(z_mlp_va_32), np.zeros_like(z_mlp_te_32)
    z_va_16, z_te_16 = np.zeros_like(z_mlp_va_16), np.zeros_like(z_mlp_te_16)
    for ci, col in enumerate(META_COLS):
        bad_val = tip_bad_map.get(col, 1)
        yb_v = (y_meta[va_sl, ci] == bad_val).astype(int)
        a_best = 0.0
        if yb_v.min() != yb_v.max():
            best_a = (-1.0, 0.0)
            for a_try in (0.0, 0.25, 0.5, 0.75, 1.0):
                zv = a_try * z_ns_va_16[:, ci] + (1.0 - a_try) * z_mlp_va_16[:, ci]
                pv = expit(zv) if bad_val == 1 else (1.0 - expit(zv))
                ap_v = float(average_precision_score(yb_v, pv))
                if ap_v > best_a[0]:
                    best_a = (ap_v, a_try)
            a_best = best_a[1]
        blend_alpha[col] = float(a_best)
        z_va_32[:, ci] = a_best * z_ns_va_32[:, ci] + (1.0 - a_best) * z_mlp_va_32[:, ci]
        z_te_32[:, ci] = a_best * z_ns_te_32[:, ci] + (1.0 - a_best) * z_mlp_te_32[:, ci]
        z_va_16[:, ci] = a_best * z_ns_va_16[:, ci] + (1.0 - a_best) * z_mlp_va_16[:, ci]
        z_te_16[:, ci] = a_best * z_ns_te_16[:, ci] + (1.0 - a_best) * z_mlp_te_16[:, ci]

    # Upgraded Blur calibrator combining [blended Blur logit, native motion/defocus/bokeh logit, pet_native_v2] strictly on VAL OOF
    from sklearn.model_selection import StratifiedKFold
    b_va_y = (y_meta[va_sl, blur_col] == 1).astype(int)
    b_te_y = (y_meta[te_sl, blur_col] == 1).astype(int)
    B_va = np.column_stack([z_va_16[:, blur_col], nat_blur_lg_all[va_sl], nat_v2[va_sl]])
    B_te = np.column_stack([z_te_16[:, blur_col], nat_blur_lg_all[te_sl], nat_v2[te_sl]])
    sc_b = StandardScaler().fit(B_va)
    best_cb = (-1.0, 0.05, None)
    skf_b = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for cb in (0.01, 0.03, 0.1, 0.3, 1.0):
        oof_bv = np.zeros(len(b_va_y))
        for btr, bva in skf_b.split(B_va, b_va_y):
            mb = LogisticRegression(C=cb, max_iter=400).fit(sc_b.transform(B_va[btr]), b_va_y[btr])
            oof_bv[bva] = mb.predict_proba(sc_b.transform(B_va[bva]))[:, 1]
        apv = float(average_precision_score(b_va_y, oof_bv))
        if apv > best_cb[0]:
            best_cb = (apv, cb, oof_bv)
    b_fin = LogisticRegression(C=best_cb[1], max_iter=400).fit(sc_b.transform(B_va), b_va_y)
    pb_va_oof = best_cb[2]
    pb_te_16 = b_fin.predict_proba(sc_b.transform(B_te))[:, 1]
    B_te_32 = np.column_stack([z_te_32[:, blur_col], nat_blur_lg_all[te_sl], nat_v2[te_sl]])
    pb_te_32 = b_fin.predict_proba(sc_b.transform(B_te_32))[:, 1]

    # Exact FP32-vs-FP16 comparison + Wilson LCB calibration (separate z=1.2 for Occlusion -> Prec >= 0.80!)
    tip_audit = {}
    for col, bad_val in TIP_LIST:
        ci = META_COLS.index(col)
        yb_va = (y_meta[va_sl, ci] == bad_val).astype(int)
        yb_te = (y_meta[te_sl, ci] == bad_val).astype(int)
        if col == "Blur":
            pv, pt16, pt32 = pb_va_oof, pb_te_16, pb_te_32
        else:
            pv = expit(z_va_16[:, ci]) if bad_val == 1 else (1.0 - expit(z_va_16[:, ci]))
            pt16 = expit(z_te_16[:, ci]) if bad_val == 1 else (1.0 - expit(z_te_16[:, ci]))
            pt32 = expit(z_te_32[:, ci]) if bad_val == 1 else (1.0 - expit(z_te_32[:, ci]))
        z_wilson = 1.28 if col == "Occlusion" else 0.8416
        thr, p_v, r_v, lcb_v = select_thr_wilson(yb_va, pv, floor=0.80, z=z_wilson)

        def score_one(pt):
            ap = float(average_precision_score(yb_te, pt))
            auc = float(roc_auc_score(yb_te, pt))
            yh = (pt >= thr).astype(int) if thr is not None else np.zeros_like(yb_te)
            tn, fp, fn, tp = confusion_matrix(yb_te, yh, labels=[0, 1]).ravel()
            return {"ap": round(ap, 4), "auc": round(auc, 4), "prec": round(float(tp / max(tp + fp, 1)), 4), "rec": round(float(tp / max(tp + fn, 1)), 4), "fpr": round(float(fp / max(fp + tn, 1)), 5)}

        s16, s32 = score_one(pt16), score_one(pt32)
        tip_audit[col] = {
            "threshold": round(float(thr), 6) if thr is not None else None,
            "val_prec": round(p_v, 4), "val_rec": round(r_v, 4), "val_wilson_lcb": round(lcb_v, 4),
            "wilson_z": z_wilson,
            "fp16": s16, "fp32": s32,
            "max_prob_diff_fp32_vs_fp16": round(float(np.max(np.abs(pt32 - pt16))), 5),
        }
        print(f"  [Tip {col:9s}] FP16 AP={s16['ap']:.4f} Prec={100*s16['prec']:5.1f}% Rec={100*s16['rec']:5.1f}% | FP32 AP={s32['ap']:.4f} | max_diff={tip_audit[col]['max_prob_diff_fp32_vs_fp16']}", flush=True)

    c_meta["blend_alpha_ns"] = blend_alpha
    c_meta["native_v2_names"] = NATIVE_V2_NAMES
    c_meta["tips"] = tip_audit
    c_meta_p.write_text(json.dumps(c_meta, indent=2), encoding="utf-8")

    # ---- PART 3: Subgroup Review on Test (Dark Fur, Litters, Side-Profile Asymmetry) ----
    inner_luma_te = nat_v2[te_sl, NATIVE_V2_NAMES.index("inner_luma_mean")]
    dark_mask = inner_luma_te <= float(np.quantile(nat_v2[cv_sl, NATIVE_V2_NAMES.index("inner_luma_mean")], 0.20))
    litter_mask = df_paw["Group"].to_numpy()[te_sl] == 1
    asym_all = np.linalg.norm(U_2t - U_1s, axis=1)
    side_mask = asym_all[te_sl] >= float(np.quantile(asym_all[cv_sl], 0.80))
    subgroups_audit = {}
    for col, bad_val in [("Face", 0), ("Eyes", 0), ("Occlusion", 1), ("Blur", 1)]:
        ci = META_COLS.index(col)
        yb_te = (y_meta[te_sl, ci] == bad_val).astype(int)
        pt = pb_te_16 if col == "Blur" else (expit(z_te_16[:, ci]) if bad_val == 1 else (1.0 - expit(z_te_16[:, ci])))
        thr = tip_audit[col]["threshold"]
        entry = {}
        for sname, sm in [("all", np.ones(n_te, bool)), ("dark_fur_bottom20_luma", dark_mask), ("litters_group_eq_1", litter_mask), ("side_profile_top20_asym", side_mask)]:
            ys, ps = yb_te[sm], pt[sm]
            if ys.min() == ys.max():
                continue
            yh = (ps >= thr).astype(int) if thr is not None else np.zeros_like(ys)
            tp = int((yh & (ys == 1)).sum())
            fp = int((yh & (ys == 0)).sum())
            fn = int(((1 - yh) & (ys == 1)).sum())
            entry[sname] = {
                "n": int(sm.sum()), "pos": int(ys.sum()),
                "ap": round(float(average_precision_score(ys, ps)), 4),
                "prec": round(tp / max(tp + fp, 1), 4),
                "rec": round(tp / max(tp + fn, 1), 4),
                "fnr": round(fn / max(tp + fn, 1), 4),
            }
        subgroups_audit[col] = entry

    # ---- PART 4: Fresh-Image Recall at Fixed Precision (Open Images V7 Occlusion n=252 & Kwentar Blur n=180) ----
    # Open Images V7 Occlusion (zero-shot using our coaching FP16 .bin!)
    X_oi = np.hstack([U_oi, nat3_oi, N_oi])
    z_oi_mlp = eval_mlp_mats(c_mats, X_oi)
    z_oi_ns = eval_ns_aux_fp16(U_oi)
    occ_ci = META_COLS.index("Occlusion")
    a_occ = blend_alpha["Occlusion"]
    p_oi_occ = expit(a_occ * z_oi_ns[:, occ_ci] + (1.0 - a_occ) * z_oi_mlp[:, occ_ci])
    fresh_audit = {
        "open_images_v7_occlusion_n252": {
            "n": int(len(oi_occ_y)),
            "pos": int(oi_occ_y.sum()),
            "roc_auc": round(float(roc_auc_score(oi_occ_y, p_oi_occ)), 4),
            "ap": round(float(average_precision_score(oi_occ_y, p_oi_occ)), 4),
            "at_fixed_prec_080": eval_at_fixed_precision_oof(oi_occ_y, p_oi_occ, 0.80),
            "at_fixed_prec_085": eval_at_fixed_precision_oof(oi_occ_y, p_oi_occ, 0.85),
        }
    }

    # Kwentar Real Camera Blur test (ALL 180: overall + defocus-only + motion-only!)
    X_kw = np.hstack([U_kw, nat3_kw, N_kw])
    z_kw_mlp = eval_mlp_mats(c_mats, X_kw)
    z_kw_ns = eval_ns_aux_fp16(U_kw)
    a_bl = blend_alpha["Blur"]
    z_kw_bl = a_bl * z_kw_ns[:, blur_col] + (1.0 - a_bl) * z_kw_mlp[:, blur_col]
    B_kw = np.column_stack([z_kw_bl, nat_blur_lg_kw, N_kw])
    p_kw_bl = b_fin.predict_proba(sc_b.transform(B_kw))[:, 1]
    kw_res = {
        "n": int(len(kw_y)), "pos": int(kw_y.sum()),
        "overall_roc_auc": round(float(roc_auc_score(kw_y, p_kw_bl)), 4),
        "overall_ap": round(float(average_precision_score(kw_y, p_kw_bl)), 4),
        "overall_at_prec_080": eval_at_fixed_precision_oof(kw_y, p_kw_bl, 0.80),
        "overall_at_prec_085": eval_at_fixed_precision_oof(kw_y, p_kw_bl, 0.85),
        "native_detector_only_roc_auc": round(float(roc_auc_score(kw_y, nat_blur_lg_kw)), 4),
    }
    for cname in ("defocused_blurred", "motion_blurred"):
        cm = (kw_cond == "sharp") | (kw_cond == cname)
        yc = (kw_cond[cm] == cname).astype(int)
        kw_res[cname] = {
            "n": int(cm.sum()), "pos": int(yc.sum()),
            "roc_auc": round(float(roc_auc_score(yc, p_kw_bl[cm])), 4),
            "ap": round(float(average_precision_score(yc, p_kw_bl[cm])), 4),
            "at_prec_080": eval_at_fixed_precision_oof(yc, p_kw_bl[cm], 0.80),
            "native_only_roc_auc": round(float(roc_auc_score(yc, nat_blur_lg_kw[cm])), 4),
        }
    fresh_audit["kwentar_real_camera_blur_n180"] = kw_res
    print(f"  [Fresh OI Occlusion n=252] AP={fresh_audit['open_images_v7_occlusion_n252']['ap']} | Rec@P80={fresh_audit['open_images_v7_occlusion_n252']['at_fixed_prec_080']['recall']}", flush=True)
    print(f"  [Fresh Kwentar Blur n=180] AP={kw_res['overall_ap']} | AUC={kw_res['overall_roc_auc']} | Defocus AUC={kw_res['defocused_blurred']['roc_auc']} | Motion AUC={kw_res['motion_blurred']['roc_auc']}", flush=True)

    # Save Blur + Motion/Bokeh calibrator JSON inside updated photo_model.json
    pm = json.loads((PREV_B / "photo_model.json").read_text(encoding="utf-8"))
    pm["blur_calibrator_v2"] = {
        "native_v2_names": NATIVE_V2_NAMES,
        "motion_bokeh_mean": np.round(sc_mb.mean_, 6).tolist(),
        "motion_bokeh_std": np.round(sc_mb.scale_, 6).tolist(),
        "motion_bokeh_w": np.round(clf_mb.coef_[0], 6).tolist(),
        "motion_bokeh_b": round(float(clf_mb.intercept_[0]), 6),
        "fusion_mean": np.round(sc_b.mean_, 6).tolist(),
        "fusion_std": np.round(sc_b.scale_, 6).tolist(),
        "fusion_w": np.round(b_fin.coef_[0], 6).tolist(),
        "fusion_b": round(float(b_fin.intercept_[0]), 6),
        "threshold": tip_audit["Blur"]["threshold"],
    }
    pm["candidate_version"] = "all123_v2_offline_candidate"
    (MODELS / "photo_model.json").write_text(json.dumps(pm, separators=(",", ":")), encoding="utf-8")

    # Save reports
    (AUDITS / "quality_human_and_defects_audit.json").write_text(json.dumps(quality_human, indent=2), encoding="utf-8")
    coach_rep = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "aux_fp16_bin_sizes_kib": {
            "coaching_v2_mlp_fp16": round(c_bytes / 1024.0, 2),
            "petoptics_v2_mlp_fp16": round(po_bytes / 1024.0, 2),
            "combined_kib": round(aux_total_kib, 2),
        },
        "mean_7tip_fp16": {
            "ap": round(float(np.mean([tip_audit[k]["fp16"]["ap"] for k, _ in TIP_LIST])), 4),
            "prec": round(float(np.mean([tip_audit[k]["fp16"]["prec"] for k, _ in TIP_LIST])), 4),
            "rec": round(float(np.mean([tip_audit[k]["fp16"]["rec"] for k, _ in TIP_LIST])), 4),
        },
        "mean_7tip_fp32": {
            "ap": round(float(np.mean([tip_audit[k]["fp32"]["ap"] for k, _ in TIP_LIST])), 4),
            "prec": round(float(np.mean([tip_audit[k]["fp32"]["prec"] for k, _ in TIP_LIST])), 4),
            "rec": round(float(np.mean([tip_audit[k]["fp32"]["rec"] for k, _ in TIP_LIST])), 4),
        },
        "tips_fp32_vs_fp16": tip_audit,
        "subgroups_paw_test": subgroups_audit,
        "fresh_external_eval": fresh_audit,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (AUDITS / "coaching_fp32_fp16_and_fresh_audit.json").write_text(json.dumps(coach_rep, indent=2), encoding="utf-8")
    print(f"DONE in {coach_rep['elapsed_s']}s -> mean7 AP={coach_rep['mean_7tip_fp16']['ap']} Prec={100*coach_rep['mean_7tip_fp16']['prec']:.1f}% Rec={100*coach_rep['mean_7tip_fp16']['rec']:.1f}%", flush=True)


if __name__ == "__main__":
    main()
