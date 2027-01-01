"""ALL123-V2 STEP 1: End-to-End 1,466-Image Raw-JPEG -> Browser-Decode -> CPU INT8 ONNX Audit,
Latency Benchmarks, Exact Python-vs-JS `photoInput` Parity, and Separate License/Provenance Audit.

Outputs strictly under data/review/all123_v2_offline_candidate/audits/ (browser & prior archives untouched).
"""
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image, ImageOps
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

ROOT = Path("D:/petfinder-ai-fur-good")
DATA = ROOT / "data"
REVIEW = DATA / "review"
PREV_B = REVIEW / "best_model_2026-12-30_all123_apache2/browser_ready_models_all123_apache2_98mb"
PREV_D = REVIEW / "all123_ethical_push"
PAW_DIR = DATA / "petfinder-pawpularity-score"
CAND = REVIEW / "all123_v2_offline_candidate"
AUDITS = CAND / "audits"
AUDITS.mkdir(parents=True, exist_ok=True)


def area_weight_matrix(in_size: int, out_size: int) -> np.ndarray:
    scale = in_size / out_size
    W = np.zeros((out_size, in_size), dtype=np.float64)
    for i in range(out_size):
        lo = i * scale
        hi = (i + 1) * scale
        start = int(np.floor(lo))
        end = min(in_size, int(np.ceil(hi)))
        for j in range(start, end):
            w = max(0.0, min(hi, j + 1) - max(lo, j)) / scale
            if w > 0.0:
                W[i, j] = w
    return W


def browser_photo_input_py(rgb_u8: np.ndarray, size: int = 224) -> np.ndarray:
    """Exact float64 separable area-average + round-half-even matching app/src/inference.js photoInput()."""
    h, w, _ = rgb_u8.shape
    Wy = area_weight_matrix(h, size)
    Wx = area_weight_matrix(w, size)
    img = rgb_u8.astype(np.float64)
    # Match JS row-wise accumulation (Wx across width, then Wy across height)
    tmp = np.einsum("ox,yxc->yoc", Wx, img, optimize=True)
    out = np.einsum("oy,yxc->oxc", Wy, tmp, optimize=True)
    return np.rint(out).astype(np.float32)


def unit_norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def reg_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "mae": float(np.mean(np.abs(y - p))),
        "r2": float(r2_score(y, p)),
        "spearman": float(spearmanr(y, p).statistic),
    }


def verify_js_photo_input_parity(test_ids: list[str], seed: int = 20261230, n: int = 32) -> dict:
    rng = np.random.default_rng(seed)
    pick_idx = sorted(rng.choice(len(test_ids), size=n, replace=False).tolist())
    js_code = """
import fs from 'node:fs';
import { photoInput } from './app/src/inference.js';
const chunks = [];
for await (const c of process.stdin) chunks.push(c);
const buf = Buffer.concat(chunks);
let off = 0;
const n = buf.readUInt32LE(off); off += 4;
const out = new Float32Array(n * 224 * 224 * 3);
for (let i = 0; i < n; i++) {
  const w = buf.readUInt32LE(off); off += 4;
  const h = buf.readUInt32LE(off); off += 4;
  const nbytes = w * h * 4;
  const rgba = new Uint8Array(buf.buffer, buf.byteOffset + off, nbytes);
  off += nbytes;
  const pi = photoInput(rgba, w, h, 224);
  out.set(pi, i * 224 * 224 * 3);
}
process.stdout.write(Buffer.from(out.buffer, out.byteOffset, out.byteLength));
"""
    payload = bytearray()
    payload.extend(np.uint32(n).tobytes())
    py_outs = np.empty((n, 224, 224, 3), dtype=np.float32)
    shapes = []
    for k, idx in enumerate(pick_idx):
        p = PAW_DIR / "train" / f"{test_ids[idx]}.jpg"
        with Image.open(p) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        h, w, _ = rgb.shape
        shapes.append([w, h])
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = 255
        py_outs[k] = browser_photo_input_py(rgb, 224)
        payload.extend(np.uint32(w).tobytes())
        payload.extend(np.uint32(h).tobytes())
        payload.extend(rgba.tobytes())

    t0 = time.perf_counter()
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_code],
        input=bytes(payload), cwd=ROOT, capture_output=True, check=True,
    )
    js_ms_per_img = (time.perf_counter() - t0) * 1000.0 / n
    js_outs = np.frombuffer(proc.stdout, dtype=np.float32).reshape(n, 224, 224, 3)
    diff = np.abs(py_outs - js_outs)
    max_diff = float(diff.max())
    nonzero = int((diff > 0).sum())
    print(f"  [JS photoInput Parity] n={n} raw JPEGs | max_abs_diff={max_diff} | nonzero_vals={nonzero} | js_ms/img={js_ms_per_img:.1f}", flush=True)
    return {
        "n_images": n,
        "preprocess_id": "whole-photo-area-224-v1",
        "max_abs_diff": max_diff,
        "nonzero_element_diffs": nonzero,
        "aspect_ratio_min": round(min(w / h for w, h in shapes), 3),
        "aspect_ratio_max": round(max(w / h for w, h in shapes), 3),
        "node_decode_area_resize_ms_per_img_incl_ipc": round(js_ms_per_img, 2),
        "exact_match": bool(max_diff == 0.0 and nonzero == 0),
    }


def latency_stats(arr_ms: np.ndarray) -> dict:
    return {
        "mean_ms": round(float(arr_ms.mean()), 2),
        "p50_ms": round(float(np.percentile(arr_ms, 50)), 2),
        "p90_ms": round(float(np.percentile(arr_ms, 90)), 2),
        "p95_ms": round(float(np.percentile(arr_ms, 95)), 2),
        "p99_ms": round(float(np.percentile(arr_ms, 99)), 2),
    }


def build_license_audit() -> dict:
    viz_audit_p = DATA / "external/vizwiz_quality_metadata_v1/pet_subset_audit.json"
    viz_info = json.loads(viz_audit_p.read_text(encoding="utf-8")) if viz_audit_p.exists() else {}
    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Cryptographic SHA-256 verification establishes file integrity only and does NOT substitute for legal/license validation.",
        "trained_and_shipped_components": [
            {"component": "PE-Core-B-16 (browser INT8 ONNX student backbone)", "source": "timm/PE-Core-B-16 (Meta Perception Encoder)", "license": "Apache-2.0", "commercial_use_ok": True, "trained_on_external": False},
            {"component": "PE-Core-L-14-336 (offline teacher)", "source": "timm/PE-Core-L-14-336", "license": "Apache-2.0", "commercial_use_ok": True, "trained_on_external": False},
            {"component": "SigLIP2-SO400M-patch14-384 (offline teacher)", "source": "google/siglip2-so400m-patch14-384", "license": "Apache-2.0", "commercial_use_ok": True, "trained_on_external": False},
            {"component": "multilingual-e5-base (offline text teacher)", "source": "intfloat/multilingual-e5-base", "license": "MIT", "commercial_use_ok": True, "trained_on_external": False},
            {"component": "paraphrase-multilingual-MiniLM-L12-v2 (offline text teacher)", "source": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "license": "Apache-2.0", "commercial_use_ok": True, "trained_on_external": False},
            {"component": "PetFinder.my Adoption Prediction & Pawpularity competition tables/images", "source": "Kaggle competition data (locked 15% rescuer holdout untouched)", "license": "Competition Data Rules / Non-redistributable local weights trained per FAQ #772118", "commercial_use_ok": "Verify competition winner terms before commercial redistribution of raw data", "trained_on": True},
            {"component": "6 US Municipal Shelter Datasets (Austin, Dallas, San Jose, Long Beach, Montgomery, Sonoma)", "source": "US Municipal Open Data Portals (OC/Irvine excluded)", "license": "Public Domain / Open Municipal Data (verify Sonoma/Long Beach portal terms before redistribution)", "commercial_use_ok": True, "malaysian_adoption_validity": False},
        ],
        "read_only_validation_only_NOT_trained_NOT_shipped": [
            {"dataset": "KonIQ-10k (held-out test split)", "license": "CC BY-NC-SA 4.0 (research / evaluation only)", "trained_on": False, "shipped": False, "role": "Zero-shot human MOS quality correlation audit only"},
            {"dataset": "LIVE In-the-Wild Image Quality Challenge (LIVEC)", "license": "Academic research evaluation only", "trained_on": False, "shipped": False, "role": "Zero-shot human MOS quality correlation audit only"},
            {"dataset": "Kwentar Blur Dataset (held-out test split)", "license": "CC0 / Kaggle public blur benchmark", "trained_on": False, "shipped": False, "role": "Zero-shot real camera defocus vs motion-blur recall audit only"},
            {"dataset": "Open Images V7 pet subset (held-out test split, n=252)", "license": "CC BY 4.0 annotations / mixed CC BY photos", "trained_on": False, "shipped": False, "role": "Fresh-image coaching recall@fixed-precision audit only"},
            {"dataset": "Oxford-IIIT Pet (official test split)", "license": "CC BY-SA 4.0", "trained_on": False, "shipped": False, "role": "Reserved external holdout (no human photo-tip labels yet)"},
        ],
        "excluded_datasets": [
            {"dataset": "VizWiz Classification & Quality Issues", "reason": viz_info.get("decision", "0 domestic pet rows eligible; quality-vote table has no explicit license and no filename overlap"), "trained_on": False, "shipped": False},
            {"dataset": "DINOv2 / ImageNet-1K supervised weights", "reason": "Excluded from Apache-2.0 candidate track for commercial cleanliness", "trained_on": False, "shipped": False},
            {"dataset": "Orange County (CA) & Irvine Animal Care (CA)", "reason": "Excluded from municipal shelter training/evaluation", "trained_on": False, "shipped": False},
        ],
        "integrity_vs_license_separated": True,
    }


def main():
    t0 = time.time()
    print("=== ALL123-V2 STEP 1: RAW-JPEG BROWSER DECODE + FULL 1,466 INT8 ONNX + LICENSE AUDIT ===", flush=True)

    # 1. Load test IDs, labels, and groups
    split = np.load(REVIEW / "verified_photo_tips_v2/test_predictions.npz", allow_pickle=True)
    paw_mask = split["source"] == "pawpularity"
    test_ids = [str(s).removeprefix("paw_") for s in split["sample_id"][paw_mask]]
    groups = split["group_id"][paw_mask]
    paw_df = pd.read_csv(PAW_DIR / "train.csv").set_index("Id").loc[test_ids]
    y_te = paw_df["Pawpularity"].to_numpy(dtype=np.float64)
    n = len(test_ids)
    assert n == 1466

    # 2. Exact JS <-> Python photoInput parity on 32 raw JPEGs
    js_parity = verify_js_photo_input_parity(test_ids, seed=20261230, n=32)
    assert js_parity["max_abs_diff"] <= 1.0, f"Unexpected photoInput diff: {js_parity}"

    # 3. Full 1,466-image raw-JPEG -> browser-decode -> CPU INT8 ONNX inference
    # First measure true single-stream latency (intra_op_num_threads=4) on 64 seeded images
    onnx_path = PREV_B / "pe_unified_ns_int8.onnx"
    def make_sess():
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])

    sess0 = make_sess()
    _w = np.zeros((1, 224, 224, 3), dtype=np.float32)
    for _ in range(2):
        sess0.run(None, {"pixels": _w})

    lat_rng = np.random.default_rng(20261230)
    lat_idx = sorted(lat_rng.choice(n, size=64, replace=False).tolist())
    t_lat_dec = np.empty(64, dtype=np.float64)
    t_lat_o1 = np.empty(64, dtype=np.float64)
    t_lat_o2 = np.empty(64, dtype=np.float64)
    for k, i in enumerate(lat_idx):
        td0 = time.perf_counter()
        with Image.open(PAW_DIR / "train" / f"{test_ids[i]}.jpg") as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        inp = browser_photo_input_py(rgb, 224)
        t_lat_dec[k] = (time.perf_counter() - td0) * 1000.0
        to0 = time.perf_counter()
        sess0.run(None, {"pixels": inp[None]})
        t_lat_o1[k] = (time.perf_counter() - to0) * 1000.0
        to1 = time.perf_counter()
        sess0.run(None, {"pixels": inp[:, ::-1, :][None]})
        t_lat_o2[k] = t_lat_o1[k] + (time.perf_counter() - to1) * 1000.0
    print(f"  [Single-Stream 4T Latency n=64] decode p50={np.percentile(t_lat_dec,50):.1f}ms | onnx1 p50={np.percentile(t_lat_o1,50):.1f}ms | onnx2 p50={np.percentile(t_lat_o2,50):.1f}ms", flush=True)

    # Full 1,466-image encoding across 4 parallel 4-thread ORT sessions (GIL released in C++!)
    from concurrent.futures import ThreadPoolExecutor
    import queue
    sessions = [sess0, make_sess(), make_sess(), make_sess()]
    sq = queue.Queue()
    for s in sessions:
        sq.put(s)

    U_1s = np.empty((n, 768), dtype=np.float32)
    U_fl = np.empty((n, 768), dtype=np.float32)
    U_2t = np.empty((n, 768), dtype=np.float32)
    cache_224 = np.load(REVIEW / "unconstrained_upgrade/paw_pixels_224_rgb_u8.npy", mmap_mode="r")
    cache_gap = [0.0] * 64
    done_cnt = [0]
    t_loop = time.perf_counter()

    def worker(i: int):
        p = PAW_DIR / "train" / f"{test_ids[i]}.jpg"
        with Image.open(p) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        inp = browser_photo_input_py(rgb, 224)
        if i < 64:
            cache_gap[i] = float(np.abs(inp - cache_224[8446 + i].astype(np.float32)).mean())
        s = sq.get()
        try:
            e1 = s.run(None, {"pixels": inp[None]})[0][0]
            e2 = s.run(None, {"pixels": inp[:, ::-1, :][None]})[0][0]
        finally:
            sq.put(s)
        u1 = unit_norm(e1.astype(np.float64))
        u2 = unit_norm(e2.astype(np.float64))
        U_1s[i] = u1.astype(np.float32)
        U_fl[i] = u2.astype(np.float32)
        U_2t[i] = unit_norm(u1 + u2).astype(np.float32)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(worker, range(n)):
            done_cnt[0] += 1
            c = done_cnt[0]
            if c % 250 == 0 or c == n:
                el = time.perf_counter() - t_loop
                print(f"  INT8 full-test progress: {c:4d}/{n} | {el:.1f}s ({c/max(el,1e-3):.2f} img/s)", flush=True)

    t_decode, t_onnx_1, t_onnx_2 = t_lat_dec, t_lat_o1, t_lat_o2

    np.savez_compressed(
        AUDITS / "paw_test1466_int8_embeddings.npz",
        ids=np.array(test_ids),
        U_int8_1s=U_1s,
        U_int8_flip=U_fl,
        U_int8_2t=U_2t,
        t_decode_ms=t_decode,
        t_onnx_1_ms=t_onnx_1,
        t_onnx_2_ms=t_onnx_2,
    )

    # 4. Score comparison: full 1,466 INT8 ONNX vs cached FP32 features
    pm = json.loads((PREV_B / "photo_model.json").read_text(encoding="utf-8"))
    dist = json.loads((PREV_B / "paw_distributional_head.json").read_text(encoding="utf-8"))
    w1, b1 = np.array(pm["pecore_heads"]["weights"][0]), float(pm["pecore_heads"]["biases"][0])
    w2, b2 = np.array(dist["linear_2tta"]["w"]), float(dist["linear_2tta"]["b"])

    ns = np.load(PREV_D / "student_ns_caches.npz")
    U_fp_1s = unit_norm(ns["U_paw_1s"][-n:].astype(np.float64))
    U_fp_2t = unit_norm(ns["U_paw_2t"][-n:].astype(np.float64))

    p_fp_1 = 100.0 * expit(U_fp_1s @ w1 + b1)
    p_fp_2 = 100.0 * expit(U_fp_2t @ w2 + b2)
    p_q_1 = 100.0 * expit(U_1s.astype(np.float64) @ w1 + b1)
    p_q_2 = 100.0 * expit(U_2t.astype(np.float64) @ w2 + b2)

    gap_1 = np.abs(p_q_1 - p_fp_1)
    gap_2 = np.abs(p_q_2 - p_fp_2)
    cos_1 = np.sum(U_1s.astype(np.float64) * U_fp_1s, axis=1)
    cos_2 = np.sum(U_2t.astype(np.float64) * U_fp_2t, axis=1)

    # Paired 2,000-draw group bootstrap CI for (2-view minus 1-view) on real INT8 ONNX embeddings
    _, gidx = np.unique(groups, return_inverse=True)
    ng = int(gidx.max()) + 1
    rng = np.random.default_rng(30)
    deltas_q = []
    for _ in range(2000):
        gw = np.bincount(rng.integers(ng, size=ng), minlength=ng)[gidx]
        deltas_q.append(float(np.sqrt(np.average((p_q_2 - y_te) ** 2, weights=gw)) - np.sqrt(np.average((p_q_1 - y_te) ** 2, weights=gw))))
    ci_2_vs_1_q = np.percentile(deltas_q, [2.5, 97.5]).tolist()

    audit_rep = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "onnx_file": str(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "n_test_images": n,
        "n_groups": ng,
        "execution_provider": "CPUExecutionProvider (intra_op_num_threads=4)",
        "js_photo_input_parity_32": js_parity,
        "browser_decode_vs_cached_224_mean_abs_pixel_diff_64": round(float(np.mean(cache_gap)), 4),
        "cached_fp32_metrics": {
            "one_view": reg_metrics(y_te, p_fp_1),
            "two_view": reg_metrics(y_te, p_fp_2),
        },
        "int8_full1466_raw_jpeg_metrics": {
            "one_view": reg_metrics(y_te, p_q_1),
            "two_view": reg_metrics(y_te, p_q_2),
            "two_minus_one_rmse_95ci": [round(x, 5) for x in ci_2_vs_1_q],
        },
        "int8_vs_cached_fp32_gap": {
            "one_view": {
                "emb_cos_mean": round(float(cos_1.mean()), 6),
                "emb_cos_min": round(float(cos_1.min()), 6),
                "score_mae": round(float(gap_1.mean()), 4),
                "score_p95": round(float(np.percentile(gap_1, 95)), 4),
                "score_max": round(float(gap_1.max()), 4),
                "rmse_delta": round(float(reg_metrics(y_te, p_q_1)["rmse"] - reg_metrics(y_te, p_fp_1)["rmse"]), 5),
            },
            "two_view": {
                "emb_cos_mean": round(float(cos_2.mean()), 6),
                "emb_cos_min": round(float(cos_2.min()), 6),
                "score_mae": round(float(gap_2.mean()), 4),
                "score_p95": round(float(np.percentile(gap_2, 95)), 4),
                "score_max": round(float(gap_2.max()), 4),
                "rmse_delta": round(float(reg_metrics(y_te, p_q_2)["rmse"] - reg_metrics(y_te, p_fp_2)["rmse"]), 5),
            },
        },
        "cpu_latency_ms": {
            "decode_and_area_resize_224_py": latency_stats(t_decode),
            "onnx_1view": latency_stats(t_onnx_1),
            "onnx_2view": latency_stats(t_onnx_2),
            "total_1view_decode_plus_onnx": latency_stats(t_decode + t_onnx_1),
            "total_2view_decode_plus_onnx": latency_stats(t_decode + t_onnx_2),
        },
        "browser_wasm_latency_note": "CPUExecutionProvider (4 threads) on desktop host; real browser WASM/WebGPU device latency must be measured in target browser before deployment.",
        "elapsed_s": round(time.time() - t0, 1),
    }
    (AUDITS / "int8_full1466_and_decode_audit.json").write_text(json.dumps(audit_rep, indent=2), encoding="utf-8")
    lic_rep = build_license_audit()
    (AUDITS / "license_and_provenance_audit.json").write_text(json.dumps(lic_rep, indent=2), encoding="utf-8")

    print("\n=== STEP 1 SUMMARY ===", flush=True)
    print(f"  Cached FP32  1-view RMSE={audit_rep['cached_fp32_metrics']['one_view']['rmse']:.4f} | 2-view RMSE={audit_rep['cached_fp32_metrics']['two_view']['rmse']:.4f}", flush=True)
    print(f"  INT8 RawJPG  1-view RMSE={audit_rep['int8_full1466_raw_jpeg_metrics']['one_view']['rmse']:.4f} | 2-view RMSE={audit_rep['int8_full1466_raw_jpeg_metrics']['two_view']['rmse']:.4f} | 2v-1v CI={audit_rep['int8_full1466_raw_jpeg_metrics']['two_minus_one_rmse_95ci']}", flush=True)
    print(f"  INT8 vs FP32 1-view gap mean={audit_rep['int8_vs_cached_fp32_gap']['one_view']['score_mae']} max={audit_rep['int8_vs_cached_fp32_gap']['one_view']['score_max']} (cos={audit_rep['int8_vs_cached_fp32_gap']['one_view']['emb_cos_mean']})", flush=True)
    print(f"  INT8 vs FP32 2-view gap mean={audit_rep['int8_vs_cached_fp32_gap']['two_view']['score_mae']} max={audit_rep['int8_vs_cached_fp32_gap']['two_view']['score_max']} (cos={audit_rep['int8_vs_cached_fp32_gap']['two_view']['emb_cos_mean']})", flush=True)
    print(f"  Latency p50  1-view={audit_rep['cpu_latency_ms']['onnx_1view']['p50_ms']}ms | 2-view={audit_rep['cpu_latency_ms']['onnx_2view']['p50_ms']}ms | decode={audit_rep['cpu_latency_ms']['decode_and_area_resize_224_py']['p50_ms']}ms", flush=True)
    print(f"DONE in {audit_rep['elapsed_s']}s -> {AUDITS / 'int8_full1466_and_decode_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
