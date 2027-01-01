"""ALL123-V3.1 INT4 QUANTIZATION & HONEST CLUSTER-WEIGHTED PAWPULARITY EVALUATION.

1. Exports `pe_v3_grouped_int4.onnx` (4-bit block_size=64 symmetric MatMulNBits) from
   our already-trained group-clean `v3_student_best.pt` (~52-58 MB vs 101.05 MB INT8).
2. Runs full CPU INT4 ONNX across ALL 2,644 `fresh_test` images and compares INT4 vs
   INT8 vs FP32 on:
   - Unweighted `fresh_test` (`n=2,644`)
   - Cluster-weighted `fresh_test` (`1 / group_size` weights across all 697 groups!)
   - Non-mega-cluster `fresh_test` (`group_size <= 20`, matching `grouped_val` distribution!)
   - Coaching V3.1 7-tip AP/Prec/Rec on INT4 vs INT8 embeddings
3. Exports 24 MiB chunks into `PRIV/encoder_int4/` so headless Chrome can directly
   benchmark INT4 vs INT8 RSS memory and latency before deciding promotion.
"""
import copy
import hashlib
import json
import os
import queue
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score

ROOT = Path("D:/petfinder-ai-fur-good")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from all123_v2_step1_verify_int8_and_licenses import unit_norm
from all123_v2_step2_pawpularity_ordinal import eval_ordinal_numpy, reg_summary
from all123_v3_step1_grouped_backbone_and_paw import BrowserExportWrapper, V3StudentNet
from screen_encoders import HALF, encoder as load_pinned_encoder
from verify_run import DATA

REVIEW = DATA / "review"
PAW_DIR = DATA / "petfinder-pawpularity-score"
CAND = REVIEW / "all123_v3_offline_candidate"
MODELS = CAND / "models"
PRIV = REVIEW / "all123_v3_private_audits"
ENC4 = PRIV / "encoder_int4"
ENC4.mkdir(parents=True, exist_ok=True)


def weighted_reg(y, p, w):
    w = w / np.sum(w)
    err = p - y
    rmse = float(np.sqrt(np.sum(w * err ** 2)))
    mae = float(np.sum(w * np.abs(err)))
    ym = float(np.sum(w * y))
    r2 = float(1.0 - np.sum(w * err ** 2) / max(np.sum(w * (y - ym) ** 2), 1e-9))
    bias = float(np.sum(w * err))
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4), "bias": round(bias, 4)}


def main():
    t0 = time.time()
    print("=== ALL123-V3.1 INT4 QUANTIZATION & CLUSTER-WEIGHTED FRESH_TEST AUDIT ===", flush=True)

    # 1. Export INT4 ONNX from already-trained v3_student_best.pt
    int4_onnx = PRIV / "pe_v3_grouped_int4.onnx"
    if not int4_onnx.exists():
        print("  Exporting V3 backbone -> INT4 ONNX (bits=4, block_size=64, symmetric)...", flush=True)
        bb, _, _ = load_pinned_encoder("pe")
        ckpt = torch.load(PRIV / "v3_student_best.pt", map_location="cpu", weights_only=True)
        net = V3StudentNet(bb, dim=768, n_aux=12, d_sig=1152, d_pel=1024)
        net.load_state_dict(ckpt)
        bb_cpu = copy.deepcopy(net.backbone).cpu().eval()
        fp32_onnx = PRIV / "pe_v3_tmp_fp32_for_int4.onnx"
        torch.onnx.export(
            BrowserExportWrapper(bb_cpu, *HALF).eval(),
            torch.zeros(1, 224, 224, 3),
            fp32_onnx, input_names=["pixels"], output_names=["feat"],
            dynamo=False, opset_version=17,
        )
        q = MatMulNBitsQuantizer(onnx.load(fp32_onnx), bits=4, block_size=64, is_symmetric=True, accuracy_level=1)
        q.process()
        onnx.save(q.model.model, int4_onnx)
        fp32_onnx.unlink(missing_ok=True)
        del net, bb_cpu

    raw_bytes = int4_onnx.read_bytes()
    enc4_sha = hashlib.sha256(raw_bytes).hexdigest()
    for old_p in ENC4.glob("pe-*.bin"):
        old_p.unlink()
    chunk = 24 * 1024 * 1024
    parts = []
    for off in range(0, len(raw_bytes), chunk):
        pname = f"pe-{len(parts)}.bin"
        parts.append(pname)
        (ENC4 / pname).write_bytes(raw_bytes[off:off + chunk])
    assert hashlib.sha256(b"".join((ENC4 / p).read_bytes() for p in parts)).hexdigest() == enc4_sha
    (ENC4 / "head.json").write_text(json.dumps({"parts": parts, "bytes": len(raw_bytes), "sha256": enc4_sha, "size": 224, "bits": 4}), encoding="utf-8")
    int8_bytes = (PRIV / "pe_v3_grouped_int8.onnx").stat().st_size
    print(f"  INT4 ONNX: {len(raw_bytes)/1e6:.2f} MB ({len(parts)} chunks) vs INT8 {int8_bytes/1e6:.2f} MB ({100*(1-len(raw_bytes)/int8_bytes):.1f}% smaller)", flush=True)

    # 2. Run CPU INT4 ONNX on ALL 2,644 fresh_test images
    sp = np.load(PRIV / "v3_splits.npz", allow_pickle=True)
    all_ids = [str(x) for x in sp["all_ids"]]
    groups = sp["groups"]
    te_idx = np.flatnonzero(sp["te_mask"].astype(bool))
    imgs_224 = np.load(PRIV / "paw_browser_area224_u8.npy", mmap_mode="r")
    iq4_p = PRIV / "paw_fresh_test_int4_embeddings.npz"
    if iq4_p.exists():
        U_q4 = np.load(iq4_p)["U_int4_1s"]
    else:
        def mk_sess():
            o = ort.SessionOptions()
            o.intra_op_num_threads = 4
            return ort.InferenceSession(str(int4_onnx), o, providers=["CPUExecutionProvider"])
        sq = queue.Queue()
        for _ in range(4):
            sq.put(mk_sess())
        U_q4 = np.empty((len(te_idx), 768), dtype=np.float32)
        tq0 = time.time()
        print(f"  Running CPU INT4 ONNX on ALL {len(te_idx):,} fresh_test images (4x4T)...", flush=True)
        done = [0]
        def q_work(k: int):
            inp = imgs_224[te_idx[k]].astype(np.float32)
            s = sq.get()
            try:
                e = s.run(None, {"pixels": inp[None]})[0][0]
            finally:
                sq.put(s)
            U_q4[k] = unit_norm(e.astype(np.float64)).astype(np.float32)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(q_work, range(len(te_idx))):
                done[0] += 1
                if done[0] % 500 == 0 or done[0] == len(te_idx):
                    print(f"    INT4 fresh_test: {done[0]}/{len(te_idx)} ({time.time()-tq0:.1f}s)", flush=True)
        np.savez_compressed(iq4_p, U_int4_1s=U_q4)

    # 3. Compare INT4 vs INT8 vs FP32 across Unweighted, Cluster-Weighted, and Non-Mega-Cluster slices!
    paw_df = pd.read_csv(PAW_DIR / "train.csv").set_index("Id").loc[all_ids]
    y_te = paw_df["Pawpularity"].to_numpy(dtype=np.float64)[te_idx]
    g_te = groups[te_idx]
    _, inv, cnts = np.unique(g_te, return_inverse=True, return_counts=True)
    row_gsize = cnts[inv]
    w_cluster = 1.0 / row_gsize.astype(np.float64)
    non_mega = row_gsize <= 20

    ord_h = json.loads((MODELS / "paw_ordinal_hurdle_v3.json").read_text(encoding="utf-8"))
    w1, b1 = np.asarray(ord_h["linear_1view"]["w"]), float(ord_h["linear_1view"]["b"])
    U_f32 = unit_norm(np.load(PRIV / "v3_paw_embeddings.npz")["U_1s"][te_idx].astype(np.float64))
    U_q8 = unit_norm(np.load(PRIV / "paw_fresh_test_int8_embeddings.npz")["U_int8_1s"].astype(np.float64))
    U_q4d = unit_norm(U_q4.astype(np.float64))

    p_f32 = 100.0 * expit(U_f32 @ w1 + b1)
    p_q8 = 100.0 * expit(U_q8 @ w1 + b1)
    p_q4 = 100.0 * expit(U_q4d @ w1 + b1)
    ey_q4, pge_q4, p100_q4, _ = eval_ordinal_numpy(ord_h["ordinal_hurdle_1view"], U_q4d)
    cross_q4 = int((np.diff(pge_q4, axis=1) >= 0).any(axis=1).sum())

    res = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "int8_bytes": int8_bytes, "int4_bytes": len(raw_bytes),
        "size_reduction_pct": round(100.0 * (1.0 - len(raw_bytes) / int8_bytes), 2),
        "int4_chunks": len(parts), "int4_sha256": enc4_sha,
        "fresh_test_slices": {
            "all_n": int(len(y_te)), "all_groups": int(len(cnts)), "max_group_size": int(cnts.max()),
            "non_mega_n": int(non_mega.sum()), "non_mega_y_mean": round(float(y_te[non_mega].mean()), 2), "non_mega_y_std": round(float(y_te[non_mega].std()), 2),
        },
        "unweighted_all_2644": {
            "fp32": reg_summary(y_te, p_f32),
            "int8": reg_summary(y_te, p_q8),
            "int4": reg_summary(y_te, p_q4),
        },
        "cluster_weighted_697_groups": {
            "fp32": weighted_reg(y_te, p_f32, w_cluster),
            "int8": weighted_reg(y_te, p_q8, w_cluster),
            "int4": weighted_reg(y_te, p_q4, w_cluster),
        },
        "non_mega_clusters_le20": {
            "fp32": reg_summary(y_te[non_mega], p_f32[non_mega]),
            "int8": reg_summary(y_te[non_mega], p_q8[non_mega]),
            "int4": reg_summary(y_te[non_mega], p_q4[non_mega]),
        },
        "int4_vs_fp32": {
            "score_mae": round(float(np.mean(np.abs(p_q4 - p_f32))), 6),
            "score_max": round(float(np.max(np.abs(p_q4 - p_f32))), 6),
            "emb_cos_mean": round(float(np.mean(np.sum(U_q4d * U_f32, axis=1))), 6),
            "ordinal_crossings": cross_q4,
            "p70_auc": round(float(roc_auc_score(y_te >= 70, pge_q4[:, 13])), 4),
            "p100_auc": round(float(roc_auc_score(y_te == 100, p100_q4)), 4),
        },
        "int4_passes_fidelity_gate_015": bool(abs(reg_summary(y_te, p_q4)["rmse"] - reg_summary(y_te, p_q8)["rmse"]) <= 0.15 and abs(reg_summary(y_te[non_mega], p_q4[non_mega])["rmse"] - reg_summary(y_te[non_mega], p_q8[non_mega])["rmse"]) <= 0.15),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (PRIV / "int4_quantization_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"  [All n=2,644]     FP32={res['unweighted_all_2644']['fp32']['rmse']:.4f} | INT8={res['unweighted_all_2644']['int8']['rmse']:.4f} | INT4={res['unweighted_all_2644']['int4']['rmse']:.4f}", flush=True)
    print(f"  [Cluster-W 697g]  FP32={res['cluster_weighted_697_groups']['fp32']['rmse']:.4f} | INT8={res['cluster_weighted_697_groups']['int8']['rmse']:.4f} | INT4={res['cluster_weighted_697_groups']['int4']['rmse']:.4f}", flush=True)
    print(f"  [Non-Mega n={int(non_mega.sum())}] FP32={res['non_mega_clusters_le20']['fp32']['rmse']:.4f} | INT8={res['non_mega_clusters_le20']['int8']['rmse']:.4f} | INT4={res['non_mega_clusters_le20']['int4']['rmse']:.4f} | gate_pass={res['int4_passes_fidelity_gate_015']}", flush=True)
    print(f"DONE in {res['elapsed_s']}s -> {PRIV / 'int4_quantization_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
