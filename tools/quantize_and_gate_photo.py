"""Test FP16 weight-storage and dynamic INT8 quantization of the improve4 MobileNetV3-Large ONNX.

Does NOT modify app/models/ or any canonical run directory. Writes candidate ONNX files and a JSON
parity report to data/review/improve4_quant/ so promotion decisions are strictly evidence-backed.
"""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "data" / "review" / "improve4" / "models"
OUT_DIR = ROOT / "data" / "review" / "improve4_quant"
sys.path.insert(0, str(ROOT / "tests"))
from browser_reference import make_photos, shared_features  # noqa: E402


def convert_weights_to_fp16_storage(src_path: Path, dst_path: Path) -> None:
    """Store large FP32 initializers as FP16 inside the ONNX graph, casting back to FP32 at use.

    Keeps all operators and I/O tensors in FP32 so ONNX Runtime Web WASM runs standard FP32 kernels
    with minimal numerical drift and zero I/O tensor changes in app/src/photo.js.
    """
    model = onnx.load(str(src_path))
    graph = model.graph
    cast_nodes = []
    new_inits = []
    converted = 0
    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        if init.data_type == TensorProto.FLOAT and arr.size >= 64:
            fp16 = arr.astype(np.float16)
            if np.isfinite(fp16).all():
                f16_name = f"{init.name}__fp16"
                new_inits.append(numpy_helper.from_array(fp16, name=f16_name))
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[f16_name],
                        outputs=[init.name],
                        to=TensorProto.FLOAT,
                        name=f"deq__{init.name}",
                    )
                )
                converted += 1
                continue
        new_inits.append(init)

    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    existing_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes + existing_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(dst_path))
    print(f"FP16-storage converted {converted} initializers -> {dst_path.stat().st_size:,} bytes")


def convert_dynamic_int8(src_path: Path, dst_path: Path) -> bool:
    """Test ONNX Runtime dynamic INT8 weight quantization (Conv/MatMul/Gemm)."""
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(src_path), str(dst_path), weight_type=QuantType.QUInt8)
        print(f"Dynamic INT8 -> {dst_path.stat().st_size:,} bytes")
        return True
    except Exception as exc:
        print(f"Dynamic INT8 failed: {exc}")
        return False


def evaluate_parity(onnx_path: Path, ref_logits: dict, photos: dict, ns: dict, meta: dict) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    sigmoid = lambda v: 1.0 / (1.0 + np.exp(-v))
    max_score_gap = 0.0
    max_shift_gap = 0.0
    max_dist_rel_gap = 0.0
    tip_mismatches = []
    head = meta.get("risk_head")
    oor = meta.get("out_of_range")

    for name, path in photos.items():
        rgb = ns["load_rgb"](path)
        pixels = ns["photo_input"](rgb)[None].astype("float32")
        logits = sess.run(None, {"pixels": pixels})[0][0]
        base = ref_logits[name]

        s_ref = float(np.clip(sigmoid(base[0]) * 100, 1, 100))
        s_new = float(np.clip(sigmoid(logits[0]) * 100, 1, 100))
        max_score_gap = max(max_score_gap, abs(s_new - s_ref))

        if head:
            r_ref = float(np.clip(float(base[head["index"]]) - head["centre"], head["low"], head["high"]))
            r_new = float(np.clip(float(logits[head["index"]]) - head["centre"], head["low"], head["high"]))
            max_shift_gap = max(max_shift_gap, abs(r_new - r_ref))

        if oor:
            d_ref = float(base[oor["index"]])
            d_new = float(logits[oor["index"]])
            max_dist_rel_gap = max(max_dist_rel_gap, abs(d_new - d_ref) / max(1.0, abs(d_ref)))

        lap = ns["lap_center50"](rgb)

        def tips_for(lg):
            out = [
                t["label"]
                for t in meta["tips"]
                if (sigmoid(lg[t["index"]]) if t["bad"] == 1 else 1 - sigmoid(lg[t["index"]])) >= t["threshold"]
            ]
            if cal := meta.get("blur_calibrator"):
                z = cal["intercept"] + cal["coef_logit"] * float(lg[cal["index"]]) + cal["coef_lap"] * lap
                if sigmoid(z) >= cal["threshold"]:
                    out.append("Blur")
            return out

        t_ref = tips_for(base)
        t_new = tips_for(logits)
        if t_ref != t_new:
            tip_mismatches.append({"photo": name, "ref": t_ref, "new": t_new})

    raw = onnx_path.stat().st_size
    gz = len(gzip.compress(onnx_path.read_bytes(), compresslevel=9, mtime=0))
    return {
        "bytes": raw,
        "gzip_9_bytes": gz,
        "max_score_gap": max_score_gap,
        "max_risk_shift_gap": max_shift_gap,
        "max_distance_rel_gap": max_dist_rel_gap,
        "tip_mismatches": tip_mismatches,
        "passes_size_gate_6_5mb": raw <= 6_500_000,
        "passes_offline_parity_gate": (
            max_score_gap <= 0.10 and max_shift_gap < 0.02 and len(tip_mismatches) == 0
        ),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_photos = OUT_DIR / "tmp_synth"
    tmp_photos.mkdir(exist_ok=True)
    src_onnx = SRC_DIR / "photo_model.onnx"
    meta = json.loads((SRC_DIR / "photo_model.json").read_text(encoding="utf-8"))
    ns = shared_features()

    photos = {name: tmp_photos / name for name in make_photos(tmp_photos)}
    photos["demo-dog.png"] = ROOT / "submission" / "media" / "max-render.png"
    data = ROOT / "data" / "petfinder-pawpularity-score"
    frame = pd.read_csv(data / "train.csv")
    sample = pd.concat([frame.loc[frame.Blur == v].sample(n, random_state=42) for v, n in [(1, 10), (0, 20)]])
    photos.update({f"local-{i:02d}": data / "train" / f"{pid}.jpg" for i, pid in enumerate(sample.Id)})

    ref_sess = ort.InferenceSession(str(src_onnx), providers=["CPUExecutionProvider"])
    ref_logits = {}
    for name, path in photos.items():
        pixels = ns["photo_input"](ns["load_rgb"](path))[None].astype("float32")
        ref_logits[name] = ref_sess.run(None, {"pixels": pixels})[0][0]

    report = {
        "fp32_bytes": src_onnx.stat().st_size,
        "fp32_gzip_9_bytes": len(gzip.compress(src_onnx.read_bytes(), compresslevel=9, mtime=0)),
        "photos_tested": len(photos),
        "candidates": {},
    }

    fp16_path = OUT_DIR / "photo_model_fp16storage.onnx"
    convert_weights_to_fp16_storage(src_onnx, fp16_path)
    report["candidates"]["fp16_storage"] = evaluate_parity(fp16_path, ref_logits, photos, ns, meta)

    int8_path = OUT_DIR / "photo_model_int8.onnx"
    if convert_dynamic_int8(src_onnx, int8_path):
        report["candidates"]["dynamic_int8"] = evaluate_parity(int8_path, ref_logits, photos, ns, meta)

    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
