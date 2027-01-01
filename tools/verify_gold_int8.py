"""Evaluate the archived quantized graph and exported Pawpularity head on cached RGB inputs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.special import expit
from scipy.stats import spearmanr


def main(all4=False):
    review = Path(__file__).resolve().parents[1] / "data/review"
    model = review / "best_model_2026-12-29_gold_apache2/browser_ready_models_apache2_98mb"
    if all4:
        model = review / "best_model_2026-12-29_all4_apache2/browser_ready_models_all4_apache2_98mb"
    config = json.loads((model / "photo_model.json").read_text(encoding="utf8"))
    enc = config["encoder"]
    sha = hashlib.sha256()
    for part in enc["parts"]:
        sha.update((model / "encoder" / part).read_bytes())
    graph = model / ("pe_unified_all4_int8.onnx" if all4 else "pe_unified_gold_int8.onnx")
    with graph.open("rb") as f:
        if sha.hexdigest() != enc["sha256"] or hashlib.file_digest(f, "sha256").hexdigest() != sha.hexdigest():
            raise ValueError("Encoder checksum mismatch")
    head = config["pecore_heads"]
    w, b = np.array(head["weights"][0]), head["biases"][0]
    gold = review / "paw_gold_push"
    with np.load(gold / "master_gold_paw_oofs.npz") as z:
        y, start = z["y_te"], len(z["y_cv"])
    cache = np.load(review / "unconstrained_upgrade/paw_pixels_224_rgb_u8.npy", mmap_mode="r")
    assert cache.shape == (start + len(y), 224, 224, 3)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
    pred = []
    for img in cache[start:]:
        vec = session.run(None, {"pixels": img[None].astype("f")})[0].reshape(-1)
        pred.append(100 * expit((vec / max(np.linalg.norm(vec), 1e-9)) @ w + b))
    error = np.array(pred) - y
    assert np.isfinite(error).all()
    report = dict(n=len(y), rmse=float(np.sqrt(np.mean(error**2))),
                  mae=float(np.mean(abs(error))), spearman=float(spearmanr(y, pred).statistic),
                  encoder_sha256=sha.hexdigest())
    dest = review / "all4_breakthrough" if all4 else gold
    np.savez_compressed(dest/"int8_replay.npz", y=y, prediction=pred)
    (dest / "int8_replay.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--all4", action="store_true")
    main(parser.parse_args().all4)
