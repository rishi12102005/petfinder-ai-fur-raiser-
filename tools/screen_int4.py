"""Offline 4-bit challenger. Never writes production weights or 8-bit caches."""
import argparse
import hashlib
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / 'data/review/encoders'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Quantize and score all development photos')
    args = parser.parse_args()
    full = BASE / 'pe_full.onnx'
    if not full.is_file():
        raise FileNotFoundError(full)
    print('Source bytes', full.stat().st_size)
    if not args.execute:
        return
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    from export_encoder import halve_floats
    from gate_encoder import main as evaluate

    directory = BASE / 'int4_block128' / digest(full)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / 'candidate.onnx'
    if not target.exists():
        quant = MatMulNBitsQuantizer(onnx.load(full), bits=4, block_size=128,
                                    is_symmetric=True, accuracy_level=1)
        quant.process()
        model = quant.model.model
        if not any(n.op_type == 'MatMulNBits' for n in model.graph.node):
            raise ValueError('No quantized matrix operations')
        halve_floats(model)
        onnx.checker.check_model(model)
        temporary = directory / 'pending.onnx'
        onnx.save(model, temporary)
        temporary.replace(target)
        del model, quant
    print('Candidate bytes', target.stat().st_size, flush=True)
    cache = directory / digest(target)
    cache.mkdir(exist_ok=True)
    evaluate(target, cache)


if __name__ == '__main__':
    main()
