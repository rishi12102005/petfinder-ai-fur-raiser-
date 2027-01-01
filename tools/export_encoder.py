"""Export PE-Core-B16-224 (Apache-2.0, Meta; timm/PE-Core-B-16) as the browser file.

Changes to the published weights: image side only, converted to ONNX, matrix weights stored in 8 bits and the
other large weights in 16 bits. Input is the app's photo_input (NHWC pixels 0-255); output is one vector.

Usage: python tools/export_encoder.py   writes data/review/encoders/pe.onnx
"""
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

from screen_encoders import HALF, OUT, encoder

TARGET = OUT / 'pe.onnx'


class Browser(torch.nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor(mean))
        self.register_buffer('std', torch.tensor(std))

    def forward(self, pixels):
        return self.model(((pixels / 255 - self.mean) / self.std).permute(0, 3, 1, 2))


def halve_floats(model):
    """Store large float32 weights as float16 and cast them back inside the graph."""
    graph, casts = model.graph, []
    for i, init in enumerate(list(graph.initializer)):
        if init.data_type != TensorProto.FLOAT or np.prod(init.dims) < 1000:
            continue
        small = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + '_half')
        casts.append(helper.make_node('Cast', [small.name], [init.name], to=TensorProto.FLOAT))
        graph.initializer[i].CopyFrom(small)
    nodes = casts + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)


def main():
    torch.manual_seed(0)
    model, mean, std = encoder('pe')
    full = OUT / 'pe_full.onnx'
    torch.onnx.export(Browser(model.eval(), mean, std).eval(), torch.zeros(1, 224, 224, 3), full,
                      input_names=['pixels'], output_names=['feat'], dynamo=False, opset_version=17)
    quantizer = MatMulNBitsQuantizer(onnx.load(full), bits=8, block_size=128, is_symmetric=True, accuracy_level=1)  # float arithmetic, so browser and Python agree
    quantizer.process()
    small = quantizer.model.model
    halve_floats(small)
    onnx.save(small, TARGET)
    print('MB', os.path.getsize(TARGET) / 1e6)


if __name__ == '__main__':
    assert HALF == ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    main()
