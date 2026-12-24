#!/usr/bin/env python3
"""4-bit encoder (docs/DOWNSIZING.md §4): the best 4-bit method found for the
Zipformer encoder, and the 4-bit -> int8 expansion ("4-bit to store, int8 to run").

  python scripts/quantize_encoder_q4.py q4 out.onnx          # RTN asymmetric, block 128 (MatMulNBits)
  python scripts/quantize_encoder_q4.py q4-to-int8 in.onnx out.onnx

Needs the fp32 encoder (models/.../encoder-*.onnx, not int8), onnx and
onnxruntime (quantization tools). Not used by the package: on x86 the 4-bit
kernels decode 1.4x slower than int8 (ORT 1.28/1.29); to re-check on ARM.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from sherpa_embed_asr.install_root import ASR_MODEL_FILES, asr_model_dir  # noqa: E402

FP32 = asr_model_dir(REPO) / ASR_MODEL_FILES[0].replace(".int8.", ".")


def q4(dst: str, block: int = 128) -> None:
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    q = MatMulNBitsQuantizer(onnx.load(str(FP32)), block_size=block, is_symmetric=False, accuracy_level=4)
    q.process()
    q.model.save_model_to_file(dst, use_external_data_format=False)


def q4_to_int8(src: str, dst: str) -> None:
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
    from onnxruntime.quantization import QuantType, quantize_dynamic

    m = onnx.load(src)
    init = {i.name: i for i in m.graph.initializer}
    nodes, drop = [], set()
    for n in m.graph.node:
        if n.op_type != "MatMulNBits":
            nodes.append(n)
            continue
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        K, N, bs = a["K"], a["N"], a["block_size"]
        B = numpy_helper.to_array(init[n.input[1]])  # [N, blocks, bs/2], two 4-bit values a byte, low first
        S = numpy_helper.to_array(init[n.input[2]]).reshape(N, -1)
        nblk = B.shape[1]
        q = np.empty((N, nblk, bs), np.uint8)
        q[..., 0::2] = B & 0x0F
        q[..., 1::2] = B >> 4
        if len(n.input) > 3 and n.input[3]:
            Z = numpy_helper.to_array(init[n.input[3]]).reshape(N, -1)
            z = np.empty((N, Z.shape[1] * 2), np.uint8)
            z[:, 0::2] = Z & 0x0F
            z[:, 1::2] = Z >> 4
            z = z[:, :nblk].astype(np.float32)
        else:
            z = np.full((N, nblk), 8.0, np.float32)
        w = ((q.astype(np.float32) - z[..., None]) * S[..., None]).reshape(N, nblk * bs)[:, :K]
        name = n.input[1] + "_deq"
        m.graph.initializer.append(numpy_helper.from_array(w.T.copy(), name))
        nodes.append(helper.make_node("MatMul", [n.input[0], name], list(n.output), name=n.name.replace("_Q4", "")))
        drop.update(i for i in n.input[1:] if i)
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    keep = [i for i in m.graph.initializer if i.name not in drop]
    del m.graph.initializer[:]
    m.graph.initializer.extend(keep)
    fd, tmp = tempfile.mkstemp(suffix=".onnx", dir=str(Path(dst).parent))
    os.close(fd)
    try:
        onnx.save(m, tmp)
        quantize_dynamic(tmp, dst, op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8)
    finally:
        os.remove(tmp)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "q4":
        q4(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "q4-to-int8":
        q4_to_int8(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
