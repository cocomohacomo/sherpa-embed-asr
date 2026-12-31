#!/usr/bin/env python3
"""pyannote community-1 segmentation in the shipped segmentation-3.0 graph.

community-1 (CC-BY-4.0) has segmentation-3.0's architecture with newer
weights. This writes them into a copy of the ONNX the engine loads, so names,
metadata and speed stay the same.

    python scripts/distill/swap_segmentation.py segmentation-community-1.onnx \\
        --out models/pyannote-segmentation-community-1/model.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "models" / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="community-1 segmentation exported to ONNX")
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper as nh

    base, src = onnx.load(str(a.base)), onnx.load(str(a.source))
    have = {i.name: nh.to_array(i) for i in src.graph.initializer}
    # the SincNet filters: parameters in the source, a constant in the base
    filt = "/sincnet/conv1d.0/Concat_2_output_0"
    if filt not in have:
        probe = onnx.load(str(a.source))
        probe.graph.output.append(onnx.helper.make_empty_tensor_value_info(filt))
        s = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
        have[filt] = s.run([filt], {s.get_inputs()[0].name: np.zeros((1, 1, 16000), np.float32)})[0]
    have.setdefault("ortshared_1_1_7_0_token_109", have["classifier.bias"])
    n = 0
    for t in base.graph.initializer:
        if not t.dims or t.data_type != onnx.TensorProto.FLOAT:
            continue
        new = have.get(t.name)
        if new is None and t.name.startswith("ortshared_"):
            continue  # a constant of the graph (epsilon, slope), not a weight
        if new is None or list(new.shape) != list(t.dims):
            raise SystemExit(f"no weights for {t.name} {list(t.dims)}")
        t.CopyFrom(nh.from_array(new.astype(np.float32), t.name))
        n += 1
    meta = {p.key: p for p in base.metadata_props}
    for k, v in (("url_1", "https://huggingface.co/pyannote/speaker-diarization-community-1"),
                 ("license", "CC-BY-4.0"), ("comment", "weights of pyannote community-1 segmentation")):
        if k in meta:
            meta[k].value = v
        else:
            base.metadata_props.add(key=k, value=v)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(base, str(a.out))

    x = 0.1 * np.random.default_rng(0).standard_normal((1, 1, 160000)).astype(np.float32)
    ys = []
    for p in (a.source, a.out, a.base):
        s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        ys.append(s.run(None, {s.get_inputs()[0].name: x})[0])
    err = float(np.abs(ys[0] - ys[1]).max())
    print(f"wrote {a.out} ({n} tensors); source vs written max|diff| {err:.2e}, "
          f"old vs written {float(np.abs(ys[2] - ys[1]).max()):.2f}")
    if err > 1e-3:
        raise SystemExit("the written model differs from the source")
    return 0


if __name__ == "__main__":
    sys.exit(main())
