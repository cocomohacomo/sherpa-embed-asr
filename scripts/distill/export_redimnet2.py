#!/usr/bin/env python3
"""ReDimNet2 (PalabraAI, MIT) checkpoint -> ONNX: waveform in, embedding out.

For measuring the small sizes as student candidates (scripts/distill/evaluate.py
feeds a rank-2 input the waveform). Needs torch and torchaudio.

    python scripts/distill/export_redimnet2.py b2 --out .cache/distill/redimnet2_b2.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("size", choices=[f"b{i}" for i in range(7)])
    ap.add_argument("--dataset", default="vox2")
    ap.add_argument("--train-type", default="lm")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import onnxruntime as ort
    import torch

    m = torch.hub.load("PalabraAI/redimnet2", "redimnet2", model_name=a.size, train_type=a.train_type,
                       dataset=a.dataset, pretrained=True, trust_repo=True).eval()
    print(f"{a.size}: {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M parameters")
    x = torch.randn(1, 32000) * 0.05
    torch.onnx.export(m, (x,), str(a.out), input_names=["pcm"], output_names=["embedding"], opset_version=17,
                      dynamic_axes={"pcm": {1: "samples"}}, dynamo=False)
    s = ort.InferenceSession(str(a.out), providers=["CPUExecutionProvider"])
    worst = 1.0
    for n in (16000, 24000, 56000):  # lengths other than the traced one
        y = torch.randn(1, n) * 0.05
        with torch.no_grad():
            t = m(y).numpy().ravel()
        o = s.run(None, {"pcm": y.numpy()})[0].ravel()
        worst = min(worst, float(t @ o / np.linalg.norm(t) / np.linalg.norm(o)))
    print(f"torch vs onnx: worst cos {worst:.6f}")
    return 0 if worst > 0.9999 else 1


if __name__ == "__main__":
    sys.exit(main())
