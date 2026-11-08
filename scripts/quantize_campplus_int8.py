#!/usr/bin/env python3
"""Dynamic INT8 quantize of the CAM++ speaker embedding ONNX (Phase 21 P4/R5).

Opt-in only: point ``diarization.embedding_model`` at the output file.
Product default stays the fp32 CAM++ used by sherpa-onnx.

Usage:
  python scripts/quantize_campplus_int8.py \\
    --model models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx \\
    --out models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.int8.onnx \\
    --check
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--check",
        action="store_true",
        help="Compare fp32 vs int8 embeddings on random fbank frames",
    )
    return p.parse_args()


def quantize(model: Path, out: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out.parent.mkdir(parents=True, exist_ok=True)
    # QInt8 (signed) keeps speaker cosine higher than QUInt8 on CAM++.
    # Full-graph dynamic quant shrinks ~28 MB → ~8.6 MB; MatMul-only does not.
    quantize_dynamic(
        model_input=str(model),
        model_output=str(out),
        weight_type=QuantType.QInt8,
    )


def check_parity(fp32: Path, int8: Path) -> None:
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    frames = rng.standard_normal((1, 200, 80), dtype=np.float32)
    a = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    ea = a.run(None, {"x": frames})[0][0]
    eb = b.run(None, {"x": frames})[0][0]
    ea = ea / (np.linalg.norm(ea) + 1e-12)
    eb = eb / (np.linalg.norm(eb) + 1e-12)
    cos = float(np.dot(ea, eb))
    print(f"cos(fp32,int8)={cos:.6f} dim={ea.shape}")
    # Dynamic weight quant drifts embeddings; opt-in needs DER retune.
    if cos < 0.88:
        raise SystemExit(f"INT8 parity too low: {cos}")


def main() -> None:
    args = _parse()
    if not args.model.is_file():
        raise SystemExit(f"missing model: {args.model}")
    quantize(args.model, args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    if args.check:
        check_parity(args.model, args.out)
        print("parity ok")


if __name__ == "__main__":
    main()
