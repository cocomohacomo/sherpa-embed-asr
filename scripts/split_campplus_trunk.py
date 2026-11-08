#!/usr/bin/env python3
"""Split CAM++ ONNX at stats-pooling for a future shared-trunk path (P2).

Product embedding still goes through sherpa-onnx SpeakerEmbeddingExtractor.
This script only prepares ``campplus_trunk.onnx`` (fbank frames → frame
features) and ``campplus_head.onnx`` (stats pool + dense → 192-d). Wire-up
needs a Kaldi-compatible fbank frontend in-process (OED plan B/E1) and is
intentionally not enabled in the C++ engine yet.

Usage:
  python scripts/split_campplus_trunk.py \\
    --model models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx \\
    --out-dir models/campplus_split
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import shape_inference
from onnx.utils import Extractor


TRUNK_OUT = "/xvector/out_nonlinear/relu/Relu_output_0"


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--check", action="store_true", help="ORT parity on random frames")
    return p.parse_args()


def split(model_path: Path, out_dir: Path) -> tuple[Path, Path]:
    model = onnx.load(str(model_path))
    # Extractor requires value_info for intermediate tensors.
    model = shape_inference.infer_shapes(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    trunk_path = out_dir / "campplus_trunk.onnx"
    head_path = out_dir / "campplus_head.onnx"

    ex = Extractor(model)
    trunk = ex.extract_model(["x"], [TRUNK_OUT])
    head = ex.extract_model([TRUNK_OUT], ["embedding"])
    onnx.save(trunk, str(trunk_path))
    onnx.save(head, str(head_path))
    return trunk_path, head_path


def check_parity(full: Path, trunk: Path, head: Path) -> None:
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    frames = rng.standard_normal((1, 200, 80), dtype=np.float32)
    full_s = ort.InferenceSession(str(full), providers=["CPUExecutionProvider"])
    trunk_s = ort.InferenceSession(str(trunk), providers=["CPUExecutionProvider"])
    head_s = ort.InferenceSession(str(head), providers=["CPUExecutionProvider"])
    emb_full = full_s.run(None, {"x": frames})[0]
    feat = trunk_s.run(None, {"x": frames})[0]
    in_name = head_s.get_inputs()[0].name
    emb_split = head_s.run(None, {in_name: feat})[0]
    err = float(np.max(np.abs(emb_full - emb_split)))
    print(f"max|full-split|={err:.3e} dim={emb_full.shape}")
    if err > 1e-4:
        raise SystemExit(f"parity failed: {err}")


def main() -> None:
    args = _parse()
    trunk, head = split(args.model, args.out_dir)
    print(f"wrote {trunk}")
    print(f"wrote {head}")
    if args.check:
        check_parity(args.model, trunk, head)
        print("parity ok")


if __name__ == "__main__":
    main()
