#!/usr/bin/env python3
"""Freeze Zipformer encoder inputs to a static T for OpenVINO EP.

Zipformer int8 encoder fails ORT OpenVINO EP compile because intermediate
``/encoder/Slice_output_0`` becomes a dynamic-rank Parameter. Freezing
``x`` to ``[1, T, 80]`` and ``x_lens`` to ``[1]`` lets OpenVINO infer
ranks (verified via ``ov.convert_model`` → CPU/GPU COMPILE_OK).

The output ONNX is written next to the source encoder (gitignored).
OfflineRecognizer must feed exactly ``T`` feature frames — pad/trim PCM
so fbank length matches (≈ ``T * 10 ms`` with sherpa defaults).

Usage (C:\\py311\\python.exe)::

    python scripts/windows/make_zipformer_encoder_static.py
    python scripts/windows/make_zipformer_encoder_static.py --t 3000 --verify-ov
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _set_input_shape(tensor, dims: list[int]) -> None:
    """Overwrite tensor type dims with concrete integers."""
    from onnx import TensorProto
    from onnx.helper import make_tensor_type_proto, make_value_info

    tt = make_tensor_type_proto(TensorProto.FLOAT, dims)
    # Preserve name / doc; replace type in-place via Clear+CopyFrom.
    name = tensor.name
    tensor.CopyFrom(make_value_info(name, tt))


def freeze_encoder(
    src: Path,
    dst: Path,
    *,
    batch: int = 1,
    time_steps: int = 3000,
    feat_dim: int = 80,
) -> Path:
    """Write a copy of ``src`` with static ``x`` / ``x_lens`` shapes."""
    import onnx

    model = onnx.load(str(src), load_external_data=True)
    for inp in model.graph.input:
        if inp.name == "x":
            _set_input_shape(inp, [batch, time_steps, feat_dim])
        elif inp.name == "x_lens":
            # Lengths are int64 in the Zipformer export.
            from onnx import TensorProto
            from onnx.helper import make_tensor_type_proto, make_value_info

            tt = make_tensor_type_proto(TensorProto.INT64, [batch])
            inp.CopyFrom(make_value_info(inp.name, tt))
    # Clear EXTERNAL flags if load pulled bytes into memory (ORT 1.24 is
    # strict about HasExternalDataInMemory).
    for init in model.graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            init.data_location = onnx.TensorProto.DEFAULT
            del init.external_data[:]
    # Skip full shape_inference on 150MB QDQ graphs — it is slow and can
    # leave tensors in a state ORT rejects. OV EP re-infers from fixed inputs.
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    onnx.save_model(model, str(dst), save_as_external_data=False)
    return dst


def verify_openvino_compile(onnx_path: Path, devices: list[str]) -> dict:
    """``ov.convert_model`` + ``compile_model`` smoke (pip openvino only)."""
    # Isolate from NuGet OV EP: this path uses pip OpenVINO 2026.x Core API.
    root = _repo_root()
    sys.path.insert(0, str(root / "python"))
    try:
        from sherpa_embed_asr.openvino_win import ensure_openvino_runtime

        ensure_openvino_runtime()
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"openvino_win:{exc}"}

    import openvino as ov

    t0 = time.perf_counter()
    model = ov.convert_model(
        str(onnx_path),
        input=[("x", [1, 3000, 80]), ("x_lens", [1])],
    )
    convert_s = time.perf_counter() - t0
    core = ov.Core()
    results: dict = {"ok": True, "convert_s": convert_s, "devices": {}}
    for dev in devices:
        t1 = time.perf_counter()
        try:
            core.compile_model(model, dev)
            results["devices"][dev] = {
                "status": "COMPILE_OK",
                "seconds": time.perf_counter() - t1,
            }
        except Exception as exc:  # noqa: BLE001
            results["devices"][dev] = {
                "status": "COMPILE_FAIL",
                "error": f"{type(exc).__name__}:{exc}",
                "seconds": time.perf_counter() - t1,
            }
            results["ok"] = False
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=_repo_root(),
        help="Repo root",
    )
    parser.add_argument("--t", type=int, default=3000, help="Static T frames")
    parser.add_argument(
        "--src",
        type=Path,
        default=None,
        help="Source encoder ONNX (default: int8 under models/)",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=None,
        help="Output path (default: *.int8.staticT{T}.onnx)",
    )
    parser.add_argument(
        "--simplify",
        action="store_true",
        help="Run onnxsim with fixed input shapes (optional; still may "
        "leave Concat_* with empty rank for ORT OV EP)",
    )
    parser.add_argument(
        "--verify-ov",
        action="store_true",
        help="Also ov.convert_model + compile on CPU (and GPU if present)",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    model_dir = root / "models" / (
        "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
    )
    src = args.src or (model_dir / "encoder-epoch-99-avg-1.int8.onnx")
    src = src if src.is_absolute() else (root / src)
    if not src.is_file():
        print(f"ERROR missing encoder: {src}", file=sys.stderr)
        return 2
    dst = args.dst or (
        model_dir / f"encoder-epoch-99-avg-1.int8.staticT{args.t}.onnx"
    )
    dst = dst if dst.is_absolute() else (root / dst)

    print(f"freeze {src}")
    print(f"  -> {dst}  (x=[1,{args.t},80], x_lens=[1])")
    t0 = time.perf_counter()
    freeze_encoder(src, dst, time_steps=args.t)
    print(f"wrote {dst.stat().st_size} bytes in {time.perf_counter()-t0:.1f}s")

    if args.simplify:
        try:
            from onnxsim import simplify
            import onnx
        except ImportError:
            print("ERROR: pip install onnxsim", file=sys.stderr)
            return 2
        print("onnxsim…", flush=True)
        model = onnx.load(str(dst), load_external_data=True)
        model, ok = simplify(
            model,
            overwrite_input_shapes={
                "x": [1, args.t, 80],
                "x_lens": [1],
            },
            dynamic_input_shape=False,
        )
        print(f"onnxsim ok={ok}")
        if dst.exists():
            dst.unlink()
        onnx.save_model(model, str(dst), save_as_external_data=False)

    if args.verify_ov:
        devices = ["CPU"]
        # GPU compile is slow (~minutes); optional via env.
        import os

        if os.environ.get("PHASE6_VERIFY_GPU", "").strip() == "1":
            devices.append("GPU")
        print("verify_openvino_compile", devices, "…")
        result = verify_openvino_compile(dst, devices)
        print(result)
        return 0 if result.get("ok") else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
