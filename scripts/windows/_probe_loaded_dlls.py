#!/usr/bin/env python3
"""Probe ORT/OV/sherpa/VC++ DLL sources after CPU bench bootstrap.

Usage (from repo root):
  python scripts/windows/_probe_loaded_dlls.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_ROOT / "python"), str(_ROOT), str(_ROOT / "benchmark")]
os.environ.setdefault("SHERPA_EMBED_ASR_ROOT", str(_ROOT))
os.environ.pop("SHERPA_ONNX_OPENVINO", None)


def _path_hits(name: str, limit: int = 5) -> list[str]:
    hits: list[str] = []
    for part in os.environ.get("PATH", "").split(os.pathsep):
        cand = Path(part) / name
        if cand.is_file():
            hits.append(str(cand.resolve()))
            if len(hits) >= limit:
                break
    return hits


def main() -> int:
    from sherpa_embed_asr.dll_guard import (
        audit_loaded_natives,
        ensure_native_isolation,
    )
    from sherpa_embed_asr.openvino_win import ensure_openvino_runtime
    from sherpa_embed_asr.sherpa_openvino import ensure_sherpa_openvino

    iso = ensure_native_isolation()
    print("isolation", iso)
    print("boot", ensure_openvino_runtime().get("detail"))
    print("sherpa_ov", ensure_sherpa_openvino())

    import sherpa_onnx

    md = _ROOT / "models" / "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
    sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(md / "encoder-epoch-99-avg-1.int8.onnx"),
        decoder=str(md / "decoder-epoch-99-avg-1.onnx"),
        joiner=str(md / "joiner-epoch-99-avg-1.int8.onnx"),
        tokens=str(md / "tokens.txt"),
        num_threads=2,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
        provider="cpu",
    )
    print("recognizer ok")

    audit = audit_loaded_natives()
    print("--- interesting modules ---")
    for path in sorted(audit.get("interesting") or [], key=str.lower):
        print(path)
    print("onnxruntime_paths", audit.get("onnxruntime_paths"))
    print("openvino_paths", audit.get("openvino_paths"))
    print("providers_openvino", audit.get("providers_openvino"))

    print("--- PATH search hits ---")
    for name in (
        "onnxruntime.dll",
        "onnxruntime_providers_openvino.dll",
        "openvino.dll",
        "msvcp140.dll",
    ):
        print(name, _path_hits(name))

    print("--- packages ---")
    try:
        import onnxruntime as ort

        print("pip onnxruntime", ort.__version__, ort.__file__)
    except Exception as exc:  # noqa: BLE001
        print("pip onnxruntime", type(exc).__name__, exc)
    try:
        import openvino as ov

        print("pip openvino", ov.__version__, ov.__file__)
    except Exception as exc:  # noqa: BLE001
        print("pip openvino", type(exc).__name__, exc)
    lib = Path(sherpa_onnx.__file__).resolve().parent / "lib"
    print("sherpa", sherpa_onnx.__file__)
    print("sherpa_lib_ort", lib / "onnxruntime.dll")
    print(
        "sherpa_lib_ov_ep",
        (lib / "onnxruntime_providers_openvino.dll").exists(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
