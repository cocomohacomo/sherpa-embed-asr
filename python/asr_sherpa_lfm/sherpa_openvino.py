"""Activate a locally rebuilt sherpa-onnx + OpenVINO ORT (Windows).

pip wheels ship CPU-only ``onnxruntime.dll``. After
``scripts/windows/build_sherpa_openvino.ps1`` succeeds, ``ready.json`` marks
the OpenVINO-enabled native tree. Call :func:`ensure_sherpa_openvino` **before**
importing / constructing sherpa sessions so provider DLLs resolve.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

_LAST: dict[str, Any] = {}


def _repo_root() -> Path:
    env = os.environ.get("ASR_SHERPA_LFM_ROOT") or os.environ.get(
        "WDS_INSTALL_ROOT"
    )
    if env:
        return Path(env).resolve()
    # python/asr_sherpa_lfm/this → repo root
    return Path(__file__).resolve().parents[2]


def ready_path(root: Optional[Path] = None) -> Path:
    """Path to ``third_party/sherpa_openvino/ready.json``."""
    return (root or _repo_root()) / "third_party" / "sherpa_openvino" / "ready.json"


def is_sherpa_openvino_ready(root: Optional[Path] = None) -> bool:
    """True when the rebuild marker exists."""
    return ready_path(root).is_file()


def ensure_sherpa_openvino(
    root: Optional[Path] = None,
    *,
    force_env: bool = True,
) -> dict[str, Any]:
    """Prepend OpenVINO ORT native libs to the DLL search path.

    Returns a status dict (also stored in module ``_LAST``).
    """
    global _LAST
    root = (root or _repo_root()).resolve()
    marker = ready_path(root)
    result: dict[str, Any] = {
        "ok": False,
        "ready": False,
        "root": str(root),
        "marker": str(marker),
        "ort_lib_dir": None,
        "SHERPA_ONNX_OPENVINO": os.environ.get("SHERPA_ONNX_OPENVINO"),
    }
    if not marker.is_file():
        result["error"] = "ready.json missing — run build_sherpa_openvino.ps1"
        _LAST = result
        return result

    try:
        meta = json.loads(marker.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"ready.json read failed: {exc}"
        _LAST = result
        return result

    ort_lib = Path(str(meta.get("ort_lib_dir") or ""))
    if not ort_lib.is_dir():
        ort_lib = root / "third_party" / "onnxruntime-openvino-win-x64" / "lib"
    result["ort_lib_dir"] = str(ort_lib)
    result["ready"] = True
    result["meta"] = {
        k: meta.get(k)
        for k in ("nuget_version", "sherpa_tag", "wheel")
        if k in meta
    }

    if ort_lib.is_dir():
        lib = str(ort_lib)
        path = os.environ.get("PATH", "")
        if lib.lower() not in path.lower():
            os.environ["PATH"] = lib + os.pathsep + path
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(lib)
            except OSError:
                pass

    if force_env:
        os.environ["SHERPA_ONNX_OPENVINO"] = "1"
        result["SHERPA_ONNX_OPENVINO"] = "1"

    install = meta.get("install_dir")
    if install and Path(str(install)).is_dir():
        os.environ.setdefault("SHERPA_ONNX_ROOT", str(install))

    result["ok"] = True
    _LAST = result
    return result


def last_ensure_result() -> dict[str, Any]:
    """Return the last :func:`ensure_sherpa_openvino` result."""
    return dict(_LAST)
