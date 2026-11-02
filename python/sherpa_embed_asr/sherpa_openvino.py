"""Opt-in activation for sherpa-onnx + OpenVINO ORT (Windows).

pip wheels ship CPU-only ``onnxruntime.dll``. After
``scripts/windows/build_sherpa_openvino.ps1``, native OV libs live under
``third_party/onnxruntime-openvino-win-x64/lib`` and ``ready.json`` marks
the rebuild.

**Default is CPU.** Set ``SHERPA_ONNX_OPENVINO=1`` (and optionally call
``third_party/sherpa_openvino/env.bat``) before starting the process.
Do **not** inject OV provider DLLs into ``site-packages/sherpa_onnx/lib``
while also preloading pip ``openvino`` (ABI mismatch → entry-point dialog).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

_LAST: dict[str, Any] = {}


def _repo_root() -> Path:
    env = os.environ.get("SHERPA_EMBED_ASR_ROOT") or os.environ.get(
        "WDS_INSTALL_ROOT"
    )
    if env:
        return Path(env).resolve()
    # python/sherpa_embed_asr/this → repo root
    return Path(__file__).resolve().parents[2]


def ready_path(root: Optional[Path] = None) -> Path:
    """Path to ``third_party/sherpa_openvino/ready.json``."""
    return (root or _repo_root()) / "third_party" / "sherpa_openvino" / "ready.json"


def is_sherpa_openvino_ready(root: Optional[Path] = None) -> bool:
    """True when the rebuild marker exists."""
    return ready_path(root).is_file()


def is_openvino_opt_in() -> bool:
    """True when the process explicitly requested sherpa OpenVINO ORT."""
    return os.environ.get("SHERPA_ONNX_OPENVINO", "").strip() == "1"


def ensure_sherpa_openvino(
    root: Optional[Path] = None,
    *,
    force_env: bool = False,
) -> dict[str, Any]:
    """Prepend NuGet OpenVINO ORT libs to the DLL search path (opt-in).

    Activates only when ``SHERPA_ONNX_OPENVINO=1`` already, or when
    ``force_env=True`` (explicit callers only — launchers must not force).

    Returns a status dict (also stored in module ``_LAST``).
    """
    global _LAST
    root = (root or _repo_root()).resolve()
    marker = ready_path(root)
    opted = is_openvino_opt_in()
    result: dict[str, Any] = {
        "ok": False,
        "ready": False,
        "activated": False,
        "root": str(root),
        "marker": str(marker),
        "ort_lib_dir": None,
        "SHERPA_ONNX_OPENVINO": os.environ.get("SHERPA_ONNX_OPENVINO"),
        "opt_in": opted,
    }

    if not opted and not force_env:
        result["ok"] = True
        result["skipped"] = "SHERPA_ONNX_OPENVINO not set (CPU default)"
        result["ready"] = marker.is_file()
        _LAST = result
        return result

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

    # Prefer NuGet tree; never prefer site-packages injection (ABI trap).
    nuget = root / "third_party" / "onnxruntime-openvino-win-x64" / "lib"
    ort_lib = nuget if nuget.is_dir() else Path(str(meta.get("ort_lib_dir") or ""))
    if not ort_lib.is_dir():
        ort_lib = nuget
    # Reject site-packages paths that mix pip OpenVINO with OV EP.
    if "site-packages" in str(ort_lib).lower().replace("\\", "/"):
        if nuget.is_dir():
            ort_lib = nuget
        else:
            result["error"] = (
                "ort_lib_dir points at site-packages; use "
                "third_party/onnxruntime-openvino-win-x64/lib"
            )
            _LAST = result
            return result

    result["ort_lib_dir"] = str(ort_lib)
    result["ready"] = True
    result["meta"] = {
        k: meta.get(k)
        for k in ("nuget_version", "sherpa_tag", "wheel", "mode")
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
        result["activated"] = True
    else:
        result["error"] = f"ORT OV lib missing: {ort_lib}"
        _LAST = result
        return result

    if force_env:
        os.environ["SHERPA_ONNX_OPENVINO"] = "1"
        result["SHERPA_ONNX_OPENVINO"] = "1"
        result["opt_in"] = True

    install = meta.get("install_dir")
    if install and Path(str(install)).is_dir():
        os.environ.setdefault("SHERPA_ONNX_ROOT", str(install))

    result["ok"] = True
    _LAST = result
    return result


def last_ensure_result() -> dict[str, Any]:
    """Return the last :func:`ensure_sherpa_openvino` result."""
    return dict(_LAST)
