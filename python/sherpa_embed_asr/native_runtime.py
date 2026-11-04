"""Native runtime audit for the CPU default path (no extra DLL families).

The suite's recurring Windows failures were all *name collisions of
process-wide DLLs* (first load wins):

1. wxPython's older ``msvcp140.dll`` loaded before onnxruntime →
   ``DLL load failed ... DLL initialization routine failed``.
2. Two ``onnxruntime.dll`` builds in one process (sherpa-onnx bundles its
   own ORT; pip ``onnxruntime`` ships another) → the pip ``.pyd`` binds to
   whichever was loaded first; if that one is *older*, ``GetApi(N)``
   returns NULL and import / session creation fails.
3. OpenVINO GPU plugin (``error 127``, stale OpenCL ICD) — GPU only.

This library's CPU default needs exactly **one** native family:
sherpa-onnx (+ its bundled ORT) and numpy. Everything else is opt-in and
is checked *before* it is imported, so the suite failures cannot recur
silently:

* :func:`ort_coexistence` — refuses pip ``onnxruntime`` (diagnostics only,
  e.g. host_info's provider list) when its API is newer than the
  sherpa-bundled ORT on Windows.
* :func:`audit_default_path` — which optional native modules are loaded.

Versions are read without importing pip ``onnxruntime`` (package
metadata) and from the sherpa ORT via the C API ``OrtGetApiBase()``.
"""

from __future__ import annotations

import ctypes
import importlib.metadata
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

# pip distributions that install the ``onnxruntime`` import package.
_PIP_ORT_DISTS = (
    "onnxruntime",
    "onnxruntime-openvino",
    "onnxruntime-gpu",
    "onnxruntime-directml",
)
# Modules that mean a second native family is in-process.
OPTIONAL_NATIVE_MODULES = (
    "onnxruntime",
    "openvino",
    "openvino_genai",
    "llama_cpp",
    "wx",
    "torch",
    "ctranslate2",
)


class _OrtApiBase(ctypes.Structure):
    _fields_ = [
        ("GetApi", ctypes.c_void_p),
        ("GetVersionString", ctypes.CFUNCTYPE(ctypes.c_char_p)),
    ]


def sherpa_ort_library() -> Optional[Path]:
    """Path of the ORT shared library bundled with sherpa-onnx."""
    spec = importlib.util.find_spec("sherpa_onnx")
    if spec is None or not spec.origin:
        return None
    pkg = Path(spec.origin).parent
    for folder in (pkg / "lib", pkg):
        if not folder.is_dir():
            continue
        for pattern in ("onnxruntime.dll", "libonnxruntime*.so*", "libonnxruntime*.dylib"):
            hits = sorted(folder.glob(pattern))
            if hits:
                return hits[0]
    return None


@lru_cache(maxsize=1)
def sherpa_ort_version() -> Optional[str]:
    """Version string of sherpa's bundled ORT (``OrtGetApiBase``)."""
    lib = sherpa_ort_library()
    if lib is None:
        return None
    try:
        handle = ctypes.CDLL(str(lib))
        handle.OrtGetApiBase.restype = ctypes.POINTER(_OrtApiBase)
        raw = handle.OrtGetApiBase().contents.GetVersionString()
        return raw.decode("ascii", "replace") if raw else None
    except (OSError, AttributeError, ValueError):
        return None


def pip_ort_version() -> Optional[str]:
    """Installed pip ORT version (metadata only — never imports it)."""
    for dist in _PIP_ORT_DISTS:
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _major_minor(version: Optional[str]) -> Optional[tuple[int, int]]:
    if not version:
        return None
    parts = version.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return None


def ort_coexistence(
    *,
    platform: Optional[str] = None,
    sherpa_version: Optional[str] = None,
    pip_version: Optional[str] = None,
) -> dict[str, Any]:
    """Can pip ``onnxruntime`` safely load beside sherpa's ORT?

    On Windows the DLL name is process-wide: the pip binding runs against
    the already-loaded sherpa ORT, which must offer at least the pip
    build's API level (same major, minor ≥). Elsewhere each wheel keeps a
    private copy (``RTLD_LOCAL`` / static), so coexistence is fine.
    """
    platform = platform or sys.platform
    sherpa_v = sherpa_version if sherpa_version is not None else sherpa_ort_version()
    pip_v = pip_version if pip_version is not None else pip_ort_version()
    out: dict[str, Any] = {
        "ok": True,
        "sherpa_ort": sherpa_v,
        "pip_ort": pip_v,
        "platform": platform,
        "reason": "",
    }
    if pip_v is None:
        out.update(ok=False, reason="pip onnxruntime is not installed")
        return out
    if not platform.startswith("win") or sherpa_v is None:
        return out
    s_mm, p_mm = _major_minor(sherpa_v), _major_minor(pip_v)
    if s_mm is None or p_mm is None:
        return out
    if s_mm[0] != p_mm[0] or p_mm[1] > s_mm[1]:
        out.update(
            ok=False,
            reason=(
                f"pip onnxruntime {pip_v} needs a newer ORT API than the "
                f"sherpa-onnx bundled onnxruntime.dll {sherpa_v}; on Windows "
                "both share one DLL name (first load wins) → "
                "'DLL initialization routine failed'. Install "
                f"onnxruntime=={sherpa_v} (or ≤ {s_mm[0]}.{s_mm[1]}.x), or do "
                "not install pip onnxruntime (the engine does not need it)."
            ),
        )
    return out


def audit_default_path() -> dict[str, Any]:
    """Report loaded optional natives (CPU default should load none)."""
    loaded = sorted(m for m in OPTIONAL_NATIVE_MODULES if m in sys.modules)
    return {
        "ok": not loaded,
        "optional_natives_loaded": loaded,
        "sherpa_ort_library": str(sherpa_ort_library() or ""),
        "sherpa_ort_version": sherpa_ort_version(),
        "pip_ort_version": pip_ort_version(),
    }
