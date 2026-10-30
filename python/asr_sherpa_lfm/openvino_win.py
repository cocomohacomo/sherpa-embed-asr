"""Windows OpenVINO bootstrap (ASCII DLL preload before import).

On accounts whose profile path contains non-ASCII characters (e.g.
``C:\\Users\\管理者\\...``), importing ``openvino`` before preloading
DLLs from an ASCII cache makes ``Core()`` raise an empty
``RuntimeError``. Preload **before** ``import openvino``.

Call :func:`ensure_openvino_runtime` at process start (before any
OpenVINO import).
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import shutil
import site
import sys
from pathlib import Path
from typing import Any, Optional

_BOOTSTRAPPED = False
_LAST: dict[str, Any] = {"ok": False, "detail": "not_run"}

_PRELOAD = (
    "tbb12.dll",
    "tbbmalloc.dll",
    "tbbmalloc_proxy.dll",
    "openvino.dll",
)


def last_bootstrap_status() -> dict[str, Any]:
    """Return the most recent :func:`ensure_openvino_runtime` result."""
    return dict(_LAST)


def ensure_openvino_runtime(
    *,
    cache_dir: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Preload OpenVINO native libs from an ASCII path. Idempotent."""
    global _BOOTSTRAPPED, _LAST
    if _BOOTSTRAPPED and not force:
        return dict(_LAST)
    if not sys.platform.startswith("win"):
        _LAST = {"ok": True, "detail": "non_windows", "skipped": True}
        _BOOTSTRAPPED = True
        return dict(_LAST)

    if "openvino" in sys.modules and not force:
        # Too late for a clean fix in this process; still try preload.
        already_imported = True
    else:
        already_imported = False

    try:
        src = _find_openvino_libs_dir()
        if src is None:
            _LAST = {
                "ok": False,
                "detail": "openvino_libs_not_found",
                "installed": False,
            }
            return dict(_LAST)
        dst = cache_dir or _default_cache_dir()
        _sync_libs(src, dst)
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(dst))
        os.environ["PATH"] = str(dst) + os.pathsep + os.environ.get("PATH", "")
        loaded: list[str] = []
        for name in _PRELOAD:
            path = dst / name
            if not path.is_file():
                continue
            ctypes.WinDLL(str(path))
            loaded.append(name)
        _LAST = {
            "ok": True,
            "detail": "ascii_preload",
            "installed": True,
            "cache_dir": str(dst),
            "source_libs": str(src),
            "preloaded": loaded,
            "source_path_ascii": str(src).isascii(),
            "openvino_already_imported": already_imported,
        }
        _BOOTSTRAPPED = True
        return dict(_LAST)
    except Exception as exc:  # noqa: BLE001 — report to caller
        _LAST = {
            "ok": False,
            "detail": f"{type(exc).__name__}:{exc}",
            "installed": True,
        }
        return dict(_LAST)


def probe_openvino_devices() -> dict[str, Any]:
    """Bootstrap then list OpenVINO devices (for diagnostics / requirements)."""
    boot = ensure_openvino_runtime()
    if boot.get("installed") is False:
        return {"installed": False, "devices": [], "bootstrap": boot}
    try:
        # Import only after preload.
        from openvino import Core, get_version

        core = Core()
        devices = []
        for device in core.available_devices:
            entry: dict[str, Any] = {"device": device}
            for prop in (
                "FULL_DEVICE_NAME",
                "DEVICE_ARCHITECTURE",
                "DEVICE_TYPE",
                "GPU_DEVICE_TOTAL_MEM_SIZE",
                "GPU_EXECUTION_UNITS_COUNT",
                "OPTIMIZATION_CAPABILITIES",
            ):
                try:
                    value = core.get_property(device, prop)
                except Exception:  # noqa: BLE001
                    continue
                entry[prop.lower()] = _plain(value)
            devices.append(entry)
        return {
            "installed": True,
            "version": str(get_version()),
            "devices": devices,
            "bootstrap": boot,
        }
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}:{exc}".rstrip(":") or "RuntimeError"
        return {
            "installed": True,
            "devices": [],
            "error": msg,
            "bootstrap": boot,
        }


def _find_openvino_libs_dir() -> Optional[Path]:
    """Locate ``openvino/libs`` without importing the openvino package."""
    candidates: list[Path] = []
    try:
        for sp in site.getsitepackages():
            candidates.append(Path(sp) / "openvino" / "libs")
    except Exception:  # noqa: BLE001
        pass
    try:
        us = site.getusersitepackages()
        if us:
            candidates.append(Path(us) / "openvino" / "libs")
    except Exception:  # noqa: BLE001
        pass
    # Common embed / venv layouts relative to executable.
    candidates.append(
        Path(sys.executable).resolve().parent
        / "Lib"
        / "site-packages"
        / "openvino"
        / "libs"
    )
    for cand in candidates:
        if (cand / "openvino.dll").is_file():
            return cand
    # Last resort: find_spec (may partially load). Prefer avoiding.
    try:
        spec = importlib.util.find_spec("openvino")
        if spec and spec.origin:
            libs = Path(spec.origin).resolve().parent / "libs"
            if (libs / "openvino.dll").is_file():
                return libs
        if spec and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                libs = Path(loc) / "libs"
                if (libs / "openvino.dll").is_file():
                    return libs
    except Exception:  # noqa: BLE001
        return None
    return None


def _default_cache_dir() -> Path:
    """Prefer ASCII path under repo / ProgramData."""
    env = os.environ.get("ASR_OPENVINO_LIBS_DIR", "").strip()
    if env:
        return Path(env)
    roots = []
    for key in ("ASR_SHERPA_LFM_ROOT", "WDS_INSTALL_ROOT"):
        val = os.environ.get(key, "").strip()
        if val:
            roots.append(Path(val) / ".cache" / "openvino_libs")
    roots.append(Path.cwd() / ".cache" / "openvino_libs")
    roots.append(
        Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData"))
        / "asr-sherpa-lfm"
        / "openvino_libs"
    )
    for candidate in roots:
        try:
            resolved = candidate if candidate.is_absolute() else candidate.resolve()
        except OSError:
            continue
        if str(resolved).isascii():
            return resolved
    return Path(r"C:\ProgramData\asr-sherpa-lfm\openvino_libs")


def _sync_libs(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.suffix.lower() not in {".dll", ".json"}:
            continue
        target = dst / item.name
        if (
            target.is_file()
            and target.stat().st_size == item.stat().st_size
            and target.stat().st_mtime >= item.stat().st_mtime
        ):
            continue
        shutil.copy2(item, target)


def _plain(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return str(value)


def find_intel_opencl_icd() -> Optional[Path]:
    """Locate Intel OpenCL ICD DLL under DriverStore (best-effort)."""
    base = Path(r"C:\Windows\System32\DriverStore\FileRepository")
    if not base.is_dir():
        return None
    hits: list[Path] = []
    try:
        for folder in base.iterdir():
            name = folder.name.lower()
            if "iigd" not in name and "igc" not in name:
                continue
            for cand in (
                folder / "Intel_OpenCL_ICD64.dll",
                folder / "igdrcl64.dll",
            ):
                if cand.is_file():
                    hits.append(cand)
    except OSError:
        return None
    if not hits:
        return None
    hits.sort(
        key=lambda p: (
            0 if "Intel_OpenCL_ICD64" in p.name else 1,
            -p.stat().st_mtime,
        )
    )
    return hits[0]
