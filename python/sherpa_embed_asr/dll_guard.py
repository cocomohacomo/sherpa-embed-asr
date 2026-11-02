"""Pin native DLLs to bundled / explicit paths (Windows).

Known suite issues this mirrors (see whisper-suite diagnose_runtime /
bundle_sitecustomize / benchmark.native):

- Same-named DLL is process-wide: first load wins (MSVCP140, onnxruntime,
  openvino).
- Security products may inject an old ``msvcp140.dll`` if none is loaded yet.
- wxPython wheels ship an older VC++ runtime; preload engine natives first.
- pip ``onnxruntime`` / ``openvino`` must not steal the name before
  ``sherpa_onnx/lib/onnxruntime.dll`` is pinned.

Call :func:`ensure_native_isolation` as early as possible in process start
(before ``import onnxruntime``, ``import openvino``, or ``import sherpa_onnx``).
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import site
import sys
from pathlib import Path
from typing import Any, Optional

_LAST: dict[str, Any] = {"ok": False, "detail": "not_run"}
_DONE = False

_VC_RUNTIME = (
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "msvcp140_atomic_wait.dll",
    "msvcp140_codecvt_ids.dll",
    "concrt140.dll",
)


def last_isolation_status() -> dict[str, Any]:
    """Return the most recent :func:`ensure_native_isolation` result."""
    return dict(_LAST)


def ensure_native_isolation(*, force: bool = False) -> dict[str, Any]:
    """Preload VC++ + sherpa ORT from explicit paths; prefer bundled libs.

    Idempotent. Safe no-op on non-Windows.
    """
    global _DONE, _LAST
    if _DONE and not force:
        return dict(_LAST)
    ov_opt_in = os.environ.get("SHERPA_ONNX_OPENVINO", "").strip() == "1"
    if not sys.platform.startswith("win"):
        # Same status shape on every OS (CI runs on Linux).
        _LAST = {
            "ok": True,
            "detail": "non_windows",
            "skipped": True,
            "ov_opt_in": ov_opt_in,
        }
        _DONE = True
        return dict(_LAST)

    result: dict[str, Any] = {
        "ok": False,
        "detail": "partial",
        "vc_loaded": [],
        "sherpa_lib": None,
        "ort_pinned": None,
        "path_warnings": [],
        "ov_opt_in": ov_opt_in,
        "ort_source": None,
    }
    try:
        result["vc_loaded"] = _preload_vc_runtime()
        sherpa_lib = _find_sherpa_lib()
        result["sherpa_lib"] = str(sherpa_lib) if sherpa_lib else None
        nuget_lib = _find_nuget_ov_ort_lib()
        result["nuget_ort_lib"] = str(nuget_lib) if nuget_lib else None

        # OV EP must load from an ASCII path. Non-ASCII profiles
        # (e.g. C:\\Users\\管理者\\...\\site-packages) raise
        # "Unicode character mapping" when AppendExecutionProvider_OpenVINO.
        pin_dir = sherpa_lib
        if result["ov_opt_in"] and nuget_lib is not None:
            pin_dir = nuget_lib
            result["ort_source"] = "nuget_ascii"
        elif sherpa_lib is not None:
            result["ort_source"] = "sherpa_lib"
            if result["ov_opt_in"] and not str(sherpa_lib).isascii():
                result["path_warnings"].append(
                    "OV opt-in but sherpa lib path is non-ASCII; "
                    "prefer third_party/onnxruntime-openvino-win-x64/lib"
                )

        if pin_dir is not None:
            if result["ov_opt_in"] and nuget_lib is not None:
                # Keep NuGet first; demote other foreign ORT dirs only.
                demoted = _demote_foreign_ort_dirs(
                    pin_dir, keep_also=[nuget_lib, sherpa_lib]
                )
            else:
                demoted = _demote_foreign_ort_dirs(pin_dir)
            result["path_demoted"] = demoted
            _prefer_dir(pin_dir)
            if sherpa_lib is not None and sherpa_lib != pin_dir:
                # pyd still lives under sherpa_lib; keep it searchable.
                _prefer_dir(sherpa_lib)
                _prefer_dir(pin_dir)  # NuGet stays first
            ort = pin_dir / "onnxruntime.dll"
            if ort.is_file():
                ctypes.WinDLL(str(ort))
                result["ort_pinned"] = str(ort.resolve())
            if result["ov_opt_in"]:
                for name in (
                    "onnxruntime_providers_shared.dll",
                    "onnxruntime_providers_openvino.dll",
                    "openvino.dll",
                ):
                    dll = pin_dir / name
                    if dll.is_file():
                        try:
                            ctypes.WinDLL(str(dll))
                        except OSError as exc:
                            result["path_warnings"].append(
                                f"preload failed {dll}: {exc}"
                            )
            # Refuse OV EP beside CPU ORT unless explicitly opted in.
            if sherpa_lib is not None:
                ov_ep = sherpa_lib / "onnxruntime_providers_openvino.dll"
                if ov_ep.is_file() and not result["ov_opt_in"]:
                    result["path_warnings"].append(
                        "OV EP present without SHERPA_ONNX_OPENVINO=1: "
                        f"{ov_ep}"
                    )
        result["path_warnings"].extend(_scan_path_collisions(pin_dir))
        result["ok"] = result["ort_pinned"] is not None
        result["detail"] = "pinned" if result["ok"] else "sherpa_ort_missing"
        _LAST = result
        _DONE = True
        return dict(_LAST)
    except Exception as exc:  # noqa: BLE001 — report; do not block startup
        result["detail"] = f"{type(exc).__name__}:{exc}"
        _LAST = result
        return dict(_LAST)


def audit_loaded_natives() -> dict[str, Any]:
    """List loaded ORT/OV/sherpa/VC++ modules (best-effort)."""
    modules = _enum_modules()
    keys = (
        "onnxruntime",
        "openvino",
        "sherpa",
        "tbb12",
        "msvcp140",
        "vcruntime140",
        "providers_",
    )
    interesting = [
        p
        for p in modules
        if any(k in p.lower().replace("/", "\\") for k in keys)
    ]
    return {
        "interesting": interesting,
        "onnxruntime_paths": [
            p for p in interesting if "onnxruntime.dll" in p.lower()
        ],
        "openvino_paths": [
            p
            for p in interesting
            if Path(p).name.lower() == "openvino.dll"
        ],
        "providers_openvino": [
            p for p in interesting if "providers_openvino" in p.lower()
        ],
    }


def _preload_vc_runtime() -> list[str]:
    """Load a known-good VC++ runtime by full path (first load wins)."""
    folders: list[Path] = []
    exe_dir = Path(sys.executable).resolve().parent
    folders.append(exe_dir)
    # Embed / pack layouts sometimes keep runtimes next to python.exe.
    sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    folders.append(sys_root / "System32")
    loaded: list[str] = []
    seen: set[str] = set()
    for folder in folders:
        for name in _VC_RUNTIME:
            if name in seen:
                continue
            path = folder / name
            if not path.is_file():
                continue
            try:
                ctypes.WinDLL(str(path))
            except OSError:
                continue
            loaded.append(str(path))
            seen.add(name)
    return loaded


def _find_sherpa_lib() -> Optional[Path]:
    candidates: list[Path] = []
    try:
        for sp in site.getsitepackages():
            candidates.append(Path(sp) / "sherpa_onnx" / "lib")
    except Exception:  # noqa: BLE001
        pass
    try:
        us = site.getusersitepackages()
        if us:
            candidates.append(Path(us) / "sherpa_onnx" / "lib")
    except Exception:  # noqa: BLE001
        pass
    candidates.append(
        Path(sys.executable).resolve().parent
        / "Lib"
        / "site-packages"
        / "sherpa_onnx"
        / "lib"
    )
    # Junction / py311 layouts.
    for base in (Path(r"C:\py311"), Path(sys.prefix)):
        candidates.append(
            base / "Lib" / "site-packages" / "sherpa_onnx" / "lib"
        )
    for cand in candidates:
        if (cand / "onnxruntime.dll").is_file():
            return cand.resolve()
    try:
        spec = importlib.util.find_spec("sherpa_onnx")
        if spec and spec.origin:
            lib = Path(spec.origin).resolve().parent / "lib"
            if (lib / "onnxruntime.dll").is_file():
                return lib
    except Exception:  # noqa: BLE001
        return None
    return None


def _find_nuget_ov_ort_lib() -> Optional[Path]:
    """Locate ASCII NuGet ORT+OV libs under the repo ``third_party`` tree."""
    env = os.environ.get("SHERPA_EMBED_ASR_ROOT", "").strip()
    roots: list[Path] = []
    if env:
        roots.append(Path(env))
    # dll_guard lives at python/sherpa_embed_asr/dll_guard.py → repo root.
    roots.append(Path(__file__).resolve().parents[2])
    roots.append(Path.cwd())
    for root in roots:
        lib = root / "third_party" / "onnxruntime-openvino-win-x64" / "lib"
        ort = lib / "onnxruntime.dll"
        ov_ep = lib / "onnxruntime_providers_openvino.dll"
        if ort.is_file() and ov_ep.is_file() and str(lib).isascii():
            return lib.resolve()
    return None


def _prefer_dir(directory: Path) -> None:
    lib = str(directory)
    path = os.environ.get("PATH", "")
    parts = [p for p in path.split(os.pathsep) if p]
    # Drop this dir if already present, then prepend.
    filtered = [
        p for p in parts if os.path.normcase(p) != os.path.normcase(lib)
    ]
    os.environ["PATH"] = lib + os.pathsep + os.pathsep.join(filtered)
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(lib)
        except OSError:
            pass


def _demote_foreign_ort_dirs(
    preferred: Path,
    keep_also: Optional[list[Optional[Path]]] = None,
) -> list[str]:
    """Move PATH entries that contain a foreign onnxruntime.dll to the end.

    Keeps System32 / Windows dirs and any ``keep_also`` dirs untouched.
    Does not delete files — only reorders this process's PATH.
    """
    preferred_norm = os.path.normcase(str(preferred.resolve()))
    keep_norms = {preferred_norm}
    for extra in keep_also or []:
        if extra is None:
            continue
        try:
            keep_norms.add(os.path.normcase(str(extra.resolve())))
        except OSError:
            continue
    parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    keep: list[str] = []
    demoted: list[str] = []
    win = os.path.normcase(
        str(Path(os.environ.get("SystemRoot", r"C:\Windows")).resolve())
    )
    for part in parts:
        try:
            resolved = Path(part).resolve()
        except OSError:
            keep.append(part)
            continue
        norm = os.path.normcase(str(resolved))
        if norm in keep_norms:
            keep.append(part)
            continue
        if norm.startswith(win):
            keep.append(part)
            continue
        ort = resolved / "onnxruntime.dll"
        if ort.is_file():
            demoted.append(str(resolved))
            continue
        keep.append(part)
    if demoted:
        os.environ["PATH"] = os.pathsep.join(keep + demoted)
    return demoted


def _scan_path_collisions(sherpa_lib: Optional[Path]) -> list[str]:
    """Warn when PATH still lists foreign onnxruntime/openvino before ours."""
    warnings: list[str] = []
    sherpa_s = str(sherpa_lib.resolve()) if sherpa_lib else ""
    for name in ("onnxruntime.dll", "openvino.dll"):
        hits: list[str] = []
        for part in os.environ.get("PATH", "").split(os.pathsep):
            cand = Path(part) / name
            if cand.is_file():
                hits.append(str(cand.resolve()))
            if len(hits) >= 4:
                break
        if not hits:
            continue
        first = hits[0]
        if name == "onnxruntime.dll" and sherpa_s:
            expected = str((Path(sherpa_s) / name).resolve())
            if os.path.normcase(first) != os.path.normcase(expected):
                warnings.append(
                    f"PATH prefers foreign {name}: {first} "
                    f"(expected {expected})"
                )
        elif name == "openvino.dll" and len(hits) > 1:
            warnings.append(
                f"multiple {name} on PATH: " + " | ".join(hits[:3])
            )
    return warnings


def _enum_modules() -> list[str]:
    if sys.platform != "win32":
        return []
    from ctypes import wintypes

    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # 64-bit: default HANDLE as c_void_p avoids OverflowError on pointers.
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    process = kernel32.GetCurrentProcess()
    psapi.EnumProcessModulesEx.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.HMODULE),
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.DWORD,
    ]
    psapi.GetModuleFileNameExW.argtypes = [
        ctypes.c_void_p,
        wintypes.HMODULE,
        wintypes.LPWSTR,
        wintypes.DWORD,
    ]
    count = 2048
    handles = (wintypes.HMODULE * count)()
    needed = wintypes.DWORD()
    if not psapi.EnumProcessModulesEx(
        process, handles, ctypes.sizeof(handles), ctypes.byref(needed), 3
    ):
        return []
    n = needed.value // ctypes.sizeof(wintypes.HMODULE)
    buf = ctypes.create_unicode_buffer(32768)
    out: list[str] = []
    for handle in handles[:n]:
        if psapi.GetModuleFileNameExW(process, handle, buf, len(buf)):
            out.append(buf.value)
    return out
