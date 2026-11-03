"""Where the native build is, for the Python <-> C++ parity tests.

Unix single-config builds put everything in ``build/``; MSVC (multi-config)
puts ``*.exe`` / ``sherpa_embed_asr.dll`` in ``build/Release/`` (or
``build-dist/Release/`` from ``scripts/windows/pack_distro.ps1``). Before this
helper every test looked for ``build/libsherpa_embed_asr.so`` /
``build/<tool>`` only, so on Windows all parity tests were skipped silently.

``SHERPA_EMBED_ASR_BUILD_DIR`` overrides the search (the folder that holds the
library and the tools). On Windows the sherpa-onnx DLLs are added to the DLL
search path / ``PATH`` (from the CMake cache and the ``sherpa_onnx`` wheel).
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
WINDOWS = sys.platform == "win32"
LIB_NAMES = ("sherpa_embed_asr.dll",) if WINDOWS else ("libsherpa_embed_asr.so", "libsherpa_embed_asr.dylib")
_CONFIGS = ("", "Release", "RelWithDebInfo", "Debug", "MinSizeRel")


@lru_cache(maxsize=1)
def build_dirs() -> tuple[Path, ...]:
    env = os.environ.get("SHERPA_EMBED_ASR_BUILD_DIR", "").strip()
    if env:
        return (Path(env),)
    out = []
    for root in ("build", "build-dist"):
        for cfg in _CONFIGS:
            d = REPO / root / cfg if cfg else REPO / root
            if d.is_dir():
                out.append(d)
    return tuple(out)


def binary(name: str) -> Optional[Path]:
    """A native tool (``asr_events_jsonl`` …), or None when not built."""
    for d in build_dirs():
        for cand in (d / f"{name}.exe", d / name) if WINDOWS else (d / name,):
            if cand.is_file():
                return cand
    return None


def library() -> Optional[Path]:
    for d in build_dirs():
        for n in LIB_NAMES:
            if (d / n).is_file():
                return d / n
    return None


def cmake_cache() -> Optional[Path]:
    found = library() or binary("asr_events_jsonl")
    starts = [found.parent] if found else list(build_dirs())
    for d in starts:
        for up in (d, d.parent, d.parent.parent):
            if (up / "CMakeCache.txt").is_file():
                return up / "CMakeCache.txt"
    return None


def _cache_value(key: str) -> str:
    cache = cmake_cache()
    if cache is None:
        return ""
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(key + ":"):
            return line.split("=", 1)[1].strip()
    return ""


def has_sherpa() -> bool:
    """The build has the sherpa-onnx C API (not the ABI-only shell)."""
    value = _cache_value("SHERPA_ONNX_C_API_LIB")
    return bool(value) and not value.endswith("NOTFOUND")


def sherpa_wheel_lib() -> str:
    spec = importlib.util.find_spec("sherpa_onnx")
    return str(Path(spec.origin).parent / "lib") if spec and spec.origin else ""


def dll_dirs() -> list[str]:
    """Folders the native binaries load shared libraries from."""
    dirs = []
    found = library()
    if found:
        dirs.append(str(found.parent))
    if sherpa_wheel_lib():
        dirs.append(sherpa_wheel_lib())
    c_api = _cache_value("SHERPA_ONNX_C_API_LIB")
    if c_api and not c_api.endswith("NOTFOUND"):
        dirs.append(str(Path(c_api).parent))
        if WINDOWS:  # import .lib in lib/, the DLLs next to it or in ../bin
            dirs.append(str(Path(c_api).parent.parent / "bin"))
    root = _cache_value("SHERPA_ONNX_ROOT")
    if root:
        dirs += [str(Path(root) / "bin"), str(Path(root) / "lib")]
    return [d for i, d in enumerate(dirs) if d and d not in dirs[:i] and Path(d).is_dir()]


def subprocess_env() -> dict[str, str]:
    """os.environ plus the library folders (LD_LIBRARY_PATH / PATH)."""
    env = dict(os.environ)
    key = "PATH" if WINDOWS else "LD_LIBRARY_PATH"
    env[key] = os.pathsep.join([*dll_dirs(), env.get(key, "")])
    return env


def load_library() -> ctypes.CDLL:
    path = library()
    if path is None:
        raise FileNotFoundError("native library not built")
    if WINDOWS:
        for d in dll_dirs():
            os.add_dll_directory(d)
    return ctypes.CDLL(str(path))
