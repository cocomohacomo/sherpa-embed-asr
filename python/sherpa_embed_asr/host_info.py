"""Capture host / ORT / OpenVINO facts for same-machine compare runs.

Used by the Windows target-PC harness. Never invents target-PC numbers;
records only what this process can observe.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Optional


def _ensure_openvino_win_libs() -> Optional[str]:
    """Load OpenVINO DLLs on Windows when onnxruntime-openvino is installed."""
    if not sys.platform.startswith("win"):
        return None
    try:
        import onnxruntime.tools.add_openvino_win_libs as utils  # type: ignore

        utils.add_openvino_libs_to_path()
        return "add_openvino_win_libs"
    except Exception as exc:  # noqa: BLE001 — optional
        return f"skip:{type(exc).__name__}:{exc}"


def _ort_providers() -> list[str]:
    """Return pip onnxruntime provider names (only when safe to import).

    Importing pip ``onnxruntime`` beside the sherpa-bundled ORT is the
    suite's Windows DLL clash; skip it unless :func:`ort_coexistence` is ok.
    """
    from .native_runtime import ort_coexistence

    compat = ort_coexistence()
    if not compat["ok"]:
        return [f"not_imported:{compat['reason'] or 'incompatible'}"]
    try:
        import onnxruntime as ort  # type: ignore

        _ensure_openvino_win_libs()
        return list(ort.get_available_providers())
    except Exception as exc:  # noqa: BLE001 — report, do not crash harness
        return [f"unavailable:{type(exc).__name__}:{exc}"]


def _memory_bytes() -> dict[str, Any]:
    """Best-effort total/available RAM (Windows + Linux)."""
    out: dict[str, Any] = {
        "total_bytes": None,
        "available_bytes": None,
        "source": None,
    }
    # Linux
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        vals: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            parts = rest.split()
            if parts:
                vals[key] = int(parts[0]) * 1024
        out["total_bytes"] = vals.get("MemTotal")
        out["available_bytes"] = vals.get("MemAvailable")
        out["source"] = "proc_meminfo"
        return out
    # Windows via ctypes GlobalMemoryStatusEx
    if sys.platform.startswith("win"):
        try:
            import ctypes
            from ctypes import wintypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                out["total_bytes"] = int(stat.ullTotalPhys)
                out["available_bytes"] = int(stat.ullAvailPhys)
                out["source"] = "GlobalMemoryStatusEx"
                return out
        except Exception as exc:  # noqa: BLE001
            out["error"] = f"{type(exc).__name__}:{exc}"
    return out


def _native_audit() -> dict[str, Any]:
    try:
        from .native_runtime import audit_default_path, ort_coexistence

        out = audit_default_path()
        out["community1_ort_coexistence"] = ort_coexistence()
        return out
    except Exception as exc:  # noqa: BLE001 — report only
        return {"error": f"{type(exc).__name__}: {exc}"}


def collect_host_info(
    *,
    asr_root: Path | None = None,
    suite_root: Path | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable host snapshot for compare manifests."""
    providers = _ort_providers()
    has_ov = any("OpenVINO" in p for p in providers)
    mem = _memory_bytes()
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "cpu_count_logical": os.cpu_count(),
        "memory": mem,
        "onnxruntime_providers": providers,
        "native_runtime": _native_audit(),
        "openvino_ep_available": has_ov,
        "env": {
            "WHISPER_DIARIZATION_SUITE_ROOT": os.environ.get(
                "WHISPER_DIARIZATION_SUITE_ROOT", ""
            ),
            "SHERPA_ONNX_ROOT": os.environ.get("SHERPA_ONNX_ROOT", ""),
            "WDS_OPENVINO_MODEL_DIR": os.environ.get(
                "WDS_OPENVINO_MODEL_DIR", ""
            ),
        },
        "paths": {
            "asr_root": str(asr_root) if asr_root else None,
            "suite_root": str(suite_root) if suite_root else None,
            "wds_on_path": shutil.which("wds"),
        },
        "gates": {
            "rtf_max": 1.2,
            "cer_max": 0.1,
            "language": "ja",
            # CPU is the product default; OpenVINO EP is opt-in.
            "openvino_default": False,
        },
        "note": (
            "Values are from this machine only. Do not treat cloud-VM "
            "numbers as i5-10310U / 3.8 GB target-PC results."
        ),
    }
    return info


def main(argv: list[str] | None = None) -> int:
    """CLI: print host_info JSON (optionally write --out)."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr-root", type=Path, default=None)
    parser.add_argument("--suite-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    suite = args.suite_root
    if suite is None:
        env = os.environ.get("WHISPER_DIARIZATION_SUITE_ROOT", "")
        suite = Path(env) if env else None
    info = collect_host_info(asr_root=args.asr_root, suite_root=suite)
    text = json.dumps(info, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
