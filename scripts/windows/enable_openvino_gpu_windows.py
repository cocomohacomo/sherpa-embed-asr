#!/usr/bin/env python3
"""Register Intel OpenCL ICD so OpenVINO can see GPU (Windows).

Also runs ASCII DLL bootstrap for non-ASCII user profile paths.

Usage (Admin recommended for HKLM ICD write):
  python scripts/windows/enable_openvino_gpu_windows.py
"""

from __future__ import annotations

import argparse
import sys
import winreg
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_PY = _ROOT / "python"
if str(_PY) not in sys.path:
    sys.path.insert(0, str(_PY))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _register_icd(icd: Path, *, hive: int, path: str) -> None:
    key = winreg.CreateKeyEx(hive, path, 0, winreg.KEY_SET_VALUE)
    try:
        # ICD loader: value name = full path to ICD DLL, data = DWORD 0.
        winreg.SetValueEx(key, str(icd), 0, winreg.REG_DWORD, 0)
    finally:
        winreg.CloseKey(key)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--icd",
        type=Path,
        default=None,
        help="Intel OpenCL ICD DLL (default: auto-detect DriverStore)",
    )
    parser.add_argument(
        "--user",
        action="store_true",
        help="Write HKCU instead of HKLM (no admin; may be ignored by ICD)",
    )
    args = parser.parse_args(argv)

    from sherpa_embed_asr.openvino_win import (
        ensure_openvino_runtime,
        find_intel_opencl_icd,
        probe_openvino_devices,
    )

    boot = ensure_openvino_runtime()
    print("bootstrap:", boot)

    icd = args.icd or find_intel_opencl_icd()
    if icd is None:
        print("Intel OpenCL ICD DLL not found under DriverStore.", file=sys.stderr)
    else:
        print("ICD:", icd)
        hive = winreg.HKEY_CURRENT_USER if args.user else winreg.HKEY_LOCAL_MACHINE
        reg_path = r"SOFTWARE\Khronos\OpenCL\Vendors"
        try:
            _register_icd(icd, hive=hive, path=reg_path)
            print(f"Registered under {'HKCU' if args.user else 'HKLM'}\\{reg_path}")
        except PermissionError:
            print(
                "Permission denied writing HKLM. Re-run as Administrator, "
                "or pass --user (HKCU).",
                file=sys.stderr,
            )
            return 2

    probed = probe_openvino_devices()
    print("openvino:", {k: probed.get(k) for k in ("installed", "version", "error")})
    devices = [d.get("device") for d in probed.get("devices") or []]
    print("devices:", devices)
    if any(str(d).startswith("GPU") for d in devices):
        print("OK: GPU visible to OpenVINO")
        return 0
    print("WARN: GPU not in OpenVINO device list", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
