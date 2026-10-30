#!/usr/bin/env python3
"""Switch site-packages sherpa_onnx between CPU ORT and OpenVINO ORT.

Avoids PowerShell path mojibake on non-ASCII Windows profiles by doing all
filesystem work in Python. Prefer::

    C:\\py311\\python.exe scripts\\windows\\switch_sherpa_ort.py OpenVino
    C:\\py311\\python.exe scripts\\windows\\switch_sherpa_ort.py Cpu

The PowerShell wrapper calls this script when ASR_PYTHON is set.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path


_OV_DLLS = (
    "onnxruntime_providers_openvino.dll",
    "onnxruntime_providers_shared.dll",
    "openvino.dll",
    "openvino_c.dll",
    "openvino_auto_batch_plugin.dll",
    "openvino_auto_plugin.dll",
    "openvino_hetero_plugin.dll",
    "openvino_intel_cpu_plugin.dll",
    "openvino_intel_gpu_plugin.dll",
    "openvino_intel_npu_plugin.dll",
    "openvino_ir_frontend.dll",
    "openvino_jax_frontend.dll",
    "openvino_onnx_frontend.dll",
    "openvino_paddle_frontend.dll",
    "openvino_pytorch_frontend.dll",
    "openvino_tensorflow_frontend.dll",
    "openvino_tensorflow_lite_frontend.dll",
    "tbb12.dll",
    "tbbbind_2_5.dll",
    "tbbmalloc.dll",
    "tbbmalloc_proxy.dll",
)

_OV_NEED = (
    "onnxruntime.dll",
    "onnxruntime_providers_openvino.dll",
    "onnxruntime_providers_shared.dll",
    "openvino.dll",
    "openvino_c.dll",
    "openvino_intel_cpu_plugin.dll",
    "openvino_intel_gpu_plugin.dll",
    "openvino_intel_npu_plugin.dll",
    "openvino_auto_plugin.dll",
    "openvino_hetero_plugin.dll",
    "openvino_ir_frontend.dll",
    "openvino_onnx_frontend.dll",
    "tbb12.dll",
    "tbbmalloc.dll",
    "tbbbind_2_5.dll",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _sherpa_lib() -> Path:
    import sherpa_onnx

    lib = Path(sherpa_onnx.__file__).resolve().parent / "lib"
    if not lib.is_dir():
        raise SystemExit(f"sherpa_onnx lib not found: {lib}")
    return lib


def _remove_ov_dlls(directory: Path) -> None:
    for name in _OV_DLLS:
        path = directory / name
        if path.is_file():
            path.unlink()


def switch_cpu(lib: Path) -> None:
    backup = lib / "_cpu_backup"
    ort = backup / "onnxruntime.dll"
    if not ort.is_file():
        raise SystemExit(f"Missing CPU backup: {ort}")
    _replace_file(ort, lib / "onnxruntime.dll")
    for name in ("sherpa-onnx-c-api.dll", "sherpa-onnx-cxx-api.dll"):
        src = backup / name
        if src.is_file():
            _replace_file(src, lib / name)
    pyd_backups = sorted(lib.glob("_pyd_backup_*"), reverse=True)
    if not pyd_backups:
        raise SystemExit(f"Missing _pyd_backup_* under {lib}")
    src_pyd = pyd_backups[0] / "_sherpa_onnx.cp311-win_amd64.pyd"
    if not src_pyd.is_file():
        raise SystemExit(f"Missing pyd in backup: {src_pyd}")
    _replace_file(src_pyd, lib / "_sherpa_onnx.cp311-win_amd64.pyd")
    _remove_ov_dlls(lib)
    pkg = lib.parent
    _remove_ov_dlls(pkg)
    stray = pkg / "onnxruntime.dll"
    if stray.is_file():
        stray.unlink()
    print(f"OK: CPU ORT restored under {lib}")
    print("Leave SHERPA_ONNX_OPENVINO unset for benchmark launchers.")


def _replace_file(src: Path, dst: Path) -> None:
    """Copy ``src`` onto ``dst``, renaming aside if overwrite is denied."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(src, dst)
        return
    try:
        shutil.copy2(src, dst)
        return
    except PermissionError:
        pass
    aside = dst.with_suffix(dst.suffix + ".switch_old")
    if aside.exists():
        try:
            aside.unlink()
        except OSError:
            aside = dst.with_suffix(dst.suffix + f".switch_old_{os.getpid()}")
    dst.rename(aside)
    try:
        shutil.copy2(src, dst)
    finally:
        try:
            aside.unlink()
        except OSError:
            pass


def switch_openvino(lib: Path, root: Path) -> None:
    nuget = root / "third_party" / "onnxruntime-openvino-win-x64" / "lib"
    if not (nuget / "onnxruntime.dll").is_file():
        raise SystemExit(f"Missing NuGet ORT: {nuget}")
    pyd_ov = (
        root
        / "third_party"
        / "sherpa_openvino"
        / "pyd_ov"
        / "_sherpa_onnx.cp311-win_amd64.pyd"
    )
    if not pyd_ov.is_file():
        archive = lib / "_ov_injection_20261030" / (
            "_sherpa_onnx.cp311-win_amd64.pyd"
        )
        if archive.is_file():
            pyd_ov = archive
        else:
            raise SystemExit(f"Missing OV-linked pyd ({pyd_ov})")
    for name in _OV_NEED:
        src = nuget / name
        if src.is_file():
            _replace_file(src, lib / name)
    _replace_file(pyd_ov, lib / "_sherpa_onnx.cp311-win_amd64.pyd")
    print(f"OK: OpenVINO ORT injected under {lib}")
    print("Set SHERPA_ONNX_OPENVINO=1 and call third_party\\sherpa_openvino\\env.bat")
    print("Do NOT run ensure_openvino_runtime (pip 2026.x) in the same process.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("Cpu", "OpenVino", "cpu", "openvino"))
    parser.add_argument("--root", type=Path, default=_repo_root())
    args = parser.parse_args()
    mode = args.mode.lower()
    lib = _sherpa_lib()
    root = args.root.resolve()
    print(f"sherpa_onnx lib: {lib}")
    if mode == "cpu":
        switch_cpu(lib)
    else:
        switch_openvino(lib, root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
