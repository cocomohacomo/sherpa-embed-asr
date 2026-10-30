#!/usr/bin/env python3
"""asr-sherpa-lfm benchmark entry (suite UI + Zipformer pipeline_factory).

Surfaces (same as whisper-diarization-suite):
  default     window (wxPython) → falls back to console
  --console   console menus
  --web       browser on 127.0.0.1
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_BENCH = Path(__file__).resolve().parent
_ROOT = _BENCH.parent
# Prefer this repo's suite embed over any other whisper_diarization_suite on path.
sys.path[:] = [
    p
    for p in sys.path
    if "whisper-suite" not in p.replace("\\", "/")
]
for _p in (_BENCH, _ROOT / "python", _ROOT):
    sys.path.insert(0, str(_p))

# Distro / local root for models + configs
os.environ.setdefault("ASR_SHERPA_LFM_ROOT", str(_ROOT))
os.environ.setdefault("WDS_INSTALL_ROOT", str(_ROOT))
os.environ.setdefault("OPENVINO_DISABLE_TELEMETRY", "1")

# Non-ASCII Windows profile paths break openvino.Core() unless DLLs are
# preloaded from an ASCII cache **before** import openvino.
try:
    from asr_sherpa_lfm.openvino_win import ensure_openvino_runtime

    ensure_openvino_runtime()
except Exception:  # noqa: BLE001 — optional; requirements UI still reports
    pass

# Local sherpa-onnx rebuild against OpenVINO ORT (see build_sherpa_openvino.ps1).
try:
    from asr_sherpa_lfm.sherpa_openvino import ensure_sherpa_openvino

    ensure_sherpa_openvino()
except Exception:  # noqa: BLE001 — optional until rebuild lands
    pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="asr-bench",
        description="asr-sherpa-lfm benchmark (suite UI, Zipformer ASR)",
    )
    parser.add_argument("--console", action="store_true", help="コンソール版")
    parser.add_argument("--web", action="store_true", help="ブラウザ版 (127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--asr-device",
        choices=("auto", "GPU", "CPU", "AUTO", "gpu", "cpu"),
        default="auto",
    )
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)

    device = str(args.asr_device).upper()
    from zipformer_pipeline import zipformer_pipeline_factory
    from whisper_diarization_suite.benchmark.engine import EngineHost

    host = EngineHost(
        pipeline_factory=zipformer_pipeline_factory,
        idle_stop_seconds=float("inf") if args.console else 60.0,
    )

    if args.web:
        from whisper_diarization_suite.benchmark import serve

        return serve(
            port=args.port,
            device=device,
            open_browser=not args.no_browser,
            host=host,
        )

    if args.console:
        from whisper_diarization_suite.benchmark.console import run_console

        return run_console(device=device, host=host)

    # Window default
    try:
        from whisper_diarization_suite.benchmark.gui import GuiUnavailableError, run_gui
    except ImportError as exc:
        print(
            f"ウィンドウ版を開けないので、コンソール版で開きます（wxPython: {exc}）。",
            file=sys.stderr,
        )
        from whisper_diarization_suite.benchmark.console import run_console

        return run_console(device=device, host=host)
    try:
        return run_gui(device=device, host=host)
    except Exception as exc:  # noqa: BLE001 — GuiUnavailableError or wx init
        name = type(exc).__name__
        if name != "GuiUnavailableError" and "wx" not in str(exc).lower():
            # Still fall back for missing wx
            pass
        print(
            f"ウィンドウを開けないので、コンソール版で開きます（{exc}）。",
            file=sys.stderr,
        )
        from whisper_diarization_suite.benchmark.console import run_console

        return run_console(device=device, host=host)


if __name__ == "__main__":
    raise SystemExit(main())
