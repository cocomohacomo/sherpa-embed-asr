"""Minimal CLI shim for sherpa-embed-asr (bench / web only).

Full whisper-suite CLI (transcribe / export-asr / …) is not shipped.
``python -m whisper_diarization_suite`` and tests call ``cli.main(["bench", …])``.
Prefer ``benchmark/asr_bench.py`` for the product entry point.
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    """Dispatch ``bench`` / ``web`` to the vendored benchmark surfaces."""
    parser = argparse.ArgumentParser(prog="wds")
    commands = parser.add_subparsers(dest="command", required=True)
    web = commands.add_parser(
        "bench",
        aliases=["web"],
        help="ベンチマークアプリ（既定はウィンドウ版）",
    )
    web.add_argument("--console", action="store_true")
    web.add_argument("--web", action="store_true")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument(
        "--asr-device",
        choices=("auto", "GPU", "CPU", "AUTO", "gpu", "cpu"),
        default="auto",
    )
    web.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    if args.command in ("bench", "web"):
        return _bench(args)
    parser.error(f"未対応のコマンドです: {args.command}")
    return 2


def _bench(args: argparse.Namespace) -> int:
    device = str(args.asr_device).upper()
    if not args.web and args.command != "web":
        from whisper_diarization_suite.benchmark.console import run_console

        if args.console:
            return run_console(device=device)
        try:
            from whisper_diarization_suite.benchmark.gui import (
                GuiUnavailableError,
                run_gui,
            )
        except ImportError as exc:
            print(
                f"ウィンドウ版を開けないので、コンソール版で開きます（wxPython: {exc}）。",
                file=sys.stderr,
            )
            return run_console(device=device)
        try:
            return run_gui(device=device)
        except GuiUnavailableError as exc:
            print(
                f"ウィンドウを開けないので、コンソール版で開きます（{exc}）。",
                file=sys.stderr,
            )
            return run_console(device=device)
    from whisper_diarization_suite.benchmark import serve

    return serve(
        port=args.port,
        device=device,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    raise SystemExit(main())
