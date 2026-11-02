"""Minimal ``wds`` CLI shim for sherpa-embed-asr (bench / web only).

Full whisper-suite CLI (transcribe / export-asr / …) is not shipped.
``wds bench`` / ``wds web`` delegate to ``benchmark/asr_bench.py`` (the
product entry) so they run the Zipformer pipeline: the suite default
``EngineHost()`` would build the disabled Whisper pipeline and fail to load.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Dispatch ``bench`` / ``web`` to ``asr_bench.main``."""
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
    return _bench(args)


def _bench(args: argparse.Namespace) -> int:
    bench_dir = Path(__file__).resolve().parents[1]
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    import asr_bench

    forwarded = ["--asr-device", str(args.asr_device), "--port", str(args.port)]
    if args.web or args.command == "web":
        forwarded.append("--web")
    elif args.console:
        forwarded.append("--console")
    if args.no_browser:
        forwarded.append("--no-browser")
    return asr_bench.main(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
