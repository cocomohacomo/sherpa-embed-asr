#!/usr/bin/env python3
"""配布セット公式ベンチマーク CLI.

Drives asr-sherpa-lfm (Zipformer + Silero VAD) and optionally compares
against whisper-diarization-suite when WHISPER_DIARIZATION_SUITE_ROOT is set.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running from distro without install.
_ROOT = Path(__file__).resolve().parents[1]
_PY = _ROOT / "python"
for _p in (_ROOT, _PY):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from asr_sherpa_lfm.compare_suite import (  # noqa: E402
    run_suite_baseline,
    run_zipformer,
    write_table,
)
from asr_sherpa_lfm.harness import load_wav_mono_16k  # noqa: E402
from benchmark.app.report import write_html_report  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=_ROOT)
    parser.add_argument(
        "--provider",
        default="openvino:configs/openvino-cpu.config",
    )
    parser.add_argument("--compare-suite", action="store_true")
    parser.add_argument("--suite-root", type=Path, default=None)
    parser.add_argument("--suite-preset", default=None)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("benchmark_out"),
    )
    args = parser.parse_args(argv)

    if not args.wav.is_file():
        print(f"WAV not found: {args.wav}", file=sys.stderr)
        return 2

    # Validate early for clearer errors.
    _ = load_wav_mono_16k(args.wav)

    rows = [run_zipformer(args.wav, args.root, args.provider)]
    if args.compare_suite:
        import os

        suite_root = args.suite_root or Path(
            os.environ.get("WHISPER_DIARIZATION_SUITE_ROOT", "")
        )
        if not str(suite_root):
            rows.append(
                {
                    "backend": "whisper-diarization-suite",
                    "status": "unavailable",
                    "reason": "Set --suite-root or WHISPER_DIARIZATION_SUITE_ROOT",
                    "rtf": None,
                    "mode": "N/A",
                    "wav": str(args.wav),
                }
            )
        else:
            rows.append(
                run_suite_baseline(args.wav, suite_root, args.suite_preset)
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "compare.json"
    csv_path = args.out_dir / "compare.csv"
    html_path = args.out_dir / "report.html"
    write_table(rows, json_path)
    write_table(rows, csv_path)
    write_html_report(rows, html_path, source_wav=str(args.wav))
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    print(f"Wrote {json_path}, {csv_path}, {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
