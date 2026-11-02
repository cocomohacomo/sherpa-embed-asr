#!/usr/bin/env python3
"""配布セット公式ベンチマーク CLI.

Drives sherpa-embed-asr (Zipformer + Silero VAD) and optionally compares
against whisper-diarization-suite when WHISPER_DIARIZATION_SUITE_ROOT is set.

On Windows target PCs prefer:
  .\\scripts\\windows\\compare_vs_suite.ps1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Allow running from distro without install.
_ROOT = Path(__file__).resolve().parents[1]
_PY = _ROOT / "python"
for _p in (_ROOT, _PY):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sherpa_embed_asr.compare_suite import (  # noqa: E402
    maybe_attach_cer,
    run_suite_baseline,
    run_zipformer,
    write_table,
)
from sherpa_embed_asr.harness import load_wav_mono_16k  # noqa: E402
from sherpa_embed_asr.host_info import collect_host_info  # noqa: E402
from benchmark.app.report import write_html_report  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=_ROOT)
    parser.add_argument(
        "--provider",
        default="cpu",
        help="cpu (default) or openvino:configs/openvino-cpu.config (opt-in)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="engine JSON config (default configs/asr_default.json)",
    )
    parser.add_argument("--compare-suite", action="store_true")
    parser.add_argument("--suite-root", type=Path, default=None)
    parser.add_argument("--suite-preset", default="windows_uhd")
    parser.add_argument("--suite-asr-device", default="GPU")
    parser.add_argument("--suite-backend", default="openvino")
    parser.add_argument("--suite-window-seconds", type=float, default=None)
    parser.add_argument("--suite-diarizer", default="community1")
    parser.add_argument("--suite-openvino-model-dir", type=Path, default=None)
    parser.add_argument("--suite-no-overlap", action="store_true")
    parser.add_argument(
        "--ref",
        type=Path,
        default=None,
        help="Optional reference text for CER on both backends",
    )
    parser.add_argument(
        "--dictionary",
        type=Path,
        default=None,
        help="用語辞書 JSON（suite 形式）。別名置換・カタカナあいまい補正・ホットワード",
    )
    parser.add_argument("--hotwords-score", type=float, default=None)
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
    try:
        load_wav_mono_16k(args.wav)
    except (OSError, EOFError, ValueError) as exc:
        print(f"cannot read {args.wav}: {exc}", file=sys.stderr)
        return 2
    # Path("") is ".", so an unset variable must not become a suite root.
    env_suite = os.environ.get("WHISPER_DIARIZATION_SUITE_ROOT", "").strip()
    suite_root = args.suite_root or (Path(env_suite) if env_suite else None)

    ref_text = None
    if args.ref is not None:
        ref_text = args.ref.read_text(encoding="utf-8")

    rows = [
        maybe_attach_cer(
            run_zipformer(
                args.wav,
                args.root,
                args.provider,
                config_path=args.config,
                dictionary=args.dictionary,
                hotwords_score=args.hotwords_score,
            ),
            ref_text,
        )
    ]
    if args.compare_suite:
        if suite_root is None:
            rows.append(
                {
                    "backend": "whisper-diarization-suite",
                    "status": "unavailable",
                    "reason": (
                        "Set --suite-root or WHISPER_DIARIZATION_SUITE_ROOT"
                    ),
                    "rtf": None,
                    "mode": "N/A",
                    "wav": str(args.wav),
                }
            )
        else:
            rows.append(
                maybe_attach_cer(
                    run_suite_baseline(
                        args.wav,
                        suite_root,
                        args.suite_preset,
                        asr_device=args.suite_asr_device,
                        backend=args.suite_backend,
                        window_seconds=args.suite_window_seconds,
                        diarizer=args.suite_diarizer,
                        openvino_model_dir=args.suite_openvino_model_dir,
                        no_overlap=args.suite_no_overlap,
                    ),
                    ref_text,
                )
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "compare.json"
    csv_path = args.out_dir / "compare.csv"
    html_path = args.out_dir / "report.html"
    host_path = args.out_dir / "host_info.json"
    write_table(rows, json_path)
    write_table(rows, csv_path)
    write_html_report(rows, html_path, source_wav=str(args.wav))
    suite_for_info = suite_root if args.compare_suite else None
    host_path.write_text(
        json.dumps(
            collect_host_info(
                asr_root=args.root,
                suite_root=suite_for_info,
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    print(f"Wrote {json_path}, {csv_path}, {html_path}, {host_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
