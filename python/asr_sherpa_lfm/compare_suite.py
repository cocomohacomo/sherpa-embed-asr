"""Compare asr-sherpa-lfm vs whisper-diarization-suite on the same WAV.

Suite repo (baseline): https://github.com/cocomohacomo/whisper-diarization-suite
Access may be private; set WHISPER_DIARIZATION_SUITE_ROOT or --suite-root.

Outputs a single JSON/CSV row pair suitable for the 配布セット benchmark app.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional


def run_zipformer(wav: Path, root: Path, provider: str) -> dict[str, Any]:
    from .harness import load_wav_mono_16k
    from .pipeline import AsrHarnessConfig, SimulateStreamingAsr

    cfg_path = root / "configs" / "asr_default.json"
    cfg = (
        AsrHarnessConfig.from_json(cfg_path)
        if cfg_path.is_file()
        else AsrHarnessConfig()
    )
    cfg.provider = provider
    cfg = cfg.resolve(root)
    engine = SimulateStreamingAsr(config=cfg)
    engine.init()
    pcm = load_wav_mono_16k(wav)
    t0 = time.perf_counter()
    chunk = 1600
    for i in range(0, len(pcm), chunk):
        engine.push_pcm(pcm[i : i + chunk])
    engine.flush()
    wall = time.perf_counter() - t0
    summary = engine.metrics.summary()
    summary.update(
        {
            "backend": "asr-sherpa-lfm",
            "mode": "simulate_streaming_vad_asr",
            "wall_clock_sec": wall,
            "wav": str(wav),
        }
    )
    return summary


def run_suite_baseline(
    wav: Path,
    suite_root: Path,
    preset: Optional[str] = None,
) -> dict[str, Any]:
    """Invoke suite CLI if present; otherwise return structured N/A stub."""
    candidates = [
        suite_root / "benchmark" / "run_benchmark.py",
        suite_root / "apps" / "benchmark" / "main.py",
        suite_root / "scripts" / "benchmark.py",
        suite_root / "bench" / "run.py",
    ]
    entry = next((p for p in candidates if p.is_file()), None)
    if entry is None:
        return {
            "backend": "whisper-diarization-suite",
            "status": "unavailable",
            "reason": (
                "Suite entrypoint not found under "
                f"{suite_root}. Clone the suite and set "
                "WHISPER_DIARIZATION_SUITE_ROOT, or pass --suite-root."
            ),
            "rtf": None,
            "cer": None,
            "rss_bytes": None,
            "mode": "N/A",
            "wav": str(wav),
            "preset": preset,
        }

    cmd = [sys.executable, str(entry), "--wav", str(wav), "--json"]
    if preset:
        cmd.extend(["--preset", preset])
    proc = subprocess.run(
        cmd,
        cwd=str(suite_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "backend": "whisper-diarization-suite",
            "status": "error",
            "reason": proc.stderr.strip() or proc.stdout.strip(),
            "wav": str(wav),
        }
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except json.JSONDecodeError:
        data = {"raw_stdout": proc.stdout}
    data["backend"] = "whisper-diarization-suite"
    data["status"] = "ok"
    return data


def write_table(rows: list[dict[str, Any]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".json":
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    keys = sorted({k for row in rows for k in row.keys()})
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--suite-root",
        type=Path,
        default=Path(
            os.environ.get("WHISPER_DIARIZATION_SUITE_ROOT", "")
        ),
    )
    parser.add_argument("--provider", default="openvino:configs/openvino-cpu.config")
    parser.add_argument("--suite-preset", default=None)
    parser.add_argument("--out", type=Path, default=Path("benchmark_out/compare.json"))
    parser.add_argument("--skip-suite", action="store_true")
    args = parser.parse_args(argv)

    rows: list[dict[str, Any]] = []
    rows.append(run_zipformer(args.wav, args.root, args.provider))
    if not args.skip_suite:
        suite_root = args.suite_root
        if not str(suite_root):
            rows.append(
                {
                    "backend": "whisper-diarization-suite",
                    "status": "unavailable",
                    "reason": "Pass --suite-root or set WHISPER_DIARIZATION_SUITE_ROOT",
                    "rtf": None,
                    "mode": "N/A",
                    "wav": str(args.wav),
                }
            )
        else:
            rows.append(
                run_suite_baseline(args.wav, suite_root, args.suite_preset)
            )
    write_table(rows, args.out)
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
