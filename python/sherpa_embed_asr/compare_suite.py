"""Compare sherpa-embed-asr vs whisper-diarization-suite on the same WAV.

Suite repo (baseline): https://github.com/cocomohacomo/whisper-diarization-suite

Set ``WHISPER_DIARIZATION_SUITE_ROOT`` or pass ``--suite-root`` to a local
checkout (often next to ``D:\\DX\\sherpa-embed-asr`` on the target PC).

Suite invocation (in order):
  1. ``wds`` on PATH
  2. ``python -m whisper_diarization_suite.cli`` with suite ``src`` on
     ``PYTHONPATH``
  3. ``python <suite>/src/whisper_diarization_suite/cli.py``

Command shape:
  ``wds transcribe <wav> -o <json> --backend openvino --asr-device GPU``
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from .cer import character_error_ops


def run_zipformer(
    wav: Path,
    root: Path,
    provider: str,
    config_path: Path | None = None,
    dictionary: Path | None = None,
    hotwords_score: float | None = None,
) -> dict[str, Any]:
    """Run simulate-streaming Zipformer+VAD and return metrics row.

    ``dictionary``: suite-format term dictionary JSON (aliases, katakana
    fuzzy correction and decoder hotwords; ``hotwords_score`` 0 = no bias).
    """
    from .eval_common import config_path as resolve_config_path
    from .eval_common import load_harness_config
    from .harness import load_wav_mono_16k
    from .pipeline import SimulateStreamingAsr

    extra: dict[str, Any] = {}
    if dictionary is not None:
        extra["dictionary_path"] = str(dictionary)
    if hotwords_score is not None:
        extra["hotwords_score"] = float(hotwords_score)
    cfg = load_harness_config(config_path, root, provider=provider, **extra)
    pcm = load_wav_mono_16k(wav)
    engine = SimulateStreamingAsr(config=cfg)
    engine.init()
    try:
        t0 = time.perf_counter()
        chunk = 1600
        for i in range(0, len(pcm), chunk):
            engine.push_pcm(pcm[i : i + chunk])
        engine.flush()
    finally:
        engine.close()
    wall = time.perf_counter() - t0
    summary = engine.metrics.summary()
    text = getattr(engine, "final_text", None)
    if text is None:
        # Prefer joined finals from accumulator samples when available.
        texts = [s.text for s in engine.metrics.samples if s.text]
        text = "".join(texts)
    summary.update(
        {
            "backend": "sherpa-embed-asr",
            "status": "ok",
            "mode": "simulate_streaming_vad_asr",
            "wall_clock_sec": wall,
            "wav": str(wav),
            "provider_requested": provider,
            "config": str(resolve_config_path(config_path, root)),
            "dictionary": cfg.dictionary_path or None,
            "hotwords": len([h for h in getattr(engine, "_hotwords", "").split("\n") if h]),
            "text": text,
            "rtf_gate": 1.2,
            "passes_rtf_gate": summary.get("rtf", 0.0) <= 1.2,
        }
    )
    return summary


def discover_suite_launcher(suite_root: Path) -> Optional[list[str]]:
    """Return argv prefix to run suite CLI, or None if not found."""
    wds = shutil.which("wds")
    if wds:
        return [wds]

    src = suite_root / "src"
    cli_mod = src / "whisper_diarization_suite" / "cli.py"
    if cli_mod.is_file():
        # Prefer -m so package-relative imports resolve.
        return [
            sys.executable,
            "-m",
            "whisper_diarization_suite.cli",
        ]

    # Legacy / packaging layouts (best-effort).
    candidates = [
        suite_root / "benchmark" / "run_benchmark.py",
        suite_root / "apps" / "benchmark" / "main.py",
        suite_root / "scripts" / "benchmark.py",
    ]
    entry = next((p for p in candidates if p.is_file()), None)
    if entry is not None:
        return [sys.executable, str(entry)]
    return None


def normalize_suite_result(
    data: dict[str, Any],
    *,
    wav: Path,
    preset: Optional[str],
    asr_device: str,
) -> dict[str, Any]:
    """Map suite TranscriptResult.to_dict() (or legacy) into compare row."""
    rtf = data.get("rtf")
    audio = data.get("audio_seconds")
    proc = data.get("processing_seconds")
    text = data.get("text", "")
    row: dict[str, Any] = {
        "backend": "whisper-diarization-suite",
        "status": "ok",
        "mode": "wds_transcribe_file",
        "wav": str(wav),
        "preset": preset,
        "asr_device": asr_device,
        "rtf": rtf,
        "audio_sec": audio,
        "wall_sec": proc,
        "processing_seconds": proc,
        "audio_seconds": audio,
        "text": text,
        "meets_realtime_budget": data.get("meets_realtime_budget"),
        "warnings": data.get("warnings"),
        "rtf_gate": 1.2,
        "passes_rtf_gate": (
            None if rtf is None else float(rtf) <= 1.2
        ),
        "segment_count": (
            len(data["segments"]) if isinstance(data.get("segments"), list) else None
        ),
    }
    return row


def run_suite_baseline(
    wav: Path,
    suite_root: Path,
    preset: Optional[str] = None,
    *,
    asr_device: str = "GPU",
    backend: str = "openvino",
    window_seconds: Optional[float] = None,
    diarizer: str = "community1",
    openvino_model_dir: Optional[Path] = None,
    no_overlap: bool = False,
) -> dict[str, Any]:
    """Invoke suite ``wds transcribe``; return structured row or N/A stub."""
    suite_root = suite_root.resolve()
    if not suite_root.is_dir():
        return {
            "backend": "whisper-diarization-suite",
            "status": "unavailable",
            "reason": f"Suite root is not a directory: {suite_root}",
            "rtf": None,
            "cer": None,
            "rss_bytes": None,
            "mode": "N/A",
            "wav": str(wav),
            "preset": preset,
        }

    launcher = discover_suite_launcher(suite_root)
    if launcher is None:
        return {
            "backend": "whisper-diarization-suite",
            "status": "unavailable",
            "reason": (
                "Suite CLI not found. Install the suite (pip install -e .) "
                "so `wds` is on PATH, or ensure "
                f"{suite_root / 'src' / 'whisper_diarization_suite' / 'cli.py'} "
                "exists. Set WHISPER_DIARIZATION_SUITE_ROOT."
            ),
            "rtf": None,
            "cer": None,
            "rss_bytes": None,
            "mode": "N/A",
            "wav": str(wav),
            "preset": preset,
        }

    env = os.environ.copy()
    src = suite_root / "src"
    if src.is_dir():
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            str(src) if not prev else f"{src}{os.pathsep}{prev}"
        )

    def _is_wds_cli(parts: list[str]) -> bool:
        head = Path(parts[0]).name.lower()
        if head in ("wds", "wds.exe"):
            return True
        joined = " ".join(parts)
        return "whisper_diarization_suite" in joined or any(
            p.endswith("cli.py") for p in parts
        )

    with tempfile.TemporaryDirectory(prefix="asr_vs_suite_") as tmp:
        out_json = Path(tmp) / "suite_result.json"
        # Prefer modern wds CLI; fall back to legacy --wav --json if needed.
        if _is_wds_cli(launcher):
            cmd = list(launcher) + [
                "transcribe",
                str(wav),
                "-o",
                str(out_json),
                "--backend",
                backend,
                "--asr-device",
                asr_device,
                "--diarizer",
                diarizer,
                "--profile",
            ]
            if window_seconds is not None:
                cmd.extend(["--window-seconds", str(window_seconds)])
            if openvino_model_dir is not None:
                cmd.extend(
                    ["--openvino-model-dir", str(openvino_model_dir)]
                )
            if no_overlap:
                cmd.append("--no-overlap")
            # preset is informational for UHD/Iris labeling in the row.
        else:
            cmd = list(launcher) + ["--wav", str(wav), "--json"]
            if preset:
                cmd.extend(["--preset", preset])

        proc = subprocess.run(
            cmd,
            cwd=str(suite_root),
            capture_output=True,
            text=True,
            # The suite writes UTF-8; the locale codec (cp932) failed on
            # Japanese output and left stdout None in the error path.
            encoding="utf-8",
            errors="replace",
            check=False,
            env=env,
        )
        if proc.returncode != 0:
            return {
                "backend": "whisper-diarization-suite",
                "status": "error",
                "reason": (proc.stderr.strip() or proc.stdout.strip())[:4000],
                "cmd": cmd,
                "wav": str(wav),
                "preset": preset,
                "asr_device": asr_device,
            }

        data: dict[str, Any]
        if out_json.is_file() and out_json.stat().st_size > 0:
            data = json.loads(out_json.read_text(encoding="utf-8"))
        else:
            # Legacy stdout-last-line JSON.
            try:
                data = json.loads(proc.stdout.strip().splitlines()[-1])
            except (json.JSONDecodeError, IndexError):
                return {
                    "backend": "whisper-diarization-suite",
                    "status": "error",
                    "reason": "Suite produced no parseable JSON",
                    "raw_stdout": proc.stdout[:4000],
                    "raw_stderr": proc.stderr[:2000],
                    "wav": str(wav),
                }

    row = normalize_suite_result(
        data, wav=wav, preset=preset, asr_device=asr_device
    )
    row["cmd"] = cmd
    return row


def maybe_attach_cer(
    row: dict[str, Any],
    reference_text: Optional[str],
) -> dict[str, Any]:
    """Attach suite-normalize CER when a reference transcript is provided."""
    if not reference_text:
        return row
    hyp = str(row.get("text") or "")
    ops = character_error_ops(reference_text, hyp)
    row = dict(row)
    row["cer"] = ops.cer
    row["cer_ops"] = ops.to_dict()
    row["cer_gate"] = 0.1
    row["passes_cer_gate"] = ops.cer < 0.1
    row["cer_normalize"] = "suite_normalize_for_cer"
    return row


def write_table(rows: list[dict[str, Any]], out: Path) -> None:
    """Write rows as JSON or CSV based on suffix."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".json":
        out.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return
    keys = sorted({k for row in rows for k in row.keys()})
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            flat = {
                k: (
                    json.dumps(v, ensure_ascii=False)
                    if isinstance(v, (dict, list))
                    else v
                )
                for k, v in row.items()
            }
            writer.writerow(flat)


def main(argv: list[str] | None = None) -> int:
    """CLI entry for one-WAV same-machine compare."""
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
    parser.add_argument(
        "--provider",
        default="cpu",
        help="sherpa-embed-asr provider (cpu default; openvino:config opt-in)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="ASR harness JSON (default configs/asr_default.json; "
        "use configs/asr_low_mem.json for Phase 5 low_mem)",
    )
    parser.add_argument(
        "--suite-asr-device",
        default="GPU",
        help="suite --asr-device (UHD target: GPU)",
    )
    parser.add_argument("--suite-backend", default="openvino")
    parser.add_argument("--suite-preset", default="windows_uhd")
    parser.add_argument("--suite-window-seconds", type=float, default=None)
    parser.add_argument("--suite-diarizer", default="community1")
    parser.add_argument("--suite-openvino-model-dir", type=Path, default=None)
    parser.add_argument("--suite-no-overlap", action="store_true")
    parser.add_argument(
        "--ref",
        type=Path,
        default=None,
        help="Optional reference transcript for CER on both backends",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmark_out/compare.json"),
    )
    parser.add_argument("--skip-suite", action="store_true")
    parser.add_argument(
        "--host-info-out",
        type=Path,
        default=None,
        help="Also write host_info JSON next to compare (or this path)",
    )
    args = parser.parse_args(argv)

    ref_text = None
    if args.ref is not None:
        ref_text = args.ref.read_text(encoding="utf-8")

    rows: list[dict[str, Any]] = []
    asr_row = run_zipformer(
        args.wav,
        args.root,
        args.provider,
        config_path=args.config,
    )
    rows.append(maybe_attach_cer(asr_row, ref_text))

    if not args.skip_suite:
        suite_root = args.suite_root
        if not str(suite_root):
            rows.append(
                {
                    "backend": "whisper-diarization-suite",
                    "status": "unavailable",
                    "reason": (
                        "Pass --suite-root or set "
                        "WHISPER_DIARIZATION_SUITE_ROOT"
                    ),
                    "rtf": None,
                    "mode": "N/A",
                    "wav": str(args.wav),
                }
            )
        else:
            suite_row = run_suite_baseline(
                args.wav,
                suite_root,
                args.suite_preset,
                asr_device=args.suite_asr_device,
                backend=args.suite_backend,
                window_seconds=args.suite_window_seconds,
                diarizer=args.suite_diarizer,
                openvino_model_dir=args.suite_openvino_model_dir,
                no_overlap=args.suite_no_overlap,
            )
            rows.append(maybe_attach_cer(suite_row, ref_text))

    write_table(rows, args.out)
    # Sibling CSV for spreadsheets.
    if args.out.suffix.lower() == ".json":
        write_table(rows, args.out.with_suffix(".csv"))

    # Optional HTML via distro report helper (best-effort).
    try:
        root = args.root.resolve()
        bench = root / "benchmark"
        if str(bench) not in sys.path:
            sys.path.insert(0, str(root))
        from benchmark.app.report import write_html_report

        html_path = args.out.parent / "report.html"
        write_html_report(rows, html_path, source_wav=str(args.wav))
        print(f"Wrote {html_path}", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 — HTML is optional
        print(f"HTML report skipped: {exc}", file=sys.stderr)

    from .host_info import collect_host_info

    host_path = args.host_info_out or (args.out.parent / "host_info.json")
    suite_for_info = args.suite_root if str(args.suite_root) else None
    info = collect_host_info(
        asr_root=args.root,
        suite_root=suite_for_info if suite_for_info else None,
    )
    host_path.parent.mkdir(parents=True, exist_ok=True)
    host_path.write_text(
        json.dumps(info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(rows, ensure_ascii=False, indent=2))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
