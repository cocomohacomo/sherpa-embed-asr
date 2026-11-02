#!/usr/bin/env python3
"""CLI RTF harness: stream a 16-bit PCM WAV through VAD + Zipformer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .audio_io import read_wav_mono
from .eval_common import add_config_args, load_harness_config, write_json
from .pipeline import SimulateStreamingAsr


def load_wav_mono_16k(path: Path) -> np.ndarray:
    """16-bit PCM WAV → mono float32 at 16 kHz (other rates resampled)."""
    return read_wav_mono(path, 16000)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="16-bit PCM WAV (any rate; mono or down-mixed)")
    add_config_args(parser)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument(
        "--polish",
        default=None,
        choices=[
            "off",
            "keba",
            "filler",
            "normalize",
            "clean",
            "formal",
            "summarize",
            "a",
            "b",
            "c",
        ],
        help="Override polish_level (async LLM; ASR stays realtime)",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    extra = {} if args.polish is None else {"polish_level": args.polish}
    try:
        cfg = load_harness_config(
            args.config, args.root, provider=args.provider, overrides=args.overrides, **extra
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    finals: list[str] = []

    def on_event(ev: dict) -> None:
        et = ev.get("type")
        if et == "final":
            finals.append(ev.get("text") or "")
        if args.quiet:
            return
        if et in (
            "partial",
            "final",
            "metrics",
            "speaker",
            "polished",
            "summary",
            "turn",
        ):
            print(f"[{et}] {json.dumps(ev, ensure_ascii=False)}")

    pcm = read_wav_mono(args.wav, cfg.sample_rate)
    engine = SimulateStreamingAsr(config=cfg, on_event=on_event)
    engine.init()
    chunk = 1600
    try:
        for i in range(0, len(pcm), chunk):
            engine.push_pcm(pcm[i : i + chunk])
        engine.flush()
        if engine.polish_worker is not None:
            engine.polish_worker.flush(timeout=180.0)
    finally:
        engine.close()

    summary = engine.metrics.summary()
    summary["transcript"] = "".join(finals)
    summary["wav"] = str(args.wav)
    summary["polish_level"] = cfg.polish_level
    print("--- RTF summary ---")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    write_json(args.json_out, summary)
    # Exit 0 even if RTF gate fails — measurement must always report.
    if not summary["passes_rtf_gate"]:
        print(
            f"WARN: RTF {summary['rtf']:.3f} > {summary['rtf_warn_threshold']}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
