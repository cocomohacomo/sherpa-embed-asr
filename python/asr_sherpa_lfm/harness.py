#!/usr/bin/env python3
"""CLI RTF harness: feed a 16 kHz mono WAV through VAD+Zipformer."""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

from .pipeline import AsrHarnessConfig, SimulateStreamingAsr


def load_wav_mono_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM, got sample width {sw}")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        raise ValueError(f"Expected 16 kHz, got {sr}. Resample externally.")
    return pcm


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="16-bit mono 16 kHz WAV")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/asr_default.json"),
        help="JSON config (OpenVINO default)",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help='Override provider, e.g. "cpu" or "openvino:..."',
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repo / distro root for relative model paths",
    )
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
        help="Override polish_level (LFM3 async; ASR stays realtime)",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    cfg = AsrHarnessConfig.from_json(args.config) if args.config.is_file() else AsrHarnessConfig()
    if args.provider:
        cfg.provider = args.provider
    if args.polish is not None:
        cfg.polish_level = args.polish
    cfg = cfg.resolve(args.root)

    finals: list[str] = []

    def on_event(ev: dict) -> None:
        if args.quiet:
            return
        et = ev.get("type")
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
        if et == "final":
            finals.append(ev.get("text") or "")

    engine = SimulateStreamingAsr(config=cfg, on_event=on_event)
    engine.init()
    pcm = load_wav_mono_16k(args.wav)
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
    if args.json_out:
        args.json_out.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    # Exit 0 even if RTF gate fails — measurement must always report.
    if not summary["passes_rtf_gate"]:
        print(
            f"WARN: RTF {summary['rtf']:.3f} > {summary['rtf_warn_threshold']}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
