"""Phase 3 DER eval: run online diarization hyp vs RTTM reference.

Usage:
  python -m asr_sherpa_lfm.der_eval \\
    --wav path.wav --rttm path.rttm --root . \\
    --config configs/asr_diarization.json --json-out out.json
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np

from .der import parse_rttm, score_diarization, score_regions, turns_to_rttm
from .pipeline import AsrHarnessConfig, SimulateStreamingAsr


def _read_wav_f32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
        sw = wf.getsampwidth()
    if sw != 2:
        raise ValueError(f"{path}: expected 16-bit PCM")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, sr


def collect_hyp_turns(
    engine: SimulateStreamingAsr,
    audio: np.ndarray,
    sample_rate: int,
) -> list[tuple[float, float, str]]:
    """Push PCM through simulate-streaming; collect speaker turns."""
    speaker_turns: list[tuple[float, float, str]] = []
    final_turns: list[tuple[float, float, str]] = []

    def on_event(ev: dict) -> None:
        et = ev.get("type")
        t0 = float(ev.get("t0") or 0.0)
        t1 = float(ev.get("t1") or 0.0)
        if et == "speaker":
            spk = str(ev.get("spk_id") or "spk_0")
            speaker_turns.append((t0, t1, spk))
        elif et == "final":
            final_turns.append((t0, t1, "spk_0"))

    prev = engine.on_event
    engine.on_event = on_event
    engine.reset()
    if engine.diarizer is not None:
        engine.reset_diarization()
    chunk = 1600
    for i in range(0, len(audio), chunk):
        engine.push_pcm(audio[i : i + chunk])
    engine.flush()
    engine.on_event = prev
    _ = sample_rate
    return speaker_turns if speaker_turns else final_turns


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/asr_diarization.json"),
    )
    parser.add_argument("--provider", default=None)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument(
        "--rttm",
        type=Path,
        required=True,
        help="Reference RTTM (SPEAKER lines)",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument(
        "--hyp-rttm-out",
        type=Path,
        default=None,
        help="Write hypothesis turns as RTTM",
    )
    parser.add_argument(
        "--regions",
        action="store_true",
        help="Also score single/overlap regions (suite-style)",
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Score --hyp-rttm vs --rttm without running ASR",
    )
    parser.add_argument("--hyp-rttm", type=Path, default=None)
    args = parser.parse_args(argv)

    ref = parse_rttm(args.rttm)
    if args.text_only:
        if args.hyp_rttm is None:
            print("--text-only requires --hyp-rttm", file=sys.stderr)
            return 2
        hyp = parse_rttm(args.hyp_rttm)
        emb_loaded = None
    else:
        cfg_path = (
            args.config
            if args.config.is_absolute()
            else args.root / args.config
        )
        cfg = (
            AsrHarnessConfig.from_json(cfg_path)
            if cfg_path.is_file()
            else AsrHarnessConfig()
        )
        cfg.enable_diarization = True
        if args.provider:
            cfg.provider = args.provider
        cfg.emit_partials = False
        cfg = cfg.resolve(args.root)
        engine = SimulateStreamingAsr(config=cfg)
        print(
            f"Init diarization ASR provider={cfg.provider}…",
            file=sys.stderr,
        )
        engine.init()
        emb_loaded = (
            engine.diarizer is not None
            and engine.diarizer._embedder is not None
        )
        wav = args.wav if args.wav.is_absolute() else args.root / args.wav
        audio, sr = _read_wav_f32(wav)
        if sr != cfg.sample_rate:
            print(
                f"WARN: wav sr={sr} cfg={cfg.sample_rate}",
                file=sys.stderr,
            )
        hyp = collect_hyp_turns(engine, audio, sr)

    score = score_diarization(ref, hyp)
    out: dict[str, Any] = {
        "mode": "text_only" if args.text_only else "online_vad_asr_diar",
        "wav": str(args.wav),
        "rttm": str(args.rttm),
        "n_ref_turns": len(ref),
        "n_hyp_turns": len(hyp),
        "embedding_loaded": emb_loaded,
        "score": score.to_dict(),
        "normalize": "suite_frame_der",
    }
    if args.regions:
        out["regions"] = score_regions(ref, hyp).to_dict()

    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.hyp_rttm_out:
        args.hyp_rttm_out.parent.mkdir(parents=True, exist_ok=True)
        args.hyp_rttm_out.write_text(
            turns_to_rttm(hyp), encoding="utf-8"
        )
        print(f"Wrote {args.hyp_rttm_out}", file=sys.stderr)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(out, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote {args.json_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
