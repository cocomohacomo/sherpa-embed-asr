#!/usr/bin/env python3
"""Build a clearer 2-speaker synthetic fixture + RTTM (Phase 7).

Uses ``testdata/fixtures/mic_clip_5s.wav`` (or ``--source``): speaker A is
the source (optionally repeated), speaker B is pitch-shifted + gain-scaled,
with silence gaps long enough for Silero VAD to split turns.

Not a substitute for real meeting audio or suite IngCrowd samples
(CC BY-NC — do **not** commit those). Good enough for wiring + CPU DER /
合算 RTF measurement.

Usage:
  C:\\py311\\python.exe scripts/make_multispeaker_fixture.py --root .
  C:\\py311\\python.exe scripts/make_multispeaker_fixture.py --root . --repeats 2
"""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"{path}: expected 16-bit PCM")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, int(sr)


def _write_wav(path: Path, pcm: np.ndarray, sample_rate: int) -> None:
    clipped = np.clip(pcm, -1.0, 1.0)
    data = (clipped * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data.tobytes())


def _pitch_shift(pcm: np.ndarray, ratio: float) -> np.ndarray:
    """Cheap pitch shift via resample + length restore (no scipy)."""
    if pcm.size == 0 or abs(ratio - 1.0) < 1e-6:
        return pcm.astype(np.float32, copy=False)
    n = pcm.size
    x_old = np.linspace(0.0, 1.0, num=n, endpoint=False)
    n_mid = max(1, int(round(n / ratio)))
    x_mid = np.linspace(0.0, 1.0, num=n_mid, endpoint=False)
    mid = np.interp(x_mid, x_old, pcm)
    x_new = np.linspace(0.0, 1.0, num=n, endpoint=False)
    x_mid2 = np.linspace(0.0, 1.0, num=mid.size, endpoint=False)
    return np.interp(x_new, x_mid2, mid).astype(np.float32)


def build_fixture(
    source: Path,
    out_wav: Path,
    out_rttm: Path,
    *,
    gap_sec: float = 0.6,
    pitch_ratio: float = 0.78,
    b_gain: float = 0.85,
    repeats: int = 1,
    out_json: Path | None = None,
) -> dict:
    pcm, sr = _read_wav(source)
    if pcm.size < sr * 1.5:
        raise ValueError(f"source too short for 2-speaker synth: {source}")

    repeats = max(1, int(repeats))
    base = np.tile(pcm, repeats).astype(np.float32)
    # Keep each turn ≥ ~1.5 s when possible so VAD/ASR can latch.
    min_turn = int(1.5 * sr)
    if base.size < min_turn * 2:
        base = np.tile(base, int(np.ceil((min_turn * 2) / max(1, base.size))))

    half = base.size // 2
    a = base[:half]
    b = _pitch_shift(base[half : half * 2], pitch_ratio) * float(b_gain)
    n = min(a.size, b.size)
    a = a[:n]
    b = b[:n]
    gap = np.zeros(int(gap_sec * sr), dtype=np.float32)

    # A — gap — B — gap — A(short reprise) — clearer 2-speaker pattern.
    a2 = a[: max(min_turn, n // 3)]
    parts = [a, gap, b, gap, a2]
    out = np.concatenate(parts)

    t = 0.0
    turns: list[tuple[float, float, str]] = []
    for chunk, spk in (
        (a, "A"),
        (gap, None),
        (b, "B"),
        (gap, None),
        (a2, "A"),
    ):
        dur = float(chunk.size) / float(sr)
        if spk is not None and dur > 0:
            turns.append((t, t + dur, spk))
        t += dur

    _write_wav(out_wav, out, sr)
    file_id = out_wav.stem
    lines = [
        f"SPEAKER {file_id} 1 {t0:.3f} {t1 - t0:.3f} "
        f"<NA> <NA> {spk} <NA> <NA>"
        for t0, t1, spk in turns
    ]
    out_rttm.write_text("\n".join(lines) + "\n", encoding="utf-8")

    meta = {
        "source": str(source),
        "wav": str(out_wav),
        "rttm": str(out_rttm),
        "sample_rate": sr,
        "duration_sec": float(out.size) / float(sr),
        "n_turns": len(turns),
        "gap_sec": gap_sec,
        "pitch_ratio": pitch_ratio,
        "b_gain": b_gain,
        "repeats": repeats,
        "turns": [
            {"start": t0, "end": t1, "speaker": spk}
            for t0, t1, spk in turns
        ],
        "note": (
            "Synthetic wiring fixture only. For product DER use real JA "
            "meeting WAV+RTTM or suite samples locally (CC BY-NC, do not "
            "redistribute)."
        ),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        # Suite-compatible turns shape for der_eval --reference-json.
        out_json.write_text(
            json.dumps(
                {"turns": meta["turns"], "meta": meta},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        meta["reference_json"] = str(out_json)
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="16 kHz mono PCM WAV (default: mic_clip_5s.wav)",
    )
    parser.add_argument("--out-wav", type=Path, default=None)
    parser.add_argument("--out-rttm", type=Path, default=None)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Also write suite-style reference.json (turns)",
    )
    parser.add_argument("--gap-sec", type=float, default=0.6)
    parser.add_argument("--pitch-ratio", type=float, default=0.78)
    parser.add_argument("--b-gain", type=float, default=0.85)
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Tile source before split (longer turns)",
    )
    args = parser.parse_args(argv)

    root = args.root.resolve()
    source = args.source or (
        root / "testdata" / "fixtures" / "mic_clip_5s.wav"
    )
    if not source.is_absolute():
        source = root / source
    fixtures = root / "testdata" / "fixtures"
    out_wav = args.out_wav or (fixtures / "multi_spk_synth_16k.wav")
    out_rttm = args.out_rttm or (fixtures / "multi_spk_synth_16k.rttm")
    out_json = args.out_json
    if out_json is None:
        out_json = fixtures / "multi_spk_synth_16k.reference.json"
    if not out_wav.is_absolute():
        out_wav = root / out_wav
    if not out_rttm.is_absolute():
        out_rttm = root / out_rttm
    if not out_json.is_absolute():
        out_json = root / out_json

    meta = build_fixture(
        source,
        out_wav,
        out_rttm,
        gap_sec=args.gap_sec,
        pitch_ratio=args.pitch_ratio,
        b_gain=args.b_gain,
        repeats=args.repeats,
        out_json=out_json,
    )
    print(
        f"Wrote {meta['wav']} ({meta['duration_sec']:.2f}s, "
        f"{meta['n_turns']} turns), {meta['rttm']}, "
        f"{meta.get('reference_json')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
