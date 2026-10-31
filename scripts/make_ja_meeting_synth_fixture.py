#!/usr/bin/env python3
"""Build a redistributable JA multi-speaker *meeting-like* synth fixture.

Phase 9 stand-in when no real meeting WAV+RTTM is available. Uses
``mic_clip_5s.wav`` (or ``--source``): three pitch/gain variants with
alternating turns and silence gaps so Silero can split speakers.

Not a substitute for real meetings or suite IngCrowd samples
(CC BY-NC — do **not** commit those). Good for wiring + embedding
validity + 合算 RTF gates.

Outputs (under ``testdata/fixtures/`` by default):
  ja_meeting_synth_16k.wav
  ja_meeting_synth_16k.rttm
  ja_meeting_synth_16k.reference.json

Usage:
  C:\\py311\\python.exe scripts/make_ja_meeting_synth_fixture.py --root .
  C:\\py311\\python.exe scripts/make_ja_meeting_synth_fixture.py --root . \\
    --repeats 2 --gap-sec 0.7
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


def _voice(
    base: np.ndarray,
    *,
    pitch: float,
    gain: float,
    fraction: float,
) -> np.ndarray:
    n = max(1, int(base.size * float(fraction)))
    chunk = base[:n]
    return (_pitch_shift(chunk, pitch) * float(gain)).astype(np.float32)


def build_meeting_fixture(
    source: Path,
    out_wav: Path,
    out_rttm: Path,
    *,
    gap_sec: float = 0.7,
    repeats: int = 2,
    out_json: Path | None = None,
) -> dict:
    """Build A/B/C alternating meeting-like synth + RTTM."""
    pcm, sr = _read_wav(source)
    if pcm.size < sr * 1.5:
        raise ValueError(f"source too short: {source}")

    repeats = max(1, int(repeats))
    base = np.tile(pcm, repeats).astype(np.float32)
    min_turn = int(1.5 * sr)
    if base.size < min_turn:
        base = np.tile(
            base,
            int(np.ceil(min_turn / max(1, base.size))),
        )

    # Distinct enough for embedding; not real speaker identity.
    voices = {
        "A": _voice(base, pitch=1.00, gain=1.00, fraction=0.55),
        "B": _voice(base, pitch=0.78, gain=0.88, fraction=0.50),
        "C": _voice(base, pitch=1.18, gain=0.92, fraction=0.45),
    }
    gap = np.zeros(int(gap_sec * sr), dtype=np.float32)

    # Meeting-like turn taking (3 speakers, 6 turns).
    schedule: list[tuple[str, float]] = [
        ("A", 1.00),
        ("B", 0.85),
        ("A", 0.70),
        ("C", 0.90),
        ("B", 0.75),
        ("A", 0.60),
    ]

    parts: list[np.ndarray] = []
    turns: list[tuple[float, float, str]] = []
    t = 0.0
    for spk, frac in schedule:
        src = voices[spk]
        n = max(min_turn, int(src.size * float(frac)))
        n = min(n, src.size)
        chunk = src[:n]
        dur = float(chunk.size) / float(sr)
        parts.append(chunk)
        turns.append((t, t + dur, spk))
        t += dur
        parts.append(gap)
        t += float(gap.size) / float(sr)

    # Drop trailing gap from duration accounting already included.
    if parts and gap.size > 0:
        # Last appended is gap; keep it for VAD end-pad (harmless).
        pass
    out = np.concatenate(parts)

    _write_wav(out_wav, out, sr)
    file_id = out_wav.stem
    lines = [
        f"SPEAKER {file_id} 1 {t0:.3f} {t1 - t0:.3f} "
        f"<NA> <NA> {spk} <NA> <NA>"
        for t0, t1, spk in turns
    ]
    out_rttm.write_text("\n".join(lines) + "\n", encoding="utf-8")

    meta = {
        "kind": "ja_meeting_synth",
        "source": str(source),
        "wav": str(out_wav),
        "rttm": str(out_rttm),
        "sample_rate": sr,
        "duration_sec": float(out.size) / float(sr),
        "n_turns": len(turns),
        "n_speakers": len({s for _, _, s in turns}),
        "gap_sec": gap_sec,
        "repeats": repeats,
        "speakers": {
            "A": {"pitch": 1.00, "gain": 1.00},
            "B": {"pitch": 0.78, "gain": 0.88},
            "C": {"pitch": 1.18, "gain": 0.92},
        },
        "turns": [
            {"start": t0, "end": t1, "speaker": spk}
            for t0, t1, spk in turns
        ],
        "note": (
            "Synthetic meeting-like fixture for Phase 9. "
            "Real JA meeting WAV+RTTM should be user-provided "
            "(not committed). Suite IngCrowd samples are CC BY-NC "
            "— local path compare only, never redistribute."
        ),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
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
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--out-wav", type=Path, default=None)
    parser.add_argument("--out-rttm", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--gap-sec", type=float, default=0.7)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    source = args.source or (
        root / "testdata" / "fixtures" / "mic_clip_5s.wav"
    )
    if not source.is_absolute():
        source = root / source
    fixtures = root / "testdata" / "fixtures"
    out_wav = args.out_wav or (fixtures / "ja_meeting_synth_16k.wav")
    out_rttm = args.out_rttm or (fixtures / "ja_meeting_synth_16k.rttm")
    out_json = args.out_json or (
        fixtures / "ja_meeting_synth_16k.reference.json"
    )
    if not out_wav.is_absolute():
        out_wav = root / out_wav
    if not out_rttm.is_absolute():
        out_rttm = root / out_rttm
    if not out_json.is_absolute():
        out_json = root / out_json

    meta = build_meeting_fixture(
        source,
        out_wav,
        out_rttm,
        gap_sec=args.gap_sec,
        repeats=args.repeats,
        out_json=out_json,
    )
    print(
        f"Wrote {meta['wav']} ({meta['duration_sec']:.2f}s, "
        f"{meta['n_speakers']} spk / {meta['n_turns']} turns), "
        f"{meta['rttm']}, {meta.get('reference_json')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
