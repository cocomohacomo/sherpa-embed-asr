#!/usr/bin/env python3
"""Build a meeting-like multi-speaker WAV + RTTM from *real* voice clips.

Phase 11 diarization tuning set. Unlike the pitch-shifted Phase 7/9
fixtures, every turn here is a genuine recording of a distinct person,
so cosine thresholds / sticky rules can be tuned on realistic embedding
geometry. Output stays **outside git** by default (clip licenses vary).

Speaker identity comes from the file name via ``--speaker-regex``
(first capture group). Default regex fits ``csukuangfj/sr-data``::

    fangjun-sr-1.wav           -> fangjun
    leijun-test-sr-2.wav       -> leijun
    speaker1_a_cn_16k.wav      -> speaker1_cn

Usage::

    git clone --depth 1 https://github.com/csukuangfj/sr-data /tmp/sr-data
    python scripts/make_real_voice_meeting.py --clips /tmp/sr-data \\
        --out-dir benchmark_out/real_voice --speakers 3 --seed 1
"""

from __future__ import annotations

import argparse
import json
import re
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

DEFAULT_REGEX = r"^(?:(speaker\d+)_[ab]_(cn|en)|([a-z]+))[-_]"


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
    data = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data.tobytes())


def _speaker_of(name: str, regex: re.Pattern[str]) -> str | None:
    m = regex.search(name)
    if not m:
        return None
    groups = [g for g in m.groups() if g]
    return "_".join(groups) if groups else None


def _trim(pcm: np.ndarray, sr: int, rel_db: float = -35.0) -> np.ndarray:
    """Trim leading/trailing silence (frame RMS below peak + rel_db)."""
    hop = int(0.02 * sr)
    if pcm.size < hop * 2:
        return pcm
    frames = pcm[: pcm.size // hop * hop].reshape(-1, hop)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms / (rms.max() + 1e-12))
    voiced = np.flatnonzero(db > rel_db)
    if voiced.size == 0:
        return pcm
    return pcm[voiced[0] * hop : (voiced[-1] + 1) * hop]


def _split(pcm: np.ndarray, sr: int, max_sec: float) -> list[np.ndarray]:
    """Split long clips at the quietest frame near the middle."""
    if pcm.size <= int(max_sec * sr):
        return [pcm]
    hop = int(0.02 * sr)
    mid = pcm.size // 2
    lo, hi = max(hop, mid - sr), min(pcm.size - hop, mid + sr)
    best, best_e = mid, float("inf")
    for s in range(lo, hi, hop):
        e = float(np.mean(pcm[s : s + hop] ** 2))
        if e < best_e:
            best, best_e = s, e
    return _split(pcm[:best], sr, max_sec) + _split(pcm[best:], sr, max_sec)


def build(
    clips: dict[str, list[np.ndarray]],
    sr: int,
    rng: np.random.Generator,
    gap_range: tuple[float, float],
) -> tuple[np.ndarray, list[tuple[float, float, str]]]:
    pools = {k: list(v) for k, v in clips.items()}
    for v in pools.values():
        rng.shuffle(v)
    out: list[np.ndarray] = []
    turns: list[tuple[float, float, str]] = []
    cursor = 0
    last: str | None = None
    while any(pools.values()):
        cands = [k for k, v in pools.items() if v and k != last]
        if not cands:
            cands = [k for k, v in pools.items() if v]
        # Prefer speakers with more remaining clips (keeps alternation).
        weights = np.array([len(pools[k]) for k in cands], dtype=float)
        spk = cands[int(rng.choice(len(cands), p=weights / weights.sum()))]
        clip = pools[spk].pop()
        gap = int(rng.uniform(*gap_range) * sr)
        out.append(np.zeros(gap, dtype=np.float32))
        cursor += gap
        start = cursor
        out.append(clip.astype(np.float32))
        cursor += clip.size
        turns.append((start / sr, cursor / sr, spk))
        last = spk
    out.append(np.zeros(int(0.5 * sr), dtype=np.float32))
    return np.concatenate(out), turns


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("benchmark_out/real_voice"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--speakers", type=int, default=0, help="0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gap-min", type=float, default=0.25)
    ap.add_argument("--gap-max", type=float, default=0.9)
    ap.add_argument("--max-turn-sec", type=float, default=4.5)
    ap.add_argument("--speaker-regex", default=DEFAULT_REGEX)
    ap.add_argument("--sample-rate", type=int, default=16000)
    args = ap.parse_args(argv)

    regex = re.compile(args.speaker_regex)
    clips: dict[str, list[np.ndarray]] = defaultdict(list)
    for path in sorted(args.clips.rglob("*.wav")):
        spk = _speaker_of(path.name, regex)
        if spk is None:
            continue
        pcm, sr = _read_wav(path)
        if sr != args.sample_rate:
            continue
        clips[spk].extend(_split(_trim(pcm, sr), sr, args.max_turn_sec))
    if not clips:
        raise SystemExit(f"No clips matched under {args.clips}")

    rng = np.random.default_rng(args.seed)
    names = sorted(clips)
    if 0 < args.speakers < len(names):
        names = sorted(
            str(n) for n in rng.choice(names, size=args.speakers, replace=False)
        )
    chosen = {k: clips[k] for k in names}
    pcm, turns = build(
        chosen, args.sample_rate, rng, (args.gap_min, args.gap_max)
    )
    name = args.name or f"real_voice_{len(names)}spk_s{args.seed}"
    wav_path = args.out_dir / f"{name}.wav"
    _write_wav(wav_path, pcm, args.sample_rate)
    rttm = "".join(
        f"SPEAKER {name} 1 {t0:.3f} {t1 - t0:.3f} <NA> <NA> {spk} <NA> <NA>\n"
        for t0, t1, spk in turns
    )
    (args.out_dir / f"{name}.rttm").write_text(rttm, encoding="utf-8")
    ref = {
        "turns": [
            {"start": round(t0, 3), "end": round(t1, 3), "speaker": spk}
            for t0, t1, spk in turns
        ]
    }
    (args.out_dir / f"{name}.reference.json").write_text(
        json.dumps(ref, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"{wav_path}  {pcm.size / args.sample_rate:.1f}s  "
        f"{len(turns)} turns  speakers={names}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
