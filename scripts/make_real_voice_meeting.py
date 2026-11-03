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

    git clone --depth 1 https://github.com/csukuangfj/sr-data .cache/eval/sr-data
    python scripts/make_real_voice_meeting.py --clips .cache/eval/sr-data \\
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


def _rms_norm(pcm: np.ndarray, target: float = 0.06) -> np.ndarray:
    rms = float(np.sqrt(np.mean(pcm**2))) if pcm.size else 0.0
    return pcm * (target / rms) if rms > 1e-6 else pcm


def build(
    clips: dict[str, list[np.ndarray]],
    sr: int,
    rng: np.random.Generator,
    gap_range: tuple[float, float],
    overlap_prob: float = 0.0,
    overlap_range: tuple[float, float] = (0.4, 1.2),
    backchannel_prob: float = 0.0,
    backchannel_range: tuple[float, float] = (0.35, 0.8),
) -> tuple[np.ndarray, list[tuple[float, float, str]]]:
    """Lay turns on a timeline; optional cross-talk and backchannels.

    * ``overlap_prob``: next turn starts ``overlap_range`` seconds before
      the previous one ends (simultaneous speech, mixed at equal RMS).
    * ``backchannel_prob``: after a turn, a short snippet of another
      speaker is placed either inside that turn (overlapped aizuchi) or
      in the following pause.
    """
    pools = {k: [_rms_norm(c) for c in v] for k, v in clips.items()}
    snippets = {k: list(v) for k, v in pools.items()}
    for v in pools.values():
        rng.shuffle(v)
    events: list[tuple[int, np.ndarray, str]] = []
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
        if last is not None and rng.random() < overlap_prob:
            gap = -int(rng.uniform(*overlap_range) * sr)
        else:
            gap = int(rng.uniform(*gap_range) * sr)
        start = max(0, cursor + gap)
        events.append((start, clip, spk))
        turns.append((start / sr, (start + clip.size) / sr, spk))
        end = start + clip.size
        others = [k for k in snippets if k != spk]
        if others and rng.random() < backchannel_prob:
            who = others[int(rng.integers(len(others)))]
            src = snippets[who][int(rng.integers(len(snippets[who])))]
            n = min(src.size, int(rng.uniform(*backchannel_range) * sr))
            off = int(rng.integers(0, max(1, src.size - n)))
            snip = src[off : off + n]
            if rng.random() < 0.5 and clip.size > 2 * sr:
                # Overlapped aizuchi inside the current turn.
                b0 = start + int(rng.uniform(0.3, 0.8) * clip.size)
                b0 = min(b0, end - n)
            else:
                b0 = end + int(0.25 * sr)
                end = b0 + n
            events.append((b0, snip, who))
            turns.append((b0 / sr, (b0 + n) / sr, who))
        cursor = max(cursor, end)
        last = spk
    total = max(s0 + c.size for s0, c, _ in events) + int(0.5 * sr)
    out = np.zeros(total, dtype=np.float32)
    for s0, c, _ in events:
        out[s0 : s0 + c.size] += c.astype(np.float32)
    turns.sort()
    return out, turns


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
    ap.add_argument("--overlap-prob", type=float, default=0.0)
    ap.add_argument("--backchannel-prob", type=float, default=0.0)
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
        chosen,
        args.sample_rate,
        rng,
        (args.gap_min, args.gap_max),
        overlap_prob=args.overlap_prob,
        backchannel_prob=args.backchannel_prob,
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
