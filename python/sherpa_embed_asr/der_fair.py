"""Fair DER: speech-trimmed reference + collar (Phase 20 / oed der-refactor).

Silence inside clip-boundary RTTM turns is not counted as missed speech.
Used by ``scripts/eval_der_rtf_gate.py`` for the DER < 0.2 product gate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from .der import DiarizationScore, parse_rttm, score_diarization


def trim_reference(
    ref: Sequence[tuple[float, float, str]],
    pcm: np.ndarray,
    sr: int = 16000,
    step: float = 0.02,
    rel_db: float = 30.0,
    min_run: float = 0.2,
    bridge: float = 0.3,
) -> list[tuple[float, float, str]]:
    """Keep only speech runs inside each reference turn."""
    out: list[tuple[float, float, str]] = []
    hop = int(step * sr)
    x = np.asarray(pcm, dtype=np.float32).reshape(-1)
    for a, b, spk in ref:
        seg = x[int(a * sr) : int(b * sr)]
        k = len(seg) // hop
        if k == 0:
            continue
        db = 10 * np.log10(
            (seg[: k * hop].reshape(k, hop) ** 2).mean(1) + 1e-12
        )
        idx = np.flatnonzero(db >= np.percentile(db, 90) - rel_db)
        if not idx.size:
            continue
        runs: list[tuple[int, int]] = []
        st, pv = int(idx[0]), int(idx[0])
        for i in idx[1:]:
            i = int(i)
            if (i - pv) * step > bridge:
                runs.append((st, pv))
                st = i
            pv = i
        runs.append((st, pv))
        for r0, r1 in runs:
            if (r1 - r0 + 1) * step >= min_run:
                out.append((a + r0 * step, a + (r1 + 1) * step, spk))
    return out


def score_fair(
    ref: Sequence[tuple[float, float, str]],
    hyp: Sequence[tuple[float, float, str]],
    pcm: np.ndarray,
    *,
    sr: int = 16000,
    collar: float = 0.25,
    trim: bool = True,
) -> DiarizationScore:
    """Score ``hyp`` against a speech-trimmed reference with collar."""
    ref2 = trim_reference(ref, pcm, sr=sr) if trim else list(ref)
    return score_diarization(ref2, hyp, collar=collar)


def score_fair_files(
    rttm: str | Path,
    hyp: Sequence[tuple[float, float, str]],
    wav: str | Path,
    *,
    collar: float = 0.25,
) -> dict:
    """Convenience: load WAV+RTTM, return der/miss/fa/confusion fractions."""
    from .audio_io import read_wav

    pcm, sr = read_wav(wav)
    ref = parse_rttm(rttm)
    s = score_fair(ref, hyp, pcm, sr=int(sr), collar=collar)
    tot = s.reference_seconds or 1.0
    return {
        "der": s.der,
        "missed": s.missed / tot,
        "false_alarm": s.false_alarm / tot,
        "confusion": s.confusion / tot,
        "reference_seconds": s.reference_seconds,
        "hypothesis_speakers": s.hypothesis_speakers,
        "reference_speakers": s.reference_speakers,
    }
