"""Signal helpers: pauses, cut snapping, piece trimming, fingerprints."""

from __future__ import annotations

import math

import numpy as np

from .options import SpeakerPiece


def _clip_ov(
    ovs: tuple[tuple[int, int, str], ...], lo: int, hi: int
) -> tuple[tuple[int, int, str], ...]:
    return tuple(
        (max(a, lo), min(b, hi), s) for a, b, s in ovs if min(b, hi) > max(a, lo)
    )


def _trim_pieces(
    audio: np.ndarray,
    sr: int,
    pieces: list[SpeakerPiece],
    rel_db: float,
    margin_sec: float = 0.05,
) -> list[SpeakerPiece]:
    """Attach edge-trimmed speech spans (never empty, never widened)."""
    frame = max(1, int(0.02 * sr))
    nf = audio.size // frame
    if nf < 3:
        return pieces
    rms = np.sqrt(
        np.mean(audio[: nf * frame].reshape(nf, frame) ** 2, axis=1) + 1e-12
    )
    db = 20.0 * np.log10(rms)
    floor = float(np.percentile(db, 90)) - float(rel_db)
    voiced = db > floor
    margin = int(margin_sec * sr)
    out: list[SpeakerPiece] = []
    for p in pieces:
        f0 = p.start // frame
        f1 = min(nf, -(-p.end // frame))
        idx = np.flatnonzero(voiced[f0:f1])
        if idx.size == 0:
            out.append(p._replace(speech_start=p.start, speech_end=p.end))
            continue
        s0 = max(p.start, (f0 + int(idx[0])) * frame - margin)
        s1 = min(p.end, (f0 + int(idx[-1]) + 1) * frame + margin)
        if s1 <= s0:
            s0, s1 = p.start, p.end
        out.append(p._replace(speech_start=s0, speech_end=s1))
    return out


def _merge_adjacent(pieces: list[SpeakerPiece]) -> list[SpeakerPiece]:
    """Coalesce consecutive pieces that ended up with the same speaker."""
    out: list[SpeakerPiece] = []
    for p in pieces:
        if out and out[-1].speaker == p.speaker and out[-1].end == p.start:
            out[-1] = SpeakerPiece(
                out[-1].start,
                p.end,
                p.speaker,
                overlaps=out[-1].overlaps + p.overlaps,
            )
        else:
            out.append(p)
    return out


def _pause_mask(audio: np.ndarray, sr: int, min_sec: float, rel_db: float) -> np.ndarray:
    """Per 20 ms frame: inside a quiet run of at least ``min_sec``."""
    frame = max(1, int(0.02 * sr))
    nf = audio.size // frame
    if nf < 3 or min_sec <= 0:
        return np.zeros(0, dtype=bool)
    rms = np.sqrt(np.mean(audio[: nf * frame].reshape(nf, frame) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    quiet = db < float(np.percentile(db, 90)) - float(rel_db)
    need = max(1, int(round(min_sec / 0.02)))
    out = np.zeros(nf, dtype=bool)
    i = 0
    while i < nf:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < nf and quiet[j]:
            j += 1
        if j - i >= need:
            out[i:j] = True
        i = j
    return out


def _pause_center(mask: np.ndarray, center: int, radius: int, frame: int) -> int:
    """Middle sample of the paused run nearest ``center`` (-1: none).

    ``mask`` is a per-frame :func:`_pause_mask`; only runs overlapping
    ``center +- radius`` count.
    """
    if mask.size == 0 or frame <= 0:
        return -1
    f_lo = max(0, (center - radius) // frame)
    f_hi = min(mask.size, (center + radius) // frame + 1)
    best, best_d = -1, None
    i = f_lo
    while i < f_hi:
        if not mask[i]:
            i += 1
            continue
        a = i
        while a > 0 and mask[a - 1]:
            a -= 1
        b = i
        while b < mask.size and mask[b]:
            b += 1
        mid = (a + b) * frame // 2
        d = abs(mid - center)
        if best_d is None or d < best_d:
            best, best_d = mid, d
        i = b
    return best


def _quietest(audio: np.ndarray, center: int, radius: int, frame: int) -> int:
    """Sample index of the lowest-energy frame near ``center``."""
    lo = max(0, center - radius)
    hi = min(audio.size - frame, center + radius)
    if frame <= 0 or hi <= lo:
        return center
    seg = audio[lo : hi + frame].astype(np.float64) ** 2
    csum = np.concatenate(([0.0], np.cumsum(seg)))
    energy = csum[frame:] - csum[:-frame]
    return lo + int(np.argmin(energy[: hi - lo + 1])) + frame // 2


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        out = np.zeros_like(v)
        if out.size:
            out[0] = 1.0
        return out
    return v / n


def _band_energy_fingerprint(
    audio: np.ndarray,
    sample_rate: int,
    n_bands: int = 32,
) -> np.ndarray:
    """Cheap spectral fingerprint when WeSpeaker is unavailable."""
    if audio.size < 16:
        audio = np.pad(audio, (0, 16 - audio.size))
    # Hann-windowed magnitude spectrum → log band energies.
    window = np.hanning(audio.size).astype(np.float32)
    spec = np.abs(np.fft.rfft(audio * window))
    spec = np.maximum(spec, 1e-8)
    edges = np.linspace(0, spec.size, n_bands + 1, dtype=np.int32)
    bands = np.zeros(n_bands, dtype=np.float32)
    for i in range(n_bands):
        lo, hi = int(edges[i]), int(edges[i + 1])
        if hi <= lo:
            hi = min(lo + 1, spec.size)
        bands[i] = math.log(float(np.mean(spec[lo:hi])) + 1e-8)
    # Fold sample-rate cue so 16 kHz vs others don't collide silently.
    bands[-1] += math.log(float(sample_rate) / 16000.0 + 1.0)
    return _l2_normalize(bands)
