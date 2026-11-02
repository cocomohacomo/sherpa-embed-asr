"""WAV I/O shared by the evaluation commands (stdlib ``wave`` + NumPy).

One reader for every eval path (harness / cer / der / journal recovery /
scripts) instead of one copy per module: 16-bit PCM, any channel count
(down-mixed), optional resampling to the engine rate.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """16-bit PCM WAV → (mono float32 in [-1, 1), sample rate)."""
    path = Path(path)
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = max(1, wf.getnchannels())
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"{path}: expected 16-bit PCM, got {sw * 8}-bit")
    # A truncated last frame would make frombuffer / reshape fail.
    usable = len(raw) - len(raw) % (2 * ch)
    pcm = np.frombuffer(raw[:usable], dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, int(sr)


def resample(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Mono resample (scipy polyphase when installed, else linear)."""
    pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if src_sr == dst_sr or pcm.size == 0:
        return pcm
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError(f"invalid sample rates {src_sr} → {dst_sr}")
    try:
        from math import gcd

        from scipy.signal import resample_poly  # type: ignore

        g = gcd(int(src_sr), int(dst_sr))
        return resample_poly(pcm.astype(np.float64), dst_sr // g, src_sr // g).astype(np.float32)
    except ImportError:
        pass
    duration = pcm.size / float(src_sr)
    n_out = max(1, int(round(duration * dst_sr)))
    x_old = np.arange(pcm.size, dtype=np.float64) / float(src_sr)
    x_new = np.arange(n_out, dtype=np.float64) / float(dst_sr)
    return np.interp(x_new, x_old, pcm).astype(np.float32)


def read_wav_mono(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """16-bit PCM WAV → mono float32 at ``sample_rate`` (resampled if needed)."""
    pcm, sr = read_wav(path)
    return resample(pcm, sr, sample_rate)


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Mono float32 → 16-bit PCM WAV (clipped)."""
    pcm = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    ints = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(ints.tobytes())
