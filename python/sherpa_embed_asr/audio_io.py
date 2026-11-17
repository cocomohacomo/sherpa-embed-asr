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
    """PCM WAV (8/16/24/32-bit integer) → (mono float32 in [-1, 1), sample rate).

    Several channels are averaged. Float WAV and other formats are not read
    here (the ``wave`` module cannot); :func:`read_audio` reads them through
    ``soundfile`` when that package is installed."""
    path = Path(path)
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = max(1, wf.getnchannels())
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw not in (1, 2, 3, 4):
        raise ValueError(f"{path}: unsupported {sw * 8}-bit PCM")
    # A truncated last frame would make frombuffer / reshape fail.
    usable = len(raw) - len(raw) % (sw * ch)
    raw = raw[:usable]
    if sw == 1:  # unsigned 8-bit
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 3:  # little-endian 24-bit: sign-extend into int32
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        pcm = v.astype(np.float32) / float(1 << 23)
    else:
        pcm = (np.frombuffer(raw, dtype="<i4").astype(np.float64) / float(1 << 31)).astype(np.float32)
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, int(sr)


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Any audio file → (mono float32, sample rate): ``soundfile`` (FLAC, OGG,
    float WAV, …) when installed, else :func:`read_wav` (integer PCM WAV)."""
    try:
        import soundfile  # type: ignore
    except ImportError:
        soundfile = None
    if soundfile is not None:
        try:
            data, sr = soundfile.read(str(path), dtype="float32", always_2d=True)
            return np.ascontiguousarray(data.mean(axis=1), dtype=np.float32), int(sr)
        except Exception:  # noqa: BLE001 — fall back to the wave module
            pass
    try:
        return read_wav(path)
    except (wave.Error, EOFError) as exc:
        hint = "" if soundfile is not None else " (pip install soundfile to read other formats)"
        raise ValueError(f"{path}: cannot read audio: {exc}{hint}") from exc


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
