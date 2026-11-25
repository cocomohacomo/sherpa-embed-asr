"""Audio I/O shared by the package, the evaluation commands and the bench app.

Reading: :func:`decode_audio` (any file or bytes the C++ library decodes:
WAV / W64 / RF64 / AIFF, FLAC, MP3, Ogg Vorbis, CAF; M4A / AAC / WMA on
Windows; ``asr_audio_decode_*``, no LGPL / GPL decoder), :func:`read_audio`
(mono), :func:`read_wav` (stdlib ``wave``, integer PCM WAV, when the native
library is not there). Writing: :func:`write_wav` (16-bit PCM, stdlib).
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
    the native library."""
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


class AudioDecodeError(ValueError):
    """The native decoder could not read the audio: ``code`` is its AsrErrorCode
    (``code_name`` "ASR_ERR_UNSUPPORTED" for a codec this platform cannot decode)."""

    def __init__(self, message: str, code: int = -1, code_name: str = "ASR_ERR_FAILED") -> None:
        super().__init__(message)
        self.code = int(code)
        self.code_name = code_name


def _decoder():
    try:
        from .native_abi import find_library, load_library

        path = find_library()
        lib = load_library(path) if path else None
    except Exception:  # noqa: BLE001 - no native library
        return None
    return lib if lib is not None and hasattr(lib, "asr_audio_decode_file") else None


def native_decoder_available() -> bool:
    return _decoder() is not None


def decode_audio(source: "str | Path | bytes") -> tuple[np.ndarray, int, str]:
    """A file path or the file's bytes → (float32 frames × channels, sample rate,
    format name). Raises FileNotFoundError, :class:`AudioDecodeError`, or
    RuntimeError when the native library is not there."""
    import ctypes

    lib = _decoder()
    if lib is None:
        raise RuntimeError("the native library (asr_audio_decode_file) is not available")
    out = ctypes.POINTER(ctypes.c_float)()
    frames, ch, sr = ctypes.c_int64(), ctypes.c_int32(), ctypes.c_int32()
    fmt, err = ctypes.create_string_buffer(32), ctypes.create_string_buffer(512)
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
        buf = ctypes.create_string_buffer(raw, len(raw))
        rc = lib.asr_audio_decode_memory(buf, len(raw), ctypes.byref(out), ctypes.byref(frames), ctypes.byref(ch),
                                         ctypes.byref(sr), fmt, len(fmt), err, len(err))
    else:
        rc = lib.asr_audio_decode_file(str(source).encode("utf-8"), ctypes.byref(out), ctypes.byref(frames),
                                       ctypes.byref(ch), ctypes.byref(sr), fmt, len(fmt), err, len(err))
    if rc != 0:
        text = err.value.decode("utf-8", "replace")
        if rc == -5:  # ASR_ERR_NOT_FOUND
            raise FileNotFoundError(text)
        raise AudioDecodeError(text, rc, lib.asr_error_name(rc).decode("ascii"))
    try:
        n = int(frames.value) * int(ch.value)
        data = np.ctypeslib.as_array(out, shape=(n,)).copy() if n else np.zeros(0, np.float32)
    finally:
        lib.asr_buffer_free(out)
    return data.reshape(-1, max(1, int(ch.value))), int(sr.value), fmt.value.decode("ascii")


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Any audio file → (mono float32, sample rate): the native decoder (WAV, FLAC,
    MP3, Ogg Vorbis, AIFF, CAF …), else :func:`read_wav` (integer PCM WAV).
    Several channels are averaged."""
    if _decoder() is not None:
        data, sr, _fmt = decode_audio(path)
        return np.ascontiguousarray(data.mean(axis=1) if data.shape[1] > 1 else data[:, 0], dtype=np.float32), sr
    try:
        return read_wav(path)
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"{path}: cannot read audio: {exc} (other formats need the native library)") from exc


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


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE, *, exact: bool = False) -> None:
    """float32 (frames,) or (frames, channels) → 16-bit PCM WAV (clipped).

    ``exact``: the conversion other WAV writers use (``floor(x * 32768)``, what a
    16-bit reader maps back to the same float), for caches compared with older
    runs; the default keeps this function's earlier ``x * 32767`` truncation."""
    pcm = np.asarray(audio, dtype=np.float32)
    channels = 1 if pcm.ndim == 1 else int(pcm.shape[1])
    if exact:
        ints = np.clip(np.floor(pcm.astype(np.float64) * 32768.0), -32768, 32767).astype("<i2")
    else:
        ints = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(np.ascontiguousarray(ints).tobytes())
