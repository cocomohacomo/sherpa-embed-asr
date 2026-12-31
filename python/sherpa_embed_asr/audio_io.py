"""Audio I/O shared by the package, the evaluation commands and the bench app.

Reading: :func:`decode_audio` (any file or bytes the C++ library decodes:
WAV / W64 / RF64 / AIFF, FLAC, MP3, Ogg Vorbis, CAF; M4A / AAC / WMA on
Windows; ``asr_audio_decode_*``, no LGPL / GPL decoder), :func:`read_audio`
(mono), :func:`read_wav` (stdlib ``wave``, integer PCM WAV, when the native
library is not there). Writing: :func:`write_wav` (16-bit PCM, stdlib).
Resampling: :func:`resample` (polyphase, else linear), :func:`resample_linear`
(plain linear on a named grid) and :class:`Resampler` (streaming, anti-aliased;
also ``sherpa_embed_asr.api.Resampler``). Scripts and the bench app use these
instead of their own copies.
"""

from __future__ import annotations

import struct
import wave
from pathlib import Path
from typing import Optional

import numpy as np

SAMPLE_RATE = 16000


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """PCM WAV (8/16/24/32-bit integer) → (mono float32 in [-1, 1), sample rate).

    Several channels are averaged. Float WAV and other formats are not read
    here (the ``wave`` module cannot); :func:`read_audio` reads them through
    the native library."""
    path = Path(path)
    file_size = path.stat().st_size
    if file_size < 12:
        raise ValueError(f"{path}: truncated WAV header")
    with path.open("rb") as header_file:
        riff_header = header_file.read(12)
    if riff_header[:4] == b"RIFF" and riff_header[8:12] == b"WAVE":
        declared_file_size = 8 + struct.unpack("<I", riff_header[4:8])[0]
        if declared_file_size > file_size:
            raise ValueError(
                f"{path}: truncated PCM frame data (RIFF declares "
                f"{declared_file_size} bytes; file has {file_size})"
            )
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.getnframes()
        raw = wf.readframes(frames)
    if sr <= 0:
        raise ValueError(f"{path}: invalid sample rate {sr}")
    if ch <= 0:
        raise ValueError(f"{path}: invalid channel count {ch}")
    if sw not in (1, 2, 3, 4):
        raise ValueError(f"{path}: unsupported {sw * 8}-bit PCM")
    frame_bytes = sw * ch
    expected_bytes = frames * frame_bytes
    if len(raw) != expected_bytes or len(raw) % frame_bytes:
        raise ValueError(
            f"{path}: truncated PCM frame data ({len(raw)} bytes; "
            f"expected {expected_bytes} bytes for {frames} frames)"
        )
    if sw == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 3:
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
        if rc == -5:
            raise FileNotFoundError(text)
        if "too long" in text and isinstance(source, (str, Path)) and hasattr(lib, "asr_audio_reader_open"):
            return _decode_long(source)
        raise AudioDecodeError(text, rc, lib.asr_error_name(rc).decode("ascii"))
    data = _owned_samples(lib, out, int(frames.value) * int(ch.value))
    return data.reshape(-1, max(1, int(ch.value))), int(sr.value), fmt.value.decode("ascii")


_MAX_LONG_SAMPLES = 1 << 31  # 8 GB of float32: beyond is not a meeting recording


def _decode_long(path: "str | Path") -> tuple[np.ndarray, int, str]:
    """A recording over the library's whole-file limit (1 GiB of samples), read
    block by block into one array that grows in place."""
    with AudioReader(path) as r:
        limit = _MAX_LONG_SAMPLES // r.channels
        data = np.empty((min(limit, max(r.frames, 1 << 20)), r.channels), dtype=np.float32)
        n = 0
        for b in r.blocks(1 << 16):
            if n + len(b) > limit:
                raise AudioDecodeError("audio too long", -7, "ASR_ERR_FORMAT")
            if n + len(b) > len(data):
                data.resize((min(limit, max(n + len(b), len(data) + len(data) // 4)), r.channels), refcheck=False)
            data[n: n + len(b)] = b
            n += len(b)
        data.resize((n, r.channels), refcheck=False)
        return data, r.sample_rate, r.format


class AudioReader:
    """An audio file block by block (asr_audio_reader_*): WAV / FLAC / MP3 / CAF
    are read from the file in place, so a long recording never sits whole in
    memory. Same kinds, samples and errors as :func:`decode_audio`; a cut-off
    file raises :class:`AudioDecodeError` at its end, after the frames that
    were there. ``frames`` is the stated length, or -1 when the file has none.
    One read is at most ``max_block_frames`` frames (64 MB of samples).
    Ogg Vorbis is decoded from its bytes held in memory (files up to 512 MB).
    M4A / AAC / WMA (Windows OS decoder) are opened, read and closed on one
    thread; a read from another thread raises.

        with AudioReader(path) as r:
            for block in r.blocks(16000):   # float32 frames × channels
                ...
    """

    _last_state, _last_counts = -1, (0, 0)

    def __init__(self, path: "str | Path") -> None:
        import ctypes

        lib = _decoder()
        if lib is None or not hasattr(lib, "asr_audio_reader_open"):
            raise RuntimeError("the native library (asr_audio_reader_open) is not available")
        self._lib = lib
        h = ctypes.c_void_p()
        ch, sr, n = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int64()
        fmt, err = ctypes.create_string_buffer(32), ctypes.create_string_buffer(512)
        rc = lib.asr_audio_reader_open(str(path).encode("utf-8"), ctypes.byref(h), ctypes.byref(ch), ctypes.byref(sr),
                                       ctypes.byref(n), fmt, len(fmt), err, len(err))
        if rc != 0:
            self._h = None
            self._raise(rc, err)
        self._h = h
        self.channels = max(1, int(ch.value))
        self.sample_rate = int(sr.value)
        self.frames = int(n.value)
        self.format = fmt.value.decode("ascii")
        self.max_block_frames = max(1, (64 << 20) // (4 * self.channels))

    def status(self) -> dict:
        """state "reading" / "ended" (the whole file, its end checks passed) /
        "failed", frames read so far, frames of silence put in for gaps the
        OS decoder reported."""
        import ctypes

        st, n, sil = ctypes.c_int32(), ctypes.c_int64(), ctypes.c_int64()
        if self._h is not None:
            self._lib.asr_audio_reader_status(self._h, ctypes.byref(st), ctypes.byref(n), ctypes.byref(sil))
        else:
            st.value = self._last_state
            n.value, sil.value = self._last_counts
        return {"state": {0: "reading", 1: "ended", 2: "failed"}.get(st.value, "closed"),
                "frames_read": int(n.value), "silence_frames": int(sil.value)}

    def _raise(self, rc: int, err) -> None:  # noqa: ANN001
        text = err.value.decode("utf-8", "replace")
        if rc == -5:
            raise FileNotFoundError(text)
        raise AudioDecodeError(text, rc, self._lib.asr_error_name(rc).decode("ascii"))

    def read(self, max_frames: int) -> np.ndarray:
        """Up to ``max_frames`` frames (float32 frames × channels); empty at the end."""
        import ctypes

        if self._h is None:
            raise ValueError("audio reader is closed")
        if max_frames <= 0:
            raise ValueError("max_frames must be positive")
        max_frames = min(int(max_frames), self.max_block_frames)  # one read is at most 64 MB of samples
        out = np.empty((int(max_frames), self.channels), dtype=np.float32)
        got, err = ctypes.c_int64(), ctypes.create_string_buffer(512)
        rc = self._lib.asr_audio_reader_read(self._h, out.ctypes.data, int(max_frames), ctypes.byref(got), err,
                                             len(err))
        if rc != 0:
            self._raise(rc, err)
        n = int(got.value)
        return out[:n] if n < max_frames else out

    def blocks(self, frames: int = 16000):  # noqa: ANN201
        """Blocks of ``frames`` frames (the last may be shorter) to the end."""
        while True:
            b = self.read(frames)
            if b.shape[0] == 0:
                return
            yield b

    def close(self) -> None:
        h = getattr(self, "_h", None)
        if h is not None:
            st = self.status()  # kept: status() still answers after close
            self._last_state = {"reading": 0, "ended": 1, "failed": 2}[st["state"]]
            self._last_counts = (st["frames_read"], st["silence_frames"])
            self._h = None
            self._lib.asr_audio_reader_close(h)

    def __enter__(self) -> "AudioReader":
        return self

    def __exit__(self, *exc) -> None:  # noqa: ANN002
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001 — interpreter shutdown
            pass


def iter_audio(path: "str | Path", frames: int = 16000):  # noqa: ANN201
    """(mono float32 block, sample rate) pairs of a file, block by block
    (:class:`AudioReader`); several channels are averaged as in :func:`read_audio`."""
    with AudioReader(path) as r:
        for b in r.blocks(frames):
            yield np.ascontiguousarray(b.mean(axis=1) if b.shape[1] > 1 else b[:, 0], dtype=np.float32), r.sample_rate


def _owned_samples(lib, out, n: int) -> np.ndarray:
    """The library's sample buffer as a float32 array without a copy: the
    buffer is freed (asr_buffer_free) when the last array viewing it goes."""
    import ctypes
    import weakref

    addr = ctypes.cast(out, ctypes.c_void_p).value
    if not addr:
        return np.zeros(0, np.float32)
    if n <= 0:
        lib.asr_buffer_free(out)
        return np.zeros(0, np.float32)
    try:
        holder = (ctypes.c_float * n).from_address(addr)
        weakref.finalize(holder, lib.asr_buffer_free, ctypes.c_void_p(addr))
    except BaseException:
        lib.asr_buffer_free(out)
        raise
    return np.frombuffer(holder, dtype=np.float32)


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
    return resample_linear(pcm, src_sr, dst_sr)


def resample_linear(pcm: np.ndarray, src_sr: int, dst_sr: int, *, grid: str = "time") -> np.ndarray:
    """Plain linear-interpolation resample (no low-pass). ``grid`` picks where the
    output samples fall, kept per caller so their outputs stay as they were:

    * ``"time"``: sample ``i`` at ``i / dst_sr`` seconds (:func:`resample` without scipy);
    * ``"ends"``: first and last input samples kept, evenly spaced between
      (live capture blocks);
    * ``"fraction"``: input and output both spread over ``[0, 1)`` (CER eval cache).
    """
    x = np.asarray(pcm)
    if grid == "ends":
        if src_sr == dst_sr or x.size == 0:
            return x.astype(np.float32)
        n = int(round(x.size * dst_sr / src_sr))
        pos = np.linspace(0, x.size - 1, n)
        return np.interp(pos, np.arange(x.size), x).astype(np.float32)
    if grid == "fraction":
        if src_sr == dst_sr or x.size == 0:
            return x.astype(np.float32, copy=False)
        n_out = max(1, int(round(x.size * float(dst_sr) / float(src_sr))))
        x_old = np.linspace(0.0, 1.0, num=x.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        return np.interp(x_new, x_old, x).astype(np.float32)
    if grid != "time":
        raise ValueError(f"unknown resample grid {grid!r}")
    x = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if src_sr == dst_sr or x.size == 0:
        return x
    duration = x.size / float(src_sr)
    n_out = max(1, int(round(duration * dst_sr)))
    x_old = np.arange(x.size, dtype=np.float64) / float(src_sr)
    x_new = np.arange(n_out, dtype=np.float64) / float(dst_sr)
    return np.interp(x_new, x_old, x).astype(np.float32)


MIN_SAMPLE_RATE, MAX_SAMPLE_RATE = 1000, 768000  # the native decoder's range


def check_sample_rate(value: object, name: str = "sample_rate") -> int:
    """An integral rate in 1 kHz to 768 kHz (what the native decoder reads);
    anything else raises ValueError before a filter is sized by it."""
    bad = ValueError(f"invalid {name} {value!r}; expected an integer from {MIN_SAMPLE_RATE} to {MAX_SAMPLE_RATE} Hz")
    if isinstance(value, bool):
        raise bad
    try:
        rate = int(value)  # type: ignore[call-overload]
    except (TypeError, ValueError, OverflowError) as exc:
        raise bad from exc
    if rate != value or not MIN_SAMPLE_RATE <= rate <= MAX_SAMPLE_RATE:
        raise bad
    return rate


class Resampler:
    """Streaming resampler to 16 kHz: anti-alias low-pass (windowed sinc) and
    linear interpolation, with state carried between chunks so a stream cut
    into any chunk sizes gives the same samples (no clicks at chunk joins)."""

    def __init__(self, src_rate: int, dst_rate: int = SAMPLE_RATE) -> None:
        self.src_rate = check_sample_rate(src_rate, "sample_rate")
        self.dst_rate = check_sample_rate(dst_rate, "dst_rate")
        self._step = self.src_rate / self.dst_rate
        self._pos = 0.0
        self._last = np.zeros(0, dtype=np.float32)
        self._h: Optional[np.ndarray] = None
        self._delay = 0
        self._flushed = False
        if self.src_rate > self.dst_rate:
            fc = 0.45 * self.dst_rate / self.src_rate
            n = 2 * int(np.ceil(4.0 / fc)) + 1
            k = np.arange(n) - (n - 1) / 2.0
            h = 2.0 * fc * np.sinc(2.0 * fc * k) * np.hamming(n)
            self._h = (h / h.sum()).astype(np.float32)
            self._delay = (n - 1) // 2
            self._hist = np.zeros(n - 1, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self._flushed:
            raise RuntimeError("resampler has been flushed")
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return np.zeros(0, dtype=np.float32)
        if self.src_rate == self.dst_rate:
            return x
        if self._h is not None:
            buf = np.concatenate([self._hist, x])
            self._hist = buf[-(len(self._h) - 1):]
            x = np.convolve(buf, self._h, mode="valid").astype(np.float32)
        data = np.concatenate([self._last, x])
        last = data.size - 1
        available = last - self._delay
        ts = (np.arange(self._pos, available + 1e-9, self._step)
              if self._pos <= available else np.zeros(0))
        out = np.interp(ts + self._delay, np.arange(data.size), data).astype(np.float32)
        self._pos = self._pos + len(ts) * self._step - last
        self._last = data[-1:]
        return out

    def flush(self) -> np.ndarray:
        """Return delayed tail samples and finish this stream.

        A centred linear-phase FIR needs future input to compensate its group
        delay. Streaming calls hold back that tail; flush pads the filter with
        zeros and emits the remaining samples. Calling flush twice is harmless.
        """
        if self._flushed:
            return np.zeros(0, dtype=np.float32)
        self._flushed = True
        if self._delay <= 0:
            return np.zeros(0, dtype=np.float32)
        self._flushed = False
        try:
            return self(np.zeros(self._delay, dtype=np.float32))
        finally:
            self._flushed = True


def read_wav_mono(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """16-bit PCM WAV → mono float32 at ``sample_rate`` (resampled if needed)."""
    pcm, sr = read_wav(path)
    return resample(pcm, sr, sample_rate)


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE, *, exact: bool = False) -> None:
    """float32 (frames,) or (frames, channels) → 16-bit PCM WAV (clipped).

    ``exact``: the conversion other WAV writers use (``floor(x * 32768)``, what a
    16-bit reader maps back to the same float), for caches compared with older
    runs; the default keeps this function's earlier ``x * 32767`` truncation.
    Missing parent folders are created."""
    pcm = np.asarray(audio)
    if exact or pcm.dtype != np.float64:
        pcm = pcm.astype(np.float32, copy=False)
    channels = 1 if pcm.ndim == 1 else int(pcm.shape[1])
    if exact:
        ints = np.clip(np.floor(pcm.astype(np.float64) * 32768.0), -32768, 32767).astype("<i2")
    else:
        ints = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(np.ascontiguousarray(ints).tobytes())
