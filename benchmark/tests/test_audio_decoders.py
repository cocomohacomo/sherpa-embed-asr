"""benchmark/audio_decoders.py: WAV with numpy, other formats with the OS decoder.

The distribution ships no FFmpeg / libsndfile, so file runs must work without soundfile and av.
"""

from __future__ import annotations

import builtins
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT / "benchmark", _ROOT / "python", _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.environ.setdefault("SHERPA_EMBED_ASR_ROOT", str(_ROOT))
os.environ.setdefault("WDS_INSTALL_ROOT", str(_ROOT))

from audio_decoders import read_wav  # noqa: E402

_PCM, _FLOAT = 0x0001, 0x0003
_EXT_TAIL = bytes.fromhex("000000001000800000aa00389b71")


def _wav_bytes(samples: np.ndarray, rate: int, tag: int, bits: int, *, extensible: bool = False,
               rf64: bool = False, extra_chunk: bool = True) -> bytes:
    """samples: float (frames, channels) in [-1, 1)."""
    frames, channels = samples.shape
    if tag == _FLOAT:
        payload = samples.astype("<f4" if bits == 32 else "<f8").tobytes()
    elif bits == 8:
        payload = np.clip(np.round(samples * 128 + 128), 0, 255).astype(np.uint8).tobytes()
    elif bits == 16:
        payload = np.round(samples * 32767).astype("<i2").tobytes()
    elif bits == 24:
        v = np.round(samples * (2**23 - 1)).astype(np.int32).reshape(-1)
        b = np.stack([v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF], axis=1).astype(np.uint8)
        payload = b.tobytes()
    else:
        payload = np.round(samples * (2**31 - 1)).astype("<i4").tobytes()
    align = channels * bits // 8
    if extensible:
        fmt = struct.pack("<HHIIHHHHI", 0xFFFE, channels, rate, rate * align, align, bits, 22, bits, 0)
        fmt += struct.pack("<H", tag) + _EXT_TAIL
    else:
        fmt = struct.pack("<HHIIHH", tag, channels, rate, rate * align, align, bits)
    chunks = b"fmt " + struct.pack("<I", len(fmt)) + fmt
    if extra_chunk:  # odd-sized chunk before data: pad byte handling
        chunks += b"LIST" + struct.pack("<I", 3) + b"abc\x00"
    if rf64:
        ds64 = struct.pack("<QQQI", 0, len(payload), frames, 0)
        body = b"WAVE" + b"ds64" + struct.pack("<I", len(ds64)) + ds64 + chunks
        body += b"data" + struct.pack("<I", 0xFFFFFFFF) + payload
        return b"RF64" + struct.pack("<I", 0xFFFFFFFF) + body
    body = b"WAVE" + chunks + b"data" + struct.pack("<I", len(payload)) + payload
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _tone(rate: int, seconds: float = 0.5, channels: int = 2) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    left = 0.5 * np.sin(2 * np.pi * 440 * t)
    cols = [left, -0.25 * np.sin(2 * np.pi * 220 * t)][:channels]
    return np.stack(cols, axis=1)


@pytest.mark.parametrize(
    ("tag", "bits", "tol"),
    [(_PCM, 8, 1 / 64), (_PCM, 16, 1e-4), (_PCM, 24, 1e-6), (_PCM, 32, 1e-6), (_FLOAT, 32, 1e-7), (_FLOAT, 64, 1e-7)],
)
@pytest.mark.parametrize("extensible", [False, True])
def test_read_wav_formats(tmp_path: Path, tag: int, bits: int, tol: float, extensible: bool) -> None:
    src = _tone(22050)
    path = tmp_path / "x.wav"
    path.write_bytes(_wav_bytes(src, 22050, tag, bits, extensible=extensible))
    frames, rate, fmt = read_wav(path)
    assert (rate, fmt, frames.dtype, frames.shape) == (22050, "WAV", np.float32, src.shape)
    assert np.max(np.abs(frames - src)) < tol


def test_read_rf64(tmp_path: Path) -> None:
    src = _tone(16000, channels=1)
    path = tmp_path / "x.rf64"
    path.write_bytes(_wav_bytes(src, 16000, _PCM, 16, rf64=True))
    frames, rate, _ = read_wav(path)
    assert rate == 16000 and frames.shape == src.shape


def test_read_wav_rejects_non_wav(tmp_path: Path) -> None:
    bad = tmp_path / "x.wav"
    bad.write_bytes(b"not audio at all")
    with pytest.raises(ValueError):
        read_wav(bad)


@pytest.fixture
def no_optional_codecs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The distribution: no soundfile, no av, no ffmpeg on PATH."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name in ("soundfile", "av"):
            raise ImportError(f"{name} is not shipped")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setenv("PATH", "")


def test_wav_loads_without_soundfile(tmp_path: Path, no_optional_codecs: None) -> None:
    from zipformer_pipeline import load_audio_channels_16k, load_audio_mono_16k

    src = _tone(44100, seconds=1.0)
    path = tmp_path / "stereo24.wav"
    path.write_bytes(_wav_bytes(src, 44100, _PCM, 24, extensible=True))
    pcm, meta = load_audio_mono_16k(path)
    assert meta["source_rate"] == 44100 and meta["source_channels"] == 2 and meta["resampled"]
    assert abs(pcm.size - 16000) < 32
    multi, mmeta = load_audio_channels_16k(path)
    assert multi.ndim == 2 and multi.shape[1] == 2 and mmeta["source_channels"] == 2


@pytest.mark.skipif(sys.platform in ("win32", "darwin"), reason="the OS decoder would read it")
def test_unreadable_m4a_error_names_formats(tmp_path: Path, no_optional_codecs: None) -> None:
    from zipformer_pipeline import load_audio_mono_16k

    bad = tmp_path / "broken.m4a"
    bad.write_bytes(b"not audio")
    with pytest.raises(ValueError, match="M4A") as err:
        load_audio_mono_16k(bad)
    assert "ffmpeg" in str(err.value)


@pytest.mark.skipif(sys.platform != "win32", reason="Media Foundation is Windows only")
def test_media_foundation_reads_wav_like_numpy(tmp_path: Path) -> None:
    from audio_decoders import read_with_media_foundation

    src = _tone(44100, seconds=1.0)
    path = tmp_path / "x.wav"
    path.write_bytes(_wav_bytes(src, 44100, _PCM, 16, extra_chunk=False))
    frames, rate, codec = read_with_media_foundation(path)
    assert (rate, frames.shape[1], codec) == (44100, 2, "PCM")
    assert abs(frames.shape[0] - src.shape[0]) <= 1024
    n = min(frames.shape[0], src.shape[0])
    assert np.max(np.abs(frames[:n] - src[:n])) < 1e-3


@pytest.mark.skipif(sys.platform != "win32", reason="Media Foundation is Windows only")
def test_media_foundation_decodes_m4a(tmp_path: Path) -> None:
    av = pytest.importorskip("av")  # only to make the test file; the bench does not need it
    from audio_decoders import read_with_media_foundation

    rate = 44100
    tone = _tone(rate, seconds=2.0, channels=1)[:, 0].astype(np.float32)
    path = tmp_path / "tone.m4a"
    with av.open(str(path), "w", format="mp4") as out:
        st = out.add_stream("aac", rate=rate, layout="stereo")
        frame = av.AudioFrame.from_ndarray(np.tile(tone, (2, 1)), format="fltp", layout="stereo")
        frame.sample_rate = rate
        for packet in st.encode(frame):
            out.mux(packet)
        for packet in st.encode(None):
            out.mux(packet)
    frames, got_rate, codec = read_with_media_foundation(path)
    assert (got_rate, frames.shape[1], codec) == (rate, 2, "AAC")
    spec = np.abs(np.fft.rfft(frames[rate // 4: rate // 4 + rate, 0]))
    assert abs(np.argmax(spec) - 440) < 5
