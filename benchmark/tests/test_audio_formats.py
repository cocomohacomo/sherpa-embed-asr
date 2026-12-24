"""File runs decode every offered format (the C++ library; M4A / AAC through the OS on
Windows or the user's ffmpeg elsewhere) like WAV."""

from __future__ import annotations

import os
import shutil
import subprocess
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

from sherpa_embed_asr.audio_io import native_decoder_available, write_wav  # noqa: E402
from sherpa_embed_asr.install_root import asr_model_dir  # noqa: E402

_MODEL = asr_model_dir(_ROOT)
_FFMPEG = shutil.which("ffmpeg")
needs_native = pytest.mark.skipif(not native_decoder_available(), reason="native library not built")
needs_ffmpeg = pytest.mark.skipif(_FFMPEG is None, reason="ffmpeg (test fixture encoder) not on PATH")


def _encode(src: Path, dst: Path, *args: str) -> None:
    subprocess.run([_FFMPEG, "-nostdin", "-v", "error", "-y", "-i", str(src), *args, str(dst)], check=True)


def _tone(tmp_path: Path, sr: int = 44100, channels: int = 2) -> tuple[Path, np.ndarray]:
    t = np.arange(2 * sr) / sr
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    wav = tmp_path / "source.wav"
    write_wav(wav, np.stack([tone] * channels, axis=1) if channels > 1 else tone, sr, exact=True)
    return wav, tone


def _peak_hz(pcm: np.ndarray) -> float:
    spec = np.abs(np.fft.rfft(pcm[4000:28000]))
    return float(np.argmax(spec) * 16000 / 24000)


@needs_native
@needs_ffmpeg
@pytest.mark.parametrize("ext,args,fmt", [
    ("wav", ("-c:a", "pcm_s24le"), "WAV"), ("flac", (), "FLAC"), ("mp3", ("-c:a", "libmp3lame"), "MP3"),
    ("ogg", ("-c:a", "libvorbis"), "OGG"), ("aiff", (), "AIFF"), ("caf", ("-c:a", "pcm_s16be"), "CAF"),
    ("w64", (), "W64"),
])
def test_formats_decode_to_mono_16k(tmp_path: Path, ext: str, args: tuple, fmt: str) -> None:
    from zipformer_pipeline import SUPPORTED_AUDIO_SUFFIXES, load_audio_mono_16k

    assert f".{ext}" in SUPPORTED_AUDIO_SUFFIXES
    wav, _tone_pcm = _tone(tmp_path)
    path = tmp_path / f"tone.{ext}"
    _encode(wav, path, *args)
    pcm, meta = load_audio_mono_16k(path)
    assert meta["format"] == fmt and meta["source_rate"] == 44100 and meta["source_channels"] == 2
    assert meta["resampled"] is True
    assert abs(pcm.size - 2 * 16000) < 2048  # MP3 / Vorbis priming / padding
    assert abs(_peak_hz(pcm) - 440) < 5


@needs_ffmpeg
def test_m4a_decodes_to_mono_16k(tmp_path: Path) -> None:
    """Windows: Media Foundation (the library); elsewhere: the user's ffmpeg (never shipped)."""
    from zipformer_pipeline import SUPPORTED_AUDIO_SUFFIXES, load_audio_mono_16k

    assert ".m4a" in SUPPORTED_AUDIO_SUFFIXES
    wav, _ = _tone(tmp_path)
    path = tmp_path / "tone.m4a"
    _encode(wav, path, "-c:a", "aac", "-b:a", "96k")
    pcm, meta = load_audio_mono_16k(path)
    assert meta["format"] == "AAC" and meta["resampled"] is True
    if shutil.which("ffprobe") or sys.platform == "win32":
        assert meta["source_rate"] == 44100 and meta["source_channels"] == 2
    assert abs(pcm.size - 2 * 16000) < 2048  # AAC priming / padding
    assert abs(_peak_hz(pcm) - 440) < 5


@needs_native
def test_multichannel_files_keep_their_channels(tmp_path: Path) -> None:
    from zipformer_pipeline import load_audio_channels_16k

    wav, _ = _tone(tmp_path, sr=48000, channels=2)
    pcm, meta = load_audio_channels_16k(wav)
    assert pcm.shape[1] == 2 and meta["source_channels"] == 2 and abs(pcm.shape[0] - 32000) < 8


def test_unreadable_m4a_error_names_formats(tmp_path: Path) -> None:
    from zipformer_pipeline import load_audio_mono_16k

    bad = tmp_path / "broken.m4a"
    bad.write_bytes(b"not audio")
    with pytest.raises(ValueError, match="M4A"):
        load_audio_mono_16k(bad)


@needs_ffmpeg
@pytest.mark.skipif(not (_MODEL / "test_wavs" / "1.wav").is_file(), reason="model missing")
def test_m4a_transcribes_like_wav(tmp_path: Path) -> None:
    from zipformer_pipeline import ZipformerRealtimePipeline

    wav = _MODEL / "test_wavs" / "1.wav"
    m4a = tmp_path / "1.m4a"
    _encode(wav, m4a, "-c:a", "aac", "-b:a", "128k")
    pipe = ZipformerRealtimePipeline(device="CPU", root=_ROOT, enable_diarization=False)
    pipe.start_warmup().result(timeout=180)
    # the audio path is under test, not the punctuation: a slightly different
    # VAD cut changes a mark (気象庁は？ / 気象庁は、) without changing the words
    import re

    a = re.sub(r"[、。？！]", "", pipe.transcribe_file(wav).text)
    b = re.sub(r"[、。？！]", "", pipe.transcribe_file(m4a).text)
    assert a and b
    same = sum(x == y for x, y in zip(a, b)) / max(len(a), len(b))
    assert same > 0.9, (a, b)
