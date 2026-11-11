"""File runs decode M4A / AAC (PyAV) like WAV."""

from __future__ import annotations

import os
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

av = pytest.importorskip("av")

_MODEL = _ROOT / "models" / "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"


def _write_m4a(path: Path, pcm: np.ndarray, sr: int, channels: int = 2) -> None:
    """Encode float32 mono PCM as stereo AAC in an MP4 (.m4a) container."""
    layout = "stereo" if channels == 2 else "mono"
    with av.open(str(path), "w", format="mp4") as out:
        st = out.add_stream("aac", rate=sr, layout=layout)
        data = np.tile(pcm.astype(np.float32), (channels, 1))
        frame = av.AudioFrame.from_ndarray(data, format="fltp", layout=layout)
        frame.sample_rate = sr
        for packet in st.encode(frame):
            out.mux(packet)
        for packet in st.encode(None):
            out.mux(packet)


def test_m4a_decodes_to_mono_16k(tmp_path: Path) -> None:
    from zipformer_pipeline import SUPPORTED_AUDIO_SUFFIXES, load_audio_mono_16k

    assert ".m4a" in SUPPORTED_AUDIO_SUFFIXES
    sr = 44100
    t = np.arange(2 * sr) / sr
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    path = tmp_path / "tone.m4a"
    _write_m4a(path, tone, sr)
    pcm, meta = load_audio_mono_16k(path)
    assert meta["source_rate"] == sr
    assert meta["resampled"] is True
    assert meta["source_channels"] == 2
    assert abs(pcm.size - 2 * 16000) < 2048  # AAC priming / padding
    spec = np.abs(np.fft.rfft(pcm[4000:28000]))
    peak = np.argmax(spec) * 16000 / 24000
    assert abs(peak - 440) < 5


def test_unreadable_m4a_error_names_formats(tmp_path: Path) -> None:
    from zipformer_pipeline import load_audio_mono_16k

    bad = tmp_path / "broken.m4a"
    bad.write_bytes(b"not audio")
    with pytest.raises(ValueError, match="M4A"):
        load_audio_mono_16k(bad)


@pytest.mark.skipif(not (_MODEL / "test_wavs" / "1.wav").is_file(), reason="model missing")
def test_m4a_transcribes_like_wav(tmp_path: Path) -> None:
    import soundfile as sf

    from zipformer_pipeline import ZipformerRealtimePipeline

    wav = _MODEL / "test_wavs" / "1.wav"
    pcm, sr = sf.read(str(wav), dtype="float32")
    m4a = tmp_path / "1.m4a"
    _write_m4a(m4a, pcm, sr, channels=1)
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
