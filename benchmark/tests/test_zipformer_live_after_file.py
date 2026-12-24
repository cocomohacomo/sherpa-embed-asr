"""Regression: file transcription must not break realtime live finals."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_BENCH = _ROOT / "benchmark"
_PY = _ROOT / "python"
sys.path[:] = [
    p
    for p in sys.path
    if "whisper-suite" not in p.replace("\\", "/")
]
for _p in (_BENCH, _PY, _ROOT):
    text = str(_p)
    if text in sys.path:
        sys.path.remove(text)
    sys.path.insert(0, text)

os.environ.setdefault("SHERPA_EMBED_ASR_ROOT", str(_ROOT))
os.environ.setdefault("WDS_INSTALL_ROOT", str(_ROOT))

_WAV = _ROOT / "testdata" / "fixtures" / "ja_synth_5s.wav"


@pytest.mark.skipif(not _WAV.is_file(), reason="fixture wav missing")
def test_live_works_after_file_transcription() -> None:
    """``transcribe_file`` used to leave a local on_event; live then got 0 segs."""
    try:
        from sherpa_embed_asr.dll_guard import ensure_native_isolation

        ensure_native_isolation()
    except Exception:  # noqa: BLE001
        pass

    from whisper_diarization_suite.live import LiveTranscriber
    from zipformer_pipeline import ZipformerRealtimePipeline, load_audio_mono_16k

    pcm, _ = load_audio_mono_16k(_WAV)
    pipe = ZipformerRealtimePipeline(device="CPU", root=_ROOT)
    pipe.start_warmup().result(timeout=180)
    assert pipe.ready

    file_result = pipe.transcribe_file(_WAV)
    assert file_result.text.strip(), "file path should yield text"
    assert pipe.streaming_engine is not None
    assert pipe.streaming_engine.on_event == pipe._on_live_event

    class _FakeStream:
        def __init__(self) -> None:
            self.done = threading.Event()

        def frames(self, stop: threading.Event):
            try:
                chunk = 1600
                for i in range(0, len(pcm), chunk):
                    if stop.is_set():
                        break
                    yield pcm[i : i + chunk]
                    time.sleep(0.002)
            finally:
                self.done.set()

    stream = _FakeStream()
    live = LiveTranscriber(pipe, stream=stream)
    live.start()
    assert stream.done.wait(60)
    live.stop()
    assert live.result().text.strip(), "live after file must still emit finals"
