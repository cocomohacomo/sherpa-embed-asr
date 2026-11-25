"""▶ on each final: the span of the file / live audio as a WAV."""

from __future__ import annotations

import io
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from whisper_diarization_suite.benchmark.engine import BusyError, EngineHost, wav_clip, write_wav


def _read(data: bytes) -> tuple[int, np.ndarray]:
    with wave.open(io.BytesIO(data)) as w:
        assert w.getnchannels() == 1 and w.getframerate() == 16000
        return w.getnframes(), np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


def test_clip_picks_the_span_and_the_channel(tmp_path: Path) -> None:
    n = 16000 * 4
    x = np.zeros((n, 2), np.float32)
    x[16000:32000, 0] = 0.5   # channel 0 speaks at 1–2 s
    x[32000:48000, 1] = -0.5  # channel 1 speaks at 2–3 s
    path = tmp_path / "a.wav"
    write_wav(path, x)
    frames, pcm = _read(wav_clip(path, 1.0, 2.0, channel=0, pad=0.0))
    assert frames == 16000 and pcm.min() > 16000
    _, pcm1 = _read(wav_clip(path, 1.0, 2.0, channel=1, pad=0.0))
    assert np.abs(pcm1).max() == 0
    frames, _ = _read(wav_clip(path, 3.9, 9.0))  # past the end: what there is
    assert frames == 4 * 16000 - int(3.75 * 16000)  # from 3.75 s (pad) to the end
    with pytest.raises(BusyError):
        wav_clip(path, 10.0, 11.0)


def test_clip_reads_a_wav_being_written(tmp_path: Path) -> None:
    """Live: the recording is still open (LiveTranscriber writes it frame by frame)."""
    path = tmp_path / "live.wav"
    w = wave.open(str(path), "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(16000)
    w.writeframes((np.ones(32000) * 1000).astype("<i2").tobytes())
    try:
        frames, _ = _read(wav_clip(path, 0.5, 1.5, pad=0.0))
        assert frames == 16000
    finally:
        w.close()


class _Pipe:
    def __init__(self, device: str = "CPU") -> None:
        self.ready = False
        self.loading = False
        self.asr_device = device
        self.on_diagnostic = None
        self.warmup_breakdown: dict = {}
        from whisper_diarization_suite.timing import StageTimes

        self.stats = StageTimes()

    def start_warmup(self):  # noqa: ANN202
        from concurrent.futures import Future

        f: Future[float] = Future()
        self.ready = True
        f.set_result(0.0)
        return f

    def transcribe_file(self, path: Path):  # noqa: ANN201
        from whisper_diarization_suite.types import TranscriptResult, TranscriptSegment

        seg = TranscriptSegment(start=0.5, end=1.0, text="あ", speaker=None)
        return TranscriptResult(segments=[seg], audio_seconds=2.0, processing_seconds=0.1, text="あ")

    def close(self, timeout: float = 30.0) -> None:
        self.ready = False


def test_host_keeps_the_file_audio_for_playback(tmp_path: Path) -> None:
    from sherpa_embed_asr.audio_io import write_wav

    src = tmp_path / "upload.wav"
    write_wav(src, np.sin(np.arange(32000) / 10.0).astype(np.float32) * 0.3, 16000)
    host = EngineHost(pipeline_factory=_Pipe, system_info=dict)
    try:
        host.load("CPU")
        deadline = time.monotonic() + 5
        while not host.state()["engine"]["ready"] and time.monotonic() < deadline:
            time.sleep(0.02)
        with pytest.raises(BusyError):
            host.audio_clip("file", 0.5, 1.0)  # nothing yet
        host.start_file(src, "upload.wav")
        while host.state()["file"]["state"] == "running" and time.monotonic() < deadline:
            time.sleep(0.02)
        frames, pcm = _read(host.audio_clip("file", 0.5, 1.0))
        assert abs(frames - 0.8 * 16000) <= 2 and np.abs(pcm).max() > 1000
        assert not src.exists()  # the upload itself is still removed
        with pytest.raises(ValueError):
            host.audio_clip("file", 2.0, 1.0)
    finally:
        host.close()


def test_host_plays_back_the_live_session_while_it_runs_and_after() -> None:
    from tests.test_benchmark import _FakeStream, _host, _ready, _wait

    host = _ready(_host(live_stream_factory=lambda device: _FakeStream(seconds=6.0)))
    try:
        host.start_live()
        _wait(lambda: host.live_state(0, 0).get("segments"))
        frames, pcm = _read(host.audio_clip("live", 0.5, 1.5))  # still recording
        assert abs(frames - 1.3 * 16000) <= 2 and np.abs(pcm).max() > 0
        host.stop_live()
        _wait(lambda: host.live_state(0, 0)["state"] in ("done", "failed"))
        frames, _ = _read(host.audio_clip("live", 0.2, 1.2))  # the stopped session still plays
        assert abs(frames - 1.3 * 16000) <= 2
    finally:
        host.close()


def test_recording_failure_does_not_stop_the_transcription(tmp_path: Path) -> None:
    """Disk full / folder gone: the recording stops, the finals keep coming."""
    from tests.test_benchmark import _FakeStream, _pipeline
    from whisper_diarization_suite.live import LiveTranscriber

    reasons: list[str] = []
    p = _pipeline()
    p.start_warmup().result(timeout=10)
    live = LiveTranscriber(p, record_path=tmp_path / "gone" / "mic.wav", stream=_FakeStream(seconds=3.0),
                           on_record_failed=reasons.append)
    live.start()
    deadline = time.monotonic() + 10
    while not live.result().segments and time.monotonic() < deadline:
        time.sleep(0.05)
    live.stop()
    assert live.result().segments and reasons and "録音" in reasons[0]

    # the disk runs low while recording: stops by itself, transcription goes on
    reasons.clear()
    p2 = _pipeline()
    p2.start_warmup().result(timeout=10)
    live = LiveTranscriber(p2, record_path=tmp_path / "mic.wav", stream=_FakeStream(seconds=30.0),
                           on_record_failed=reasons.append, record_min_free_mb=1e12)
    live._record_checked = -100.0
    live.start()
    deadline = time.monotonic() + 10
    while not (reasons and live.result().segments) and time.monotonic() < deadline:
        time.sleep(0.05)
    live.stop()
    assert reasons and "空き" in reasons[0] and live.result().segments
