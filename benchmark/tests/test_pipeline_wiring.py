"""File ↔ live wiring: on_event restore, emit_partials, EngineHost path."""

from __future__ import annotations

import os
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Iterator

import numpy as np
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

from whisper_diarization_suite.benchmark.engine import EngineHost
from whisper_diarization_suite.live import LiveTranscriber
from whisper_diarization_suite.timing import StageTimes
from whisper_diarization_suite.types import TranscriptResult, TranscriptSegment
from zipformer_pipeline import ZipformerRealtimePipeline

_RATE = 16000


class _Cfg:
    def __init__(self) -> None:
        self.emit_partials = True


class _Engine:
    def __init__(self, on_event: Any) -> None:
        self.on_event = on_event
        self.config = _Cfg()
        self.metrics = type(
            "M",
            (),
            {
                "clear_run": lambda self: None,
                "samples": [],
                "audio_sec_total": 0.0,
                "wall_sec_total": 0.0,
                "diarization_wall_sec": 0.0,
                "punctuation_wall_sec": 0.0,
            },
        )()
        self.reset_calls = 0
        self.push_calls = 0
        self.flush_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def push_pcm(self, frame: np.ndarray) -> None:
        self.push_calls += 1
        del frame

    def flush(self) -> None:
        self.flush_calls += 1


def test_prepare_live_rebinds_on_event_and_restores_partials(monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = ZipformerRealtimePipeline(device="CPU", root=_ROOT)
    pipe.ready = True
    eng = _Engine(on_event=None)
    pipe.streaming_engine = eng
    # a file run left its partial schedule behind (stream clock, sparse)
    eng.config.partial_clock, eng.config.partial_interval_sec, eng.config.partial_growth = "stream", 1.5, 1.0

    # Simulate leftover file-job callback.
    def _file_cb(ev: dict) -> None:
        del ev

    eng.on_event = _file_cb
    monkeypatch.setenv("ASR_LIVE_PARTIALS", "1")
    pipe.prepare_live()
    assert eng.on_event == pipe._on_live_event
    # live partials on, on the wall clock (docs/REALTIME_FEEDBACK.md §6)
    assert eng.config.emit_partials is True
    assert (eng.config.partial_clock, eng.config.partial_interval_sec, eng.config.partial_growth) == ("wall", 0.2, 0.0)
    assert eng.reset_calls == 1

    # Second prepare (EngineHost + LiveTranscriber) stays armed.
    pipe.prepare_live()
    assert eng.config.emit_partials is True
    assert eng.reset_calls == 2

    pipe.finalize_live_stats()
    assert (eng.config.partial_clock, eng.config.partial_interval_sec, eng.config.partial_growth) == ("stream", 1.5, 1.0)
    # Idempotent finalize.
    pipe.finalize_live_stats()
    assert eng.config.emit_partials is True

    # finals only by default; the setting comes back after
    for value in (None, "0"):
        monkeypatch.delenv("ASR_LIVE_PARTIALS", raising=False)
        if value is not None:
            monkeypatch.setenv("ASR_LIVE_PARTIALS", value)
        pipe.prepare_live()
        assert eng.config.emit_partials is False
        pipe.finalize_live_stats()
        assert eng.config.emit_partials is True


def test_transcribe_file_restores_live_on_event(monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = ZipformerRealtimePipeline(device="CPU", root=_ROOT)
    pipe.ready = True
    eng = _Engine(on_event=pipe._on_live_event)
    pipe.streaming_engine = eng

    pcm = np.zeros(1600, dtype=np.float32)
    monkeypatch.setattr(
        "zipformer_pipeline.load_audio_mono_16k",
        lambda path: (pcm, {"resampled": False, "source_rate": 16000, "source_channels": 1}),
    )

    def _push(chunk: np.ndarray) -> None:
        eng.push_calls += 1
        del chunk
        if eng.on_event:
            eng.on_event(
                {
                    "type": "final",
                    "text": "あ",
                    "t0": 0.0,
                    "t1": 0.1,
                }
            )

    eng.push_pcm = _push  # type: ignore[method-assign]
    events: list[str] = []

    def on_progress(ev: dict) -> None:
        events.append(str(ev.get("type")))

    result = pipe.transcribe_file("x.wav", on_progress=on_progress)
    assert result.text == "あ"
    assert "final" in events
    assert eng.on_event == pipe._on_live_event
    assert eng.config.emit_partials is True


def test_live_transcriber_finalizes_after_push_error() -> None:
    pipe = ZipformerRealtimePipeline(device="CPU", root=_ROOT)
    pipe.ready = True
    eng = _Engine(on_event=pipe._on_live_event)
    pipe.streaming_engine = eng

    class _BoomStream:
        dropped_seconds = 0.0

        def frames(self, stop: threading.Event) -> Iterator[np.ndarray]:
            del stop
            yield np.zeros(_RATE // 10, dtype=np.float32)
            raise RuntimeError("capture boom")

    def boom_push(frame: np.ndarray) -> None:
        del frame
        eng.push_calls += 1
        # Fail on second interaction via raising in frames after first push.
        return None

    eng.push_pcm = boom_push  # type: ignore[method-assign]
    live = LiveTranscriber(pipe, stream=_BoomStream())
    live.start()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and live._thread and live._thread.is_alive():
        time.sleep(0.05)
    live.stop()
    assert eng.config.emit_partials is True
    assert eng.flush_calls >= 1


class _HostPipe:
    def __init__(self) -> None:
        self.asr_device = "CPU"
        self.ready = True
        self.loading = False
        self.on_diagnostic = None
        self.warmup_breakdown: dict[str, float] = {}
        self.realtime_lag_seconds = 0.0
        self.shedding_level = 0
        self.dropped_audio_seconds = 0.0
        self.stats = StageTimes()
        self.streaming_engine = _Engine(on_event=None)
        self._live_finals: list[TranscriptSegment] = []
        self._armed = False

    def start_warmup(self) -> Future[float]:
        fut: Future[float] = Future()
        self.streaming_engine.on_event = self._on_live_event
        fut.set_result(0.01)
        return fut

    def _on_live_event(self, ev: dict) -> None:
        if ev.get("type") != "final":
            return
        self._live_finals.append(
            TranscriptSegment(0.0, 0.1, str(ev.get("text") or ""), None)
        )

    def prepare_live(self) -> None:
        self.streaming_engine.on_event = self._on_live_event
        cfg = self.streaming_engine.config
        if not self._armed:
            self._saved = bool(cfg.emit_partials)
            self._armed = True
        cfg.emit_partials = False
        self.stats = StageTimes()
        self._live_finals.clear()

    def finalize_live_stats(self) -> None:
        if self._armed:
            self.streaming_engine.config.emit_partials = self._saved
            self._armed = False
        self.stats = StageTimes(asr=0.01, total=0.01, audio_seconds=0.5)

    def drain_live_finals(self) -> list[TranscriptSegment]:
        out = list(self._live_finals)
        self._live_finals.clear()
        return out

    def note_live_audio(self, samples: int, asr_wall: float) -> None:
        del samples, asr_wall

    def transcribe_file(
        self, path: Path | str, *, on_progress: Any = None
    ) -> TranscriptResult:
        del path
        eng = self.streaming_engine
        previous = eng.on_event

        def on_event(ev: dict) -> None:
            if on_progress and ev.get("type") in ("partial", "final"):
                on_progress(ev)

        eng.on_event = on_event
        try:
            if on_progress:
                on_progress(
                    {
                        "type": "partial",
                        "text": "途中",
                        "partial_text": "途中",
                        "t0": 0.0,
                        "t1": 0.1,
                        "committed_text": "",
                        "segments": [],
                    }
                )
            seg = TranscriptSegment(0.0, 1.0, "確定", None)
            if on_progress:
                on_progress(
                    {
                        "type": "final",
                        "text": seg.text,
                        "partial_text": "",
                        "t0": 0.0,
                        "t1": 1.0,
                        "committed_text": seg.text,
                        "segments": [seg],
                    }
                )
            self.stats = StageTimes(asr=0.1, total=0.1, audio_seconds=1.0)
            return TranscriptResult(
                segments=[seg],
                audio_seconds=1.0,
                processing_seconds=0.1,
                text=seg.text,
            )
        finally:
            eng.on_event = previous or self._on_live_event

    def close(self, timeout: float = 30.0) -> None:
        del timeout
        self.ready = False


class _Tone:
    def __init__(self) -> None:
        self.dropped_seconds = 0.0

    def frames(self, stop: threading.Event) -> Iterator[np.ndarray]:
        for _ in range(4):
            if stop.is_set():
                break
            yield np.full(_RATE // 5, 0.2, dtype=np.float32)
            time.sleep(0.01)
        while not stop.is_set():
            time.sleep(0.01)


def test_engine_host_file_then_live_keeps_on_event() -> None:
    pipe = _HostPipe()

    def factory(device: str) -> Any:
        del device
        return pipe

    host = EngineHost(
        pipeline_factory=factory,
        system_info=lambda: {
            "os": {"platform": "test"},
            "audio": {"available": True, "devices": []},
        },
        live_stream_factory=lambda device: _Tone(),
    )
    try:
        host.load("CPU")
        assert host.state()["engine"]["ready"]
        upload = host.temp_dir / "a.wav"
        upload.write_bytes(b"RIFF")
        host.start_file(upload, "a.wav", remove=True)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            job = host.state().get("file") or {}
            if job.get("state") == "done":
                break
            time.sleep(0.02)
        assert (host.state().get("file") or {}).get("state") == "done"
        assert pipe.streaming_engine.on_event == pipe._on_live_event

        # Live after file must still collect finals via on_event.
        def emit_final(frame: np.ndarray) -> None:
            del frame
            pipe.streaming_engine.push_calls += 1
            if pipe.streaming_engine.on_event:
                pipe.streaming_engine.on_event(
                    {"type": "final", "text": "ライブ", "t0": 0.0, "t1": 0.2}
                )

        pipe.streaming_engine.push_pcm = emit_final  # type: ignore[method-assign]
        host.start_live(None, record=False)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if host.live_state(0).get("next", 0) > 0:
                break
            time.sleep(0.05)
        assert host.live_state(0).get("next", 0) > 0, "live got no finals after file"
        host.stop_live()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if host.live_state().get("state") in ("done", "failed"):
                break
            time.sleep(0.05)
        # state()["runs"] strips text; inspect the host ledger directly.
        live_runs = [r for r in host._runs if r.get("kind") == "live"]
        assert live_runs and "ライブ" in (live_runs[-1].get("text") or "")
        assert pipe.streaming_engine.config.emit_partials is True
    finally:
        host.close()
