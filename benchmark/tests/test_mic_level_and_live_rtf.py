"""Regression: mic list host_api, LevelMeter UI keys, live RTF not stale."""

from __future__ import annotations

import os
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Iterator

_ROOT = Path(__file__).resolve().parents[2]
_BENCH = _ROOT / "benchmark"
_PY = _ROOT / "python"
# Prefer this repo embed over editable whisper-suite (asr_bench.py rule).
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
for _name in list(sys.modules):
    if _name == "whisper_diarization_suite" or _name.startswith(
        "whisper_diarization_suite."
    ):
        _mod = sys.modules.get(_name)
        _origin = getattr(_mod, "__file__", "") or ""
        if "whisper-suite" in _origin.replace("\\", "/"):
            del sys.modules[_name]

os.environ.setdefault("SHERPA_EMBED_ASR_ROOT", str(_ROOT))
os.environ.setdefault("WDS_INSTALL_ROOT", str(_ROOT))

import numpy as np
import pytest

from whisper_diarization_suite.audio.capture import list_input_devices
from whisper_diarization_suite.audio.level import SILENCE_DBFS, LevelMeter
from whisper_diarization_suite.benchmark.engine import EngineHost, live_verdict
from whisper_diarization_suite.timing import StageTimes
from whisper_diarization_suite.types import TranscriptResult, TranscriptSegment

_RATE = 16000


def test_level_meter_dict_matches_web_ui_keys() -> None:
    meter = LevelMeter(_RATE, window_seconds=0.1)
    before = meter.level().to_dict()
    assert before["rms_dbfs"] == SILENCE_DBFS
    assert before["peak_dbfs"] == SILENCE_DBFS
    assert before["age_seconds"] is None
    assert "dbfs" not in before  # old shim key must not be the only signal

    meter.update(np.full(_RATE // 10, 0.5, dtype=np.float32))
    data = meter.level().to_dict()
    assert data["rms_dbfs"] is not None
    assert data["peak_dbfs"] == pytest.approx(-6.02, abs=0.05)
    assert data["age_seconds"] is not None
    assert data["age_seconds"] < 1.0


def test_list_input_devices_exposes_host_api_not_null() -> None:
    try:
        import sounddevice  # noqa: F401
    except ImportError:
        pytest.skip("sounddevice なし")
    except OSError:  # sounddevice present, PortAudio library missing (CI / containers)
        pytest.skip("PortAudio なし")
    devices = list_input_devices()
    if not devices:
        pytest.skip("入力デバイスなし")
    for device in devices:
        if isinstance(device, dict):
            host_api = device.get("host_api")
            name = device.get("name")
            index = device.get("index")
        else:
            host_api = getattr(device, "host_api", None)
            name = getattr(device, "name", None)
            index = getattr(device, "index", None)
        assert host_api, device
        assert str(host_api).lower() != "null"
        assert isinstance(name, str) and name.strip()
        assert "\n" not in name
        assert index is not None


class _FakePipe:
    """File-then-live pipeline stub with stale-stats trap."""

    def __init__(self) -> None:
        self.asr_device = "CPU"
        self.ready = True
        self.loading = False
        self.on_diagnostic = None
        self.warmup_breakdown: dict[str, float] = {}
        self.realtime_lag_seconds = 0.0
        self.shedding_level = 0
        self.dropped_audio_seconds = 0.0
        # Pretend a previous file job left a bad RTF (>1).
        self.stats = StageTimes(asr=2.0, total=2.0, audio_seconds=1.0)
        self.streaming_engine = object()
        self._live_t0: float | None = None
        self._live_samples = 0
        self._live_asr_wall = 0.0
        self._finals: list[TranscriptSegment] = []

    def start_warmup(self) -> Future[float]:
        fut: Future[float] = Future()
        fut.set_result(0.01)
        return fut

    def prepare_live(self) -> None:
        self.stats = StageTimes()
        self._live_t0 = None
        self._live_samples = 0
        self._live_asr_wall = 0.0
        self.realtime_lag_seconds = 0.0

    def note_live_audio(self, samples: int, asr_wall: float) -> None:
        now = time.perf_counter()
        if self._live_t0 is None:
            self._live_t0 = now
        if samples > 0:
            self._live_samples += int(samples)
        if asr_wall > 0:
            self._live_asr_wall += float(asr_wall)
        heard = self._live_samples / 16000.0
        self.realtime_lag_seconds = max(0.0, (now - self._live_t0) - heard)
        self.stats = StageTimes(
            asr=self._live_asr_wall,
            total=self._live_asr_wall,
            audio_seconds=heard,
        )

    def finalize_live_stats(self) -> None:
        self.note_live_audio(0, 0.0)

    def drain_live_finals(self) -> list[TranscriptSegment]:
        out = list(self._finals)
        self._finals.clear()
        return out

    def transcribe_file(
        self,
        path: Path | str,
        *,
        on_progress: object | None = None,
    ) -> TranscriptResult:
        del path, on_progress
        self.stats = StageTimes(asr=2.0, total=2.0, audio_seconds=1.0)
        return TranscriptResult(
            segments=[],
            audio_seconds=1.0,
            processing_seconds=2.0,
            text="",
        )

    def close(self, timeout: float = 30.0) -> None:
        del timeout
        self.ready = False


class _FakeEngine:
    def push_pcm(self, frame) -> None:
        del frame
        time.sleep(0.001)

    def flush(self) -> None:
        return None


class _ToneStream:
    def __init__(self, seconds: float = 0.5) -> None:
        self._seconds = seconds
        self.dropped_seconds = 0.0
        self.exited = False

    def __enter__(self) -> "_ToneStream":
        return self

    def __exit__(self, *_a: object) -> None:
        self.exited = True

    def frames(self, stop: threading.Event | None = None) -> Iterator[np.ndarray]:
        n = int(self._seconds * 2)
        for _ in range(n):
            if stop is not None and stop.is_set():
                break
            yield np.full(_RATE // 2, 0.2, dtype=np.float32)
        if stop is not None:
            while not stop.is_set():
                time.sleep(0.01)


def test_live_rtf_not_inherited_from_file_job(tmp_path: Path) -> None:
    pipe = _FakePipe()
    pipe.streaming_engine = _FakeEngine()

    def factory(device: str) -> Any:
        del device
        return pipe

    del tmp_path  # EngineHost が自前の一時ディレクトリを使う
    host = EngineHost(
        pipeline_factory=factory,
        system_info=lambda: {
            "os": {"platform": "test"},
            "audio": {"available": True, "devices": []},
        },
        live_stream_factory=lambda device: _ToneStream(0.4),
    )
    try:
        host.load("CPU")
        assert host.state()["engine"]["ready"]
        # Poison stats as a finished file would.
        pipe.stats = StageTimes(asr=5.0, total=5.0, audio_seconds=1.0)
        assert pipe.stats.rtf > 1.0

        host.start_live(None, record=False)
        time.sleep(0.6)
        host.stop_live()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            runs = host.state().get("runs") or []
            live_runs = [r for r in runs if r.get("kind") == "live"]
            if live_runs and live_runs[-1].get("compute_rtf") is not None:
                break
            time.sleep(0.05)
        live_runs = [
            r
            for r in (host.state().get("runs") or [])
            if r.get("kind") == "live"
        ]
        assert live_runs, "live run missing"
        rtf = float(live_runs[-1]["compute_rtf"])
        # Must not keep the poisoned file RTF (=5). Capture of 0.4s with
        # tiny sleep should stay well below 1.
        assert rtf < 1.0, live_runs[-1]
        assert live_runs[-1]["verdict"]["ok"] is True
    finally:
        host.close()


def test_live_verdict_flags_true_slow_rtf() -> None:
    bad = live_verdict(
        compute_rtf=1.5, max_lag=0, max_shedding=0, dropped_seconds=0
    )
    assert bad["ok"] is False
    assert any("RTF" in reason for reason in bad["reasons"])


class _TwoChannelStream(_ToneStream):
    """A multichannel interface: frames (n, 2), the second channel quieter."""

    def frames(self, stop: threading.Event | None = None) -> Iterator[np.ndarray]:
        for frame in super().frames(stop):
            yield np.stack([frame, frame * 0.1], axis=1)


class _ChannelEngine(_FakeEngine):
    def __init__(self) -> None:
        self.shapes: list[tuple] = []

    def push_pcm_channels(self, frame) -> None:
        self.shapes.append(tuple(frame.shape))


def test_live_multichannel_frames_reach_the_engine(tmp_path: Path) -> None:
    """docs/MULTICHANNEL_PLAN.md stage 4: (n, C) frames go to push_pcm_channels,
    each channel has a level, the recording keeps the channels."""
    import wave

    from whisper_diarization_suite.live import LiveTranscriber

    pipe = _FakePipe()
    engine = _ChannelEngine()
    pipe.streaming_engine = engine
    rec = tmp_path / "mic.wav"
    live = LiveTranscriber(pipe, stream=_TwoChannelStream(0.5), record_path=rec, channels=2)
    live.start()
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and len(engine.shapes) < 1:
        time.sleep(0.02)
    levels = live.channel_levels
    live.stop()
    assert engine.shapes and engine.shapes[0][1] == 2
    assert len(levels) == 2 and levels[0].rms_dbfs > levels[1].rms_dbfs + 15
    with wave.open(str(rec)) as w:
        assert w.getnchannels() == 2
