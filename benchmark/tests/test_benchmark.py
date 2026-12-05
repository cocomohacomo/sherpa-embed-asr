"""ベンチマークアプリ（wds bench）: 入力レベル・環境の収集・エンジンの状態・HTTP。"""

from __future__ import annotations

import http.client
import json
import math
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sherpa_embed_asr.audio_io import read_audio, write_wav  # noqa: E402

from whisper_diarization_suite.audio.level import SILENCE_DBFS, LevelMeter
from whisper_diarization_suite.live import LiveTranscriber
from whisper_diarization_suite.timing import StageTimes
from whisper_diarization_suite.types import TranscriptResult, TranscriptSegment
from whisper_diarization_suite.benchmark import sysinfo
from whisper_diarization_suite.benchmark.engine import EngineHost, live_verdict
from whisper_diarization_suite.benchmark.server import REQUEST_HEADER, BenchmarkServer

_RATE = 16000


class _FakePipeline:
    """EngineHost / LiveTranscriber 向けの軽い Zipformer 代用（Whisper suite 不要）。"""

    def __init__(self, device: str = "CPU") -> None:
        requested = (device or "CPU").upper()
        self.asr_device = "CPU" if requested in ("AUTO", "GPU") else requested
        self.ready = False
        self.loading = False
        self.on_diagnostic = None
        self.warmup_breakdown: dict[str, float] = {}
        self.realtime_lag_seconds = 0.0
        self.shedding_level = 0
        self.dropped_audio_seconds = 0.0
        self.stats = StageTimes()
        self.streaming_engine = self
        self._calls = 0
        self._pending: list[TranscriptSegment] = []
        self._buf = 0
        self._t = 0.0
        # Slow file jobs so mid-run progress is observable in tests.
        self._file_progress_delay = 0.0

    def start_warmup(self):
        from concurrent.futures import Future

        future: Future[float] = Future()
        self.loading = True

        def work() -> None:
            time.sleep(0.02)
            self.ready = True
            self.loading = False
            self.warmup_breakdown = {"load": 0.02, "provider": 0.0, "diarization": 0.0}
            future.set_result(0.02)

        threading.Thread(target=work, name="fake-warmup", daemon=True).start()
        return future

    def prepare_live(self) -> None:
        self._pending.clear()
        self._calls = 0
        self._buf = 0
        self._t = 0.0
        self.stats = StageTimes()

    def push_pcm(self, frame: np.ndarray) -> None:
        self._buf += int(len(frame))
        # 約 2 秒ごとに最終区間を出す（即時の since=next ポーリングが空になるよう）。
        while self._buf >= _RATE * 2:
            self._buf -= _RATE * 2
            self._emit(2.0)

    def flush(self) -> None:
        if self._buf > 0 or self._calls == 0:
            dur = max(self._buf / float(_RATE), 0.05)
            self._buf = 0
            self._emit(dur)

    def _emit(self, duration: float) -> None:
        self._calls += 1
        start = self._t
        self._t = start + duration
        self._pending.append(
            TranscriptSegment(
                start=start,
                end=self._t,
                text=f"発話{self._calls}",
                speaker=None,
            )
        )

    def drain_live_finals(self) -> list[TranscriptSegment]:
        out = self._pending
        self._pending = []
        return out

    def note_live_audio(self, _samples: int, _wall: float) -> None:
        return None

    def finalize_live_stats(self) -> None:
        self.stats.asr = 0.01
        self.stats.total = 0.01
        self.stats.audio_seconds = self._t
        self.stats.asr_calls = self._calls

    def transcribe_file(
        self,
        path: Path,
        *,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> TranscriptResult:
        data, rate = read_audio(path)
        if getattr(data, "ndim", 1) > 1:
            data = data.mean(axis=1)
        dur = float(len(data)) / float(rate or _RATE)
        # 長いファイルは複数区間にして turn 再構築試験に使う。
        chunk = 30.0
        segments: list[TranscriptSegment] = []
        t0 = 0.0
        while t0 < dur - 1e-6:
            t1 = min(dur, t0 + chunk)
            self._calls += 1
            # Interim partial before each committed final (bench progress UI).
            if on_progress is not None:
                on_progress(
                    {
                        "type": "partial",
                        "text": f"途中{self._calls}",
                        "t0": t0,
                        "t1": t1,
                        "committed_text": "".join(s.text for s in segments),
                        "partial_text": f"途中{self._calls}",
                        "segments": list(segments),
                    }
                )
                if self._file_progress_delay > 0:
                    time.sleep(self._file_progress_delay)
            seg = TranscriptSegment(t0, t1, f"発話{self._calls}", speaker=None)
            segments.append(seg)
            if on_progress is not None:
                on_progress(
                    {
                        "type": "final",
                        "text": seg.text,
                        "t0": seg.start,
                        "t1": seg.end,
                        "committed_text": "".join(s.text for s in segments),
                        "partial_text": "",
                        "segments": list(segments),
                    }
                )
                if self._file_progress_delay > 0:
                    time.sleep(self._file_progress_delay)
            t0 = t1
        if not segments:
            self._calls += 1
            segments.append(TranscriptSegment(0.0, dur, f"発話{self._calls}", speaker=None))
        self.stats = StageTimes(
            asr=0.01,
            total=0.05,
            audio_seconds=dur,
            asr_calls=len(segments),
        )
        text = "".join(s.text for s in segments)
        return TranscriptResult(
            segments=segments,
            audio_seconds=dur,
            processing_seconds=0.05,
            text=text,
        )

    def close(self, timeout: float = 30.0) -> None:
        del timeout
        self.ready = False


def _pipeline(device: str = "AUTO") -> _FakePipeline:
    return _FakePipeline(device)


class _FakeStream:
    """``seconds`` 秒分を 0.5 秒ずつ返し、止めるまで待つ。"""

    def __init__(self, seconds: float = 12.0, amplitude: float = 0.5) -> None:
        self._seconds = seconds
        self._amplitude = amplitude
        self.backlog_seconds = 0.0
        self.dropped_seconds = 0.0
        self.overflows = 0
        self.ended_unexpectedly = False
        self.exited = False

    def __enter__(self) -> _FakeStream:
        return self

    def __exit__(self, *_args: object) -> None:
        self.exited = True

    def describe(self) -> str:
        return "テスト用の音源"

    def frames(self, stop: threading.Event | None = None) -> Iterator[np.ndarray]:
        # 少し間を空けて live ポーリング試験の競合を減らす。
        # 所定秒のあと無音フレームを出し続け、pause 中の待ちにも入れる。
        assert stop is not None
        produced = 0
        limit = int(self._seconds * 2)
        while not stop.is_set():
            if produced < limit:
                yield np.full(_RATE // 2, self._amplitude, dtype=np.float32)
                produced += 1
            else:
                yield np.zeros(_RATE // 2, dtype=np.float32)
            time.sleep(0.05)


def _system() -> dict[str, Any]:
    return {
        "product": {
            "name": "sherpa-embed-asr",
            "asr": "zipformer-ja",
            "asr_default_device": "CPU",
            "diarization_default": False,
            "asr_devices": ["CPU"],
        },
        "os": {"platform": "test", "system": "Windows", "machine": "AMD64", "version": "10.0.19041"},
        "python": {"version": "3.11.0"},
        "cpu": {
            "name": "test-cpu",
            "physical_cores": 4,
            "logical_cores": 8,
            "features": {"avx2": True},
        },
        "memory": {"total_bytes": 8 * (1024**3), "available_bytes": 4 * (1024**3)},
        "packages": {"sherpa-onnx": "1.12", "numpy": "1.26"},
        "bundle": {"missing": [], "disk_free_bytes": 10 * (1024**3)},
        "audio": {"available": True, "devices": [{"index": 0, "name": "mic"}]},
        "power": {"error": "skip"},
    }


def _host(**kwargs: Any) -> EngineHost:
    options: dict[str, Any] = {
        "pipeline_factory": _pipeline,
        "stream_factory": lambda device: _FakeStream(amplitude=0.25),
        "live_stream_factory": lambda device: _FakeStream(),
        "system_info": _system,
    }
    options.update(kwargs)
    return EngineHost(**options)


def _wait(condition: Callable[[], Any], timeout: float = 20.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("時間内に条件を満たさなかった")


def _ready(host: EngineHost) -> EngineHost:
    host.load("AUTO")
    _wait(lambda: host.state()["engine"]["ready"])
    return host


def _wav(path: Path, seconds: float = 3.0) -> Path:
    t = np.arange(int(_RATE * seconds)) / _RATE
    write_wav(path, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), _RATE)
    return path


# --- 入力レベル ---------------------------------------------------------------------


def test_level_meter_reports_silence_before_any_audio() -> None:
    level = LevelMeter(_RATE).level()
    assert level.peak_dbfs == SILENCE_DBFS
    assert math.isinf(level.age_seconds)
    assert level.to_dict()["age_seconds"] is None


def test_level_meter_measures_peak_and_rms_of_the_recent_window() -> None:
    meter = LevelMeter(_RATE, window_seconds=0.1)
    t = np.arange(_RATE) / _RATE
    sine = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    for start in range(0, sine.size, 480):
        meter.update(sine[start : start + 480])
    level = meter.level()
    assert level.peak_dbfs == pytest.approx(0.0, abs=0.1)
    assert level.rms_dbfs == pytest.approx(-3.01, abs=0.1)
    assert level.age_seconds < 1.0
    # 窓（0.1 秒）より前の大きな音は残らない。
    for _ in range(10):
        meter.update(np.full(480, 0.01, dtype=np.float32))
    assert meter.level().peak_dbfs == pytest.approx(-40.0, abs=0.1)


def test_level_meter_ignores_nan_and_empty_frames() -> None:
    meter = LevelMeter(_RATE)
    meter.update(np.zeros(0, dtype=np.float32))
    meter.update(np.array([np.nan, np.inf, 0.5], dtype=np.float32))
    assert meter.level().peak_dbfs == pytest.approx(-6.02, abs=0.01)


def test_live_transcriber_reports_input_level_even_while_paused() -> None:
    live = LiveTranscriber(_pipeline(), stream=_FakeStream(seconds=1.0))  # type: ignore[arg-type]
    live.start()
    # 一時停止の前に数フレーム取り込み、レベルを更新させる。
    level = _wait(lambda: live.input_level if live.input_level.age_seconds < 5 else None)
    assert level.peak_dbfs == pytest.approx(-6.02, abs=0.01)
    live.pause()
    try:
        # Windows の時計は 15.6 ms 刻みなので、止めた直後は 0 のことがある。
        assert _wait(lambda: live.paused_seconds > 0)
        assert live.input_level.age_seconds < 5
    finally:
        live.stop()


# --- 環境の収集 ---------------------------------------------------------------------


def test_collect_system_info_has_every_section_and_never_raises() -> None:
    info = sysinfo.collect_system_info()
    for key in (
        "product",
        "os",
        "python",
        "cpu",
        "memory",
        "onnxruntime",
        "packages",
        "bundle",
        "audio",
    ):
        assert key in info, key
    assert info["product"]["asr_default_device"] == "CPU"
    assert info["cpu"]["logical_cores"]
    assert info["packages"]["numpy"]
    json.dumps(info, default=str)


def test_a_failing_section_is_reported_instead_of_raising(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> dict[str, Any]:
        raise OSError("読めない")

    monkeypatch.setattr(sysinfo, "_cpu_info", broken)
    info = sysinfo.collect_system_info()
    assert info["cpu"] == {"error": "OSError: 読めない"}
    assert "os" in info and "error" not in info["os"]


def test_audio_section_explains_missing_sounddevice(monkeypatch: pytest.MonkeyPatch) -> None:
    real = sysinfo.importlib.util.find_spec
    monkeypatch.setattr(
        sysinfo.importlib.util,
        "find_spec",
        lambda name, *args: None if name == "sounddevice" else real(name, *args),
    )
    audio = sysinfo._audio_info()
    assert audio["available"] is False
    assert "sounddevice" in audio["reason"]
    assert sys.executable in audio["reason"]


def test_audio_section_mentions_embed_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    real = sysinfo.importlib.util.find_spec
    monkeypatch.setattr(
        sysinfo.importlib.util,
        "find_spec",
        lambda name, *args: None if name == "sounddevice" else real(name, *args),
    )
    monkeypatch.setattr(sysinfo, "_is_embedded_python", lambda: True)
    audio = sysinfo._audio_info()
    assert audio["available"] is False
    assert "同梱 Python" in audio["reason"]
    assert "別環境" in audio["reason"]


# --- エンジンの状態 -------------------------------------------------------------------


def test_load_failure_is_shown_not_raised() -> None:
    def failing(device: str) -> _FakePipeline:
        raise RuntimeError(f"{device} のモデルがありません")

    host = _host(pipeline_factory=failing)
    try:
        host.load("GPU")
        engine = host.state()["engine"]
        assert engine["ready"] is False
        assert "GPU のモデルがありません" in engine["error"]
        assert host.state()["loads"][-1]["error"] == engine["error"]
    finally:
        host.close()


def test_reload_is_refused_while_the_pipeline_is_being_built() -> None:
    entered, release = threading.Event(), threading.Event()

    def slow(device: str) -> _FakePipeline:
        entered.set()
        assert release.wait(10)
        return _pipeline(device)

    host = _host(pipeline_factory=slow)
    try:
        first = threading.Thread(target=host.load, args=("CPU",))
        first.start()
        assert entered.wait(10)
        assert host.state()["engine"]["loading"] is True
        with pytest.raises(Exception, match="読み込んで"):
            host.load("GPU")
        release.set()
        first.join(10)
        _wait(lambda: host.state()["engine"]["ready"])
        assert host.state()["engine"]["requested_device"] == "CPU"
        assert len(host.state()["loads"]) == 1
    finally:
        release.set()
        host.close()


def test_file_job_records_rtf_and_removes_the_upload(tmp_path: Path) -> None:
    host = _ready(_host())
    try:
        upload = _wav(host.temp_dir / "up.wav")
        host.start_file(upload, "voice.wav")
        job = _wait(lambda: (host.state()["file"] or {}).get("result"))
        assert job["name"] == "voice.wav"
        assert job["audio_seconds"] == pytest.approx(3.0)
        assert job["stages"]["asr_calls"] >= 1
        assert job["text"]
        assert not upload.exists()
    finally:
        host.close()


def test_file_job_exposes_partial_progress_while_running() -> None:
    """``/api/state`` file job must stream partial/final text mid-run."""

    def slow_factory(device: str) -> _FakePipeline:
        pipe = _FakePipeline(device)
        pipe._file_progress_delay = 0.08
        return pipe

    host = _ready(_host(pipeline_factory=slow_factory))
    try:
        # Two chunks → at least one partial and one final before done.
        upload = _wav(host.temp_dir / "long.wav", seconds=65.0)
        host.start_file(upload, "long.wav")
        seen_partial = _wait(
            lambda: (
                (host.state()["file"] or {}).get("partial_text")
                or None
            )
        )
        assert "途中" in seen_partial
        mid = host.state()["file"] or {}
        assert mid["state"] == "running"
        assert mid.get("text")
        # Eventually finishes with committed finals (no leftover partial).
        result = _wait(lambda: (host.state()["file"] or {}).get("result"))
        done = host.state()["file"] or {}
        assert done["state"] == "done"
        assert done.get("partial_text") in ("", None)
        assert done.get("partial") is None
        assert len(result["segments"]) >= 2
        assert result["text"]
    finally:
        host.close()


def test_live_session_collects_segments_and_verdict() -> None:
    host = _ready(_host())
    try:
        host.start_live(None)
        first = _wait(lambda: host.live_state(0) if host.live_state(0)["segments"] else None)
        assert first["state"] == "running"
        assert first["level"]["peak_dbfs"] == pytest.approx(-6.02, abs=0.01)
        assert host.live_state(first["next"])["segments"] == []
        host.pause_live()
        assert host.live_state()["paused"] is True
        host.resume_live()
        host.stop_live()
        _wait(lambda: host.live_state()["state"] == "done")
        run = host.state()["runs"][-1]
        assert run["kind"] == "live"
        assert run["heard_seconds"] >= 0.5
        assert "verdict" in run and "ok" in run["verdict"]
    finally:
        host.close()


def test_live_elapsed_freezes_after_stop() -> None:
    host = _ready(_host())
    try:
        host.start_live(None)
        _wait(lambda: host.live_state()["state"] == "running")
        host.stop_live()
        first = host.live_state()["elapsed_seconds"]
        assert host.live_state()["state"] in ("stopping", "done")
        time.sleep(0.4)
        second = host.live_state()["elapsed_seconds"]
        assert second == first
        _wait(lambda: host.live_state()["state"] == "done")
        time.sleep(0.3)
        assert host.live_state()["elapsed_seconds"] == second
    finally:
        host.close()


def test_file_and_live_are_mutually_exclusive() -> None:
    host = _ready(_host())
    try:
        host.start_live(None)
        upload = _wav(host.temp_dir / "busy.wav")
        with pytest.raises(Exception, match="リアルタイム"):
            host.start_file(upload, "busy.wav")
        assert not upload.exists()  # 断ったアップロードも消す
        host.stop_live()
        _wait(lambda: host.live_state()["state"] == "done")
    finally:
        host.close()


def test_live_requires_a_ready_engine() -> None:
    host = _host()
    try:
        with pytest.raises(Exception, match="読み込んで"):
            host.start_live(None)
    finally:
        host.close()


def test_mic_test_shows_level_without_a_model() -> None:
    host = _host()  # モデルは読み込まない
    try:
        host.start_mictest(None)
        level = _wait(
            lambda: (lambda value: value if value and value["age_seconds"] is not None else None)(
                host.live_state()["level"]
            )
        )
        assert level["peak_dbfs"] == pytest.approx(-12.04, abs=0.01)
        assert host.state()["busy"] == "mictest"
        host.stop_mictest()
        assert host.state()["busy"] is None
    finally:
        host.close()


def test_starting_live_stops_the_mic_test() -> None:
    host = _ready(_host())
    try:
        host.start_mictest(None)
        host.start_live(None)
        assert host.state()["busy"] == "live"
        host.stop_live()
        _wait(lambda: host.live_state()["state"] == "done")
    finally:
        host.close()


def test_live_stops_when_the_browser_goes_away() -> None:
    host = _ready(_host(idle_stop_seconds=0.5))
    try:
        host.start_live(None)
        # 問い合わせを止める（live_state / state を呼ばない）。
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not host._runs:
            time.sleep(0.1)
        assert host._runs and host._runs[-1]["kind"] == "live"
        assert any(event["code"] == "idle_stop" for event in host._events)
    finally:
        host.close()


def test_recording_is_kept_until_close_when_requested() -> None:
    host = _ready(_host())
    try:
        host.start_live(None, record=True)
        _wait(lambda: host.live_state()["heard_seconds"] >= 2)
        host.stop_live()
        _wait(lambda: host.live_state()["state"] == "done")
        files = host.recording_files()
        # Zipformer LiveTranscriber は mic.wav を残す（journal は任意）。
        assert "mic.wav" in files
        assert Path(files["mic.wav"]).is_file()
    finally:
        host.close()
    assert not any(Path(path).exists() for path in files.values())


def test_report_leaves_out_the_text_unless_asked() -> None:
    host = _ready(_host())
    try:
        host.start_file(_wav(host.temp_dir / "r.wav"), "r.wav")
        _wait(lambda: (host.state()["file"] or {}).get("result"))
        plain = host.report()
        assert plain["includes_text"] is False
        assert "text" not in plain["runs"][0] and "segments" not in plain["runs"][0]
        assert plain["system"]["os"]["platform"] == "test"
        assert plain["engine_loads"][0]["seconds"] is not None
        full = host.report(include_text=True)
        assert full["runs"][0]["text"]
    finally:
        host.close()


def test_live_verdict_names_each_reason() -> None:
    assert live_verdict(compute_rtf=0.4, max_lag=5, max_shedding=0, dropped_seconds=0) == {
        "ok": True,
        "reasons": [],
    }
    slow = live_verdict(compute_rtf=1.3, max_lag=95, max_shedding=1, dropped_seconds=2)
    assert slow["ok"] is False and len(slow["reasons"]) == 4


# --- HTTP ------------------------------------------------------------------------


class _Client:
    def __init__(self, server: BenchmarkServer) -> None:
        self.port = server.server_address[1]

    def request(
        self,
        method: str,
        path: str,
        body: bytes | dict[str, Any] | None = None,
        *,
        headers: dict[str, str] | None = None,
        host: str | None = None,
        token: bool = True,
    ) -> tuple[int, Any, dict[str, str]]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        sent = dict(headers or {})
        sent["Host"] = host or f"127.0.0.1:{self.port}"
        if method == "POST" and token:
            sent[REQUEST_HEADER] = "1"
        data: bytes | None
        if isinstance(body, dict):
            data = json.dumps(body).encode()
            sent["Content-Type"] = "application/json"
        else:
            data = body
        connection.request(method, path, body=data, headers=sent)
        response = connection.getresponse()
        raw = response.read()
        connection.close()
        kind = response.getheader("Content-Type", "")
        payload: Any = json.loads(raw) if kind.startswith("application/json") else raw
        return response.status, payload, dict(response.getheaders())


@pytest.fixture
def served() -> Iterator[tuple[EngineHost, _Client, BenchmarkServer]]:
    host = _ready(_host())
    server = BenchmarkServer(("127.0.0.1", 0), host, max_upload_bytes=2_000_000)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    server.test_thread = thread  # type: ignore[attr-defined]
    try:
        yield host, _Client(server), server
    finally:
        server.shutdown()
        server.server_close()
        host.close()


def test_page_is_self_contained(served: tuple[EngineHost, _Client, BenchmarkServer]) -> None:
    _, client, _ = served
    status, body, headers = client.request("GET", "/")
    assert status == 200
    html = body.decode("utf-8")
    assert "<title>sherpa-embed-asr ベンチマーク</title>" in html
    # オフラインの実行機で動くよう、外部の読み込みを持たない。
    assert "http://" not in html and "https://" not in html
    assert "default-src 'none'" in headers["Content-Security-Policy"]
    assert "stopPolling" in html
    assert "終了しています…" in html
    assert 'id="quit"' in html
    assert 'id="quit-yes"' in html
    assert "keepalive: true" in html
    assert 'confirm("アプリを終了' not in html
    assert "signal: ctrl.signal" not in html


def test_foreign_hosts_and_untagged_posts_are_refused(
    served: tuple[EngineHost, _Client, BenchmarkServer],
) -> None:
    _, client, _ = served
    assert client.request("GET", "/api/state", host="evil.example:80")[0] == 403
    assert client.request("POST", "/api/live/start", {}, token=False)[0] == 403
    assert client.request("GET", "/api/state", host=f"localhost:{client.port}")[0] == 200


def test_upload_transcribe_and_download_report(
    served: tuple[EngineHost, _Client, BenchmarkServer],
    tmp_path: Path,
) -> None:
    host, client, _ = served
    audio = _wav(tmp_path / "talk.wav").read_bytes()
    status, payload, _ = client.request(
        "POST", "/api/transcribe", audio, headers={"X-Filename": "%E4%BC%9A%E8%AD%B0.wav"}
    )
    assert status == 202, payload
    _wait(lambda: (client.request("GET", "/api/state")[1]["file"] or {}).get("result"))
    state = client.request("GET", "/api/state")[1]
    assert state["file"]["name"] == "会議.wav"
    assert state["runs"][0]["rtf"] >= 0
    assert "text" not in state["runs"][0]
    status, report, headers = client.request("GET", "/api/report")
    assert status == 200 and "attachment" in headers["Content-Disposition"]
    assert "text" not in report["runs"][0]
    assert client.request("GET", "/api/report?text=1")[1]["runs"][0]["text"]
    assert not list(host.temp_dir.glob("upload-*"))


def test_upload_limits_and_conflicts(served: tuple[EngineHost, _Client, BenchmarkServer]) -> None:
    _, client, _ = served
    assert client.request("POST", "/api/transcribe", b"x" * 2_000_001)[0] == 413
    assert client.request("POST", "/api/live/start", {"device": None})[0] == 200
    status, payload, _ = client.request("POST", "/api/transcribe", b"RIFF")
    assert status == 409 and "リアルタイム" in payload["error"]
    assert client.request("POST", "/api/engine", {"device": "CPU"})[0] == 409
    assert client.request("POST", "/api/live/stop", {})[0] == 200
    _wait(lambda: client.request("GET", "/api/live")[1]["state"] == "done")


def test_live_polling_over_http(served: tuple[EngineHost, _Client, BenchmarkServer]) -> None:
    _, client, _ = served
    assert client.request("POST", "/api/live/start", {"device": "", "record": True})[0] == 200
    first = _wait(lambda: (lambda data: data if data["segments"] else None)(client.request("GET", "/api/live?since=0")[1]))
    assert first["segments"][0]["text"].startswith("発話")
    assert client.request("GET", f"/api/live?since={first['next']}")[1]["segments"] == []
    assert client.request("POST", "/api/live/pause", {})[0] == 200
    assert client.request("POST", "/api/live/resume", {})[0] == 200
    assert client.request("POST", "/api/live/stop", {})[0] == 200
    done = _wait(lambda: (lambda data: data if data["state"] == "done" else None)(client.request("GET", "/api/live")[1]))
    assert set(done["recording"]) == {"mic.wav", "mic.jsonl"}
    status, wav, headers = client.request("GET", "/api/recording/mic.wav")
    assert status == 200 and wav[:4] == b"RIFF"
    assert client.request("GET", "/api/recording/..%2Fsecret")[0] == 404


def test_bad_requests_are_400(served: tuple[EngineHost, _Client, BenchmarkServer]) -> None:
    _, client, _ = served
    status, payload, _ = client.request("POST", "/api/engine", {"device": "TPU"})
    assert status == 400 and "デバイス" in payload["error"]
    assert client.request("POST", "/api/live/stop", {})[0] == 409
    assert client.request("GET", "/nothing")[0] == 404


def test_shutdown_stops_the_server(served: tuple[EngineHost, _Client, BenchmarkServer]) -> None:
    _, client, server = served
    assert client.request("POST", "/api/shutdown", {})[0] == 200
    _wait(lambda: not server.test_thread.is_alive())  # type: ignore[attr-defined]


def test_shutdown_accepts_empty_body(
    served: tuple[EngineHost, _Client, BenchmarkServer],
) -> None:
    _, client, server = served
    assert server.force_exit_after == 0
    status, payload, _ = client.request("POST", "/api/shutdown", b"")
    assert status == 200 and payload.get("ok") is True
    _wait(lambda: not server.test_thread.is_alive())  # type: ignore[attr-defined]


def test_shutdown_unblocks_when_a_browser_keeps_the_socket() -> None:
    """HTTP/1.1 keep-alive (the browser) must not pin serve_forever."""
    host = _ready(_host())
    server = BenchmarkServer(("127.0.0.1", 0), host)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    sticky: http.client.HTTPConnection | None = None
    try:
        port = int(server.server_address[1])
        sticky = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        sticky.request(
            "GET",
            "/api/state",
            headers={"Host": f"127.0.0.1:{port}"},
        )
        sticky.getresponse().read()
        client = _Client(server)
        status, payload, headers = client.request("POST", "/api/shutdown", {})
        assert status == 200 and payload.get("ok") is True
        header_map = {str(k).lower(): v for k, v in headers.items()}
        assert header_map.get("connection") == "close"
        thread.join(5.0)
        assert not thread.is_alive()
    finally:
        if sticky is not None:
            try:
                sticky.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            server.shutdown()
        except Exception:  # noqa: BLE001
            pass
        try:
            server.server_close()
        except Exception:  # noqa: BLE001
            pass
        host.close()


# --- 発話（同じ話者が続く区間のまとめ） ----------------------------------------------


def test_file_run_and_report_carry_turns_only_with_text() -> None:
    host = _ready(_host())
    try:
        host.start_file(_wav(host.temp_dir / "t.wav"), "t.wav")
        run = _wait(lambda: (host.state()["file"] or {}).get("result"))
        assert run["turns"] and run["turns"][0]["parts"]
        assert "turns" not in host.state()["runs"][0]  # 一覧には本文を出さない
        assert "turns" not in host.report()["runs"][0]
        assert host.report(include_text=True)["runs"][0]["turns"]
    finally:
        host.close()


def test_live_state_sends_turns_from_the_requested_index() -> None:
    host = _ready(_host())
    try:
        host.start_live(None)
        first = _wait(lambda: (lambda d: d if d["turns"] else None)(host.live_state(0, 0)))
        assert first["turns_total"] == len(first["turns"])
        assert first["turns_stable"] <= first["turns_total"]
        later = host.live_state(0, first["turns_stable"])
        assert len(later["turns"]) == later["turns_total"] - first["turns_stable"]
        host.stop_live()
        done = _wait(lambda: (lambda d: d if d["state"] == "done" else None)(host.live_state()))
        assert done["turns_stable"] == done["turns_total"]  # 止めたら全部確定
        assert host.state()["runs"][-1]["kind"] == "live"
        assert host.report(include_text=True)["runs"][-1]["turns"]
    finally:
        host.close()


def test_page_offers_the_turn_view() -> None:
    from whisper_diarization_suite.benchmark.page import PAGE

    assert 'data-mode="turns"' in PAGE and "turn_since" in PAGE


# --- 発話のまとめ方を画面から変える ----------------------------------------------------


def test_turn_options_rebuild_recorded_turns() -> None:
    host = _ready(_host())
    try:
        assert host.state()["turn_options"] == host.state()["turn_defaults"]
        host.start_file(_wav(host.temp_dir / "long.wav", seconds=65.0), "long.wav")
        run = _wait(lambda: (host.state()["file"] or {}).get("result"))
        assert len(run["segments"]) >= 2
        # 話者なしの区間は、既定ではまとめない
        assert len(run["turns"]) == len(run["segments"])
        applied = host.set_turn_options({"merge_unknown": True, "max_gap_seconds": 60.0, "max_turn_seconds": 0})
        assert applied["merge_unknown"] is True and applied["max_turn_seconds"] == 0.0
        run = host.state()["file"]["result"]
        assert len(run["turns"]) == 1
        assert len(run["turns"][0]["parts"]) == len(run["segments"])  # 元の区間は変わらない
        report = host.report(include_text=True)
        assert report["turn_options"]["merge_unknown"] is True
        assert len(report["runs"][0]["turns"]) == 1
        # 送らなかった項目は今の値のまま
        assert host.set_turn_options({"max_gap_seconds": 2})["merge_unknown"] is True
    finally:
        host.close()


@pytest.mark.parametrize(
    "values",
    [
        {"max_gap_seconds": -1},
        {"max_gap_seconds": "3"},
        {"max_turn_seconds": True},
        {"max_turn_seconds": float("inf")},
        {"backchannel_seconds": 4000},
        {"merge_unknown": "yes"},
        {"unknown": 1},
    ],
)
def test_turn_options_are_validated(values: dict[str, Any]) -> None:
    host = _host()
    try:
        before = host.turn_options
        with pytest.raises(ValueError):
            host.set_turn_options(values)
        assert host.turn_options == before
    finally:
        host.close()


def test_live_turns_keep_the_open_turn_unstable() -> None:
    from whisper_diarization_suite.turns import TurnOptions
    from whisper_diarization_suite.types import TranscriptSegment
    from whisper_diarization_suite.benchmark.engine import _live_turns

    segments = [
        TranscriptSegment(0.0, 2.0, "はい", "A"),
        TranscriptSegment(2.5, 6.0, "それで", "B"),
        TranscriptSegment(3.0, 3.4, "うん", "A"),
        TranscriptSegment(6.2, 8.0, "続き", "B"),
    ]
    turns, stable = _live_turns(segments, TurnOptions(), running=True)
    assert [t.text for t in turns] == ["はい", "それで", "うん", "続き"] and stable == 3
    # 埋め込み turns は相槌吸収の並べ替えを持たない。録音中は末尾発話を未確定にする。
    turns, stable = _live_turns(segments, TurnOptions(absorb_backchannel=True), running=True)
    assert [t.text for t in turns] == ["はい", "それで", "うん", "続き"]
    assert stable < len(turns)
    turns, stable = _live_turns(segments, TurnOptions(absorb_backchannel=True), running=False)
    assert stable == len(turns)


def test_live_state_follows_changed_turn_options() -> None:
    host = _ready(_host(live_stream_factory=lambda device: _FakeStream(seconds=70.0)))
    try:
        host.start_live(None)
        _wait(lambda: len(host.live_state()["segments"]) >= 2)
        host.stop_live()
        done = _wait(lambda: (lambda d: d if d["state"] == "done" else None)(host.live_state()))
        assert done["turns_total"] == len(done["segments"])
        host.set_turn_options({"merge_unknown": True, "max_gap_seconds": 3600, "max_turn_seconds": 0})
        merged = host.live_state()
        assert merged["turns_total"] == 1 and merged["turns_stable"] == 1
        assert len(host.report(include_text=True)["runs"][-1]["turns"]) == 1
    finally:
        host.close()


def test_turn_options_endpoint(served: tuple[EngineHost, _Client, BenchmarkServer]) -> None:
    host, client, _ = served
    status, payload, _ = client.request("POST", "/api/turns/options", {"max_gap_seconds": 5})
    assert status == 200 and payload["turn_options"]["max_gap_seconds"] == 5.0
    assert host.turn_options.max_gap_seconds == 5.0
    status, payload, _ = client.request("POST", "/api/turns/options", {"max_gap_seconds": -1})
    assert status == 400 and "max_gap_seconds" in payload["error"]
    assert client.request("POST", "/api/turns/options", {"max_gap_seconds": 1}, token=False)[0] == 403
    assert client.request("GET", "/api/state")[1]["turn_options"]["max_gap_seconds"] == 5.0


def test_page_can_change_turn_options() -> None:
    from whisper_diarization_suite.benchmark.page import PAGE

    assert "/api/turns/options" in PAGE and "turn-settings-slot" in PAGE
    for name in ("max_gap_seconds", "max_turn_seconds", "merge_unknown", "absorb_backchannel", "backchannel_seconds"):
        assert f'"{name}"' in PAGE


# --- 動作条件 -----------------------------------------------------------------


def test_system_info_carries_requirements() -> None:
    host = _host()
    try:
        info = host.system()
        requirements = info["requirements"]
        assert requirements["overall"] in ("ok", "warn", "fail")
        assert {check["id"] for check in requirements["checks"]} >= {"os", "memory", "bundle", "cpu"}
        assert "gpu_driver" not in {check["id"] for check in requirements["checks"]}
        assert "openvino_gpu" not in {check["id"] for check in requirements["checks"]}
        assert info.get("product", {}).get("asr_default_device") == "CPU"
        assert host.report()["system"]["requirements"] == requirements
    finally:
        host.close()


def test_page_shows_requirements() -> None:
    from whisper_diarization_suite.benchmark.page import PAGE

    assert 'id="requirements-table"' in PAGE and "renderRequirements" in PAGE
    assert "<title>sherpa-embed-asr ベンチマーク</title>" in PAGE
    assert "CPU（既定）" in PAGE
    assert "openvino_model_dir" not in PAGE or "zipformer_model_dir" in PAGE


def test_cpu_features_never_raise() -> None:
    features = sysinfo.cpu_features()
    assert set(features) == {"avx", "avx2", "avx512f"}
    assert all(value in (True, False, None) for value in features.values())


def test_cpu_features_prefer_numpy_over_old_windows(monkeypatch) -> None:
    """古い Windows 10 は AVX2 のある CPU でも偽を返すので、numpy の CPUID を使う。"""
    import importlib

    fake = type("M", (), {"__cpu_features__": {"AVX": True, "AVX2": True, "AVX512F": False}})
    real = importlib.import_module
    monkeypatch.setattr(
        sysinfo.importlib, "import_module",
        lambda name: fake if name.endswith("_multiarray_umath") else real(name),
    )
    assert sysinfo.cpu_features() == {"avx": True, "avx2": True, "avx512f": False}

    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(sysinfo.importlib, "import_module", missing)
    assert sysinfo._numpy_cpu_features() is None


def test_close_right_after_stop_waits_for_the_finish() -> None:
    """「停止」の直後に閉じても、後始末が終わってからパイプラインを閉じる（結果が残る）。"""
    host = _ready(_host(live_stream_factory=lambda device: _FakeStream(seconds=30.0)))
    host.start_live(None)
    _wait(lambda: host.live_state()["heard_seconds"] >= 10)
    host.stop_live()
    host.close()
    runs = host.report(include_text=True)["runs"]
    assert runs[-1]["kind"] == "live" and runs[-1]["error"] is None
    assert runs[-1]["segments"]


def test_live_timeline_is_bounded_and_keeps_peaks() -> None:
    from whisper_diarization_suite.benchmark import engine as bench_engine

    timeline: list[dict[str, float]] = []
    total = bench_engine.MAX_TIMELINE_POINTS * 3 + 7
    for i in range(total):
        spike = 9.0 if i == total // 2 else 0.1
        bench_engine._append_timeline(timeline, {"t": float(i), "lag": spike, "backlog": spike, "shedding": 0})
    assert len(timeline) <= bench_engine.MAX_TIMELINE_POINTS
    assert max(p["lag"] for p in timeline) == 9.0  # 山はまとめても残る
    assert timeline[0]["t"] == 0.0
    assert [p["t"] for p in timeline] == sorted(p["t"] for p in timeline)


def test_old_runs_keep_only_their_summary() -> None:
    from whisper_diarization_suite.benchmark import engine as bench_engine

    host = _host()
    try:
        with host._lock:
            for i in range(bench_engine.MAX_FULL_RUNS + 3):
                host._add_run({"kind": "file", "name": f"f{i}", "segments": [{"text": "x"}], "turns": [],
                               "text": "x", "compute_rtf": 0.1})
            runs = list(host._runs)
        assert len(runs) == bench_engine.MAX_FULL_RUNS + 3  # 一覧からは消えない
        for run in runs[:3]:
            assert run["trimmed"] is True and "segments" not in run and "text" not in run
            assert run["compute_rtf"] == 0.1
        for run in runs[3:]:
            assert "segments" in run and "trimmed" not in run
    finally:
        host.close()
