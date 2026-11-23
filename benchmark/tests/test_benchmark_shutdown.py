"""ベンチマークのエンジン（EngineHost）の終了処理: 読み込み中・録音中・二重の close()。

``RealtimePipeline.close()`` の約束（待ち切れなければ TimeoutError、そのときアプリは
プロセスを終える）を、ベンチマークのアプリが守るかを確かめる。
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

import test_benchmark as fake
from whisper_diarization_suite.benchmark import engine as engine_module
from whisper_diarization_suite.benchmark.engine import (
    BusyError,
    EngineHost,
    exit_if_not_released,
    suggest_from_rows,
)
from whisper_diarization_suite.types import TranscriptSegment


class _BlockingPipeline(fake._FakePipeline):
    """読み込み（warmup）が ``release`` まで終わらないパイプライン（長いモデル読み込みの代わり）。"""

    def __init__(self, release: threading.Event, device: str = "CPU") -> None:
        super().__init__(device)
        self.release = release

    def start_warmup(self):  # noqa: ANN201
        from concurrent.futures import Future

        future: Future[float] = Future()
        self.loading = True

        def work() -> None:
            self.release.wait(30.0)
            self.ready = True
            self.loading = False
            future.set_result(30.0)

        threading.Thread(target=work, name="blocking-warmup", daemon=True).start()
        return future

    def close(self, timeout: float = 30.0) -> None:
        # RealtimePipeline.close(): TimeoutError when the load cannot stop in time.
        if not self.release.wait(timeout):
            raise TimeoutError("still loading")


class _SlowPipeline(fake._FakePipeline):
    """1 フレームに 0.05 秒かかる（処理の重い PC の代わり）。"""

    def push_pcm(self, frame: np.ndarray) -> None:
        time.sleep(0.05)
        super().push_pcm(frame)


def test_close_while_loading_gives_up_quickly_and_refuses_new_loads() -> None:
    release = threading.Event()
    host = EngineHost(
        pipeline_factory=lambda device: _BlockingPipeline(release, device),
        system_info=fake._system,
        idle_stop_seconds=float("inf"),
    )
    try:
        host.load("CPU")
        assert host.state()["engine"]["loading"]
        started = time.monotonic()
        released = host.close()
        assert released is False  # 読み込みは止められない → 呼び出し側がプロセスを終える
        assert time.monotonic() - started < 10.0  # 30 秒待たない
        with pytest.raises(BusyError, match="終了しています"):
            host.load("CPU")
        assert host.close() is False  # 2 回目は同じ結果をすぐ返す
    finally:
        release.set()


def test_close_during_live_records_what_was_done(monkeypatch) -> None:
    monkeypatch.setattr(engine_module, "_FINISH_GRACE_SECONDS", 0.5)
    host = EngineHost(
        pipeline_factory=lambda device: _SlowPipeline(device),
        live_stream_factory=lambda device: fake._FakeStream(seconds=300.0),
        system_info=fake._system,
        idle_stop_seconds=float("inf"),
    )
    host.load("CPU")
    fake._wait(lambda: host.state()["engine"]["ready"])
    host.start_live(None)
    fake._wait(lambda: host.live_state()["heard_seconds"] >= 6)
    started = time.monotonic()
    assert host.close() is True
    assert time.monotonic() - started < 15.0  # 残りの音声（300 秒分）を待たない
    runs = host.report(include_text=True)["runs"]
    assert runs and runs[-1]["kind"] == "live"
    assert runs[-1]["segments"]  # 終了までに確定した分は残る
    assert runs[-1]["heard_seconds"] < 300


def test_concurrent_close_runs_once(monkeypatch) -> None:
    host = fake._ready(fake._host(idle_stop_seconds=float("inf")))
    pipeline = host._pipeline
    assert pipeline is not None
    calls: list[float | None] = []
    real_close = pipeline.close

    def counting(timeout: float | None = None) -> None:
        calls.append(timeout)
        time.sleep(0.2)
        real_close(timeout)

    monkeypatch.setattr(pipeline, "close", counting)
    results: list[bool] = []
    threads = [threading.Thread(target=lambda: results.append(host.close())) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10.0)
    assert results == [True, True, True]
    assert len(calls) == 1


def test_exit_only_when_models_were_not_released(monkeypatch, capsys) -> None:
    exits: list[int] = []
    monkeypatch.setattr(engine_module.os, "_exit", exits.append)
    exit_if_not_released(True)
    assert exits == []
    exit_if_not_released(False)
    assert exits == [0]
    assert "待たずに終了します" in capsys.readouterr().err


def test_zipformer_pipeline_close_releases_the_engine() -> None:
    """close() must close SimulateStreamingAsr (finalizer threads, LLM worker)."""
    from zipformer_pipeline import ZipformerRealtimePipeline

    class _Engine:
        closed = 0

        def close(self) -> None:
            self.closed += 1

    pipe = ZipformerRealtimePipeline("CPU")
    eng = _Engine()
    pipe.streaming_engine = eng
    pipe.ready = True
    pipe.close()
    pipe.close()  # idempotent
    assert eng.closed == 1
    assert pipe.streaming_engine is None and not pipe.ready


def test_state_releases_lock_before_voiceprint_query() -> None:
    """File progress (native callback) must not wait on state()'s voiceprint.

    Web / console poll ``state()`` while a C++ worker emits finals. If
    ``state()`` holds the host lock during ``voiceprint_state()`` (C++
    WorkLock), the two wait on each other and both transcription and 終了
    freeze.
    """
    entered = threading.Event()
    release = threading.Event()
    armed = threading.Event()

    class _SlowVoiceprint(fake._FakePipeline):
        def voiceprint_state(self) -> dict:  # noqa: ANN401
            if not armed.is_set():
                return {"enabled": True, "profiles": [], "suggestions": []}
            entered.set()
            release.wait(5.0)
            return {"enabled": True, "profiles": [], "suggestions": []}

    host = fake._ready(
        fake._host(pipeline_factory=lambda device: _SlowVoiceprint(device))
    )
    armed.set()
    waiter = threading.Thread(target=host.state, name="state-vp", daemon=True)
    try:
        waiter.start()
        assert entered.wait(2.0)
        job = engine_module._FileJob(name="hang.wav")
        host._file = job
        started = time.monotonic()
        host._file_progress(
            job, {"type": "position", "position": 1.0, "duration": 2.0}
        )
        assert time.monotonic() - started < 1.0
        assert job.position == pytest.approx(1.0)
    finally:
        release.set()
        waiter.join(2.0)
        host.close()


def test_suggest_from_rows_ranks_without_the_engine() -> None:
    """One row per speaker: unknown before a confident identification, short and user-named rows omitted."""
    rows = [
        TranscriptSegment(0.0, 0.4, "短い", speaker="spk_0", speaker_status="unknown"),
        TranscriptSegment(
            1.0, 5.0, "未知", speaker="spk_0", engine_speaker="spk_0",
            speaker_status="unknown", speaker_confidence=0.2,
        ),
        TranscriptSegment(
            6.0, 10.0, "確認", speaker="佐藤", engine_speaker="spk_1",
            speaker_status="identified", speaker_confidence=0.9, speaker_name="佐藤",
        ),
        TranscriptSegment(
            11.0, 14.0, "手で付けた", speaker="鈴木", speaker_by="user",
        ),
    ]
    got = suggest_from_rows(rows)
    assert [row["speaker"] for row in got] == ["spk_0", "佐藤"]
    assert got[0]["why"] == "new_voice"
    assert got[1]["why"] == "check_identification"
    assert got[0]["t0"] == pytest.approx(1.0)
    assert got[0]["score"] > got[1]["score"]


def test_running_file_does_not_read_voiceprint_from_the_engine() -> None:
    """The transcript poll must not take the finalizer lock while a file runs."""
    calls: list[bool] = []

    class _Recording(fake._FakePipeline):
        def voiceprint_state(self, *, read_engine: bool = True) -> dict:  # noqa: ANN401
            calls.append(read_engine)
            return {
                "enabled": True,
                "available": True,
                "profiles": [{"id": "sato", "name": "佐藤"}],
                "suggestions": [{"t0": 9.0, "speaker": "from-engine"}],
            }

    host = EngineHost(
        pipeline_factory=lambda device: _Recording(device),
        system_info=fake._system,
        idle_stop_seconds=float("inf"),
    )
    host._pipeline = _Recording()
    host._pipeline.ready = True
    host._voiceprint_profiles = [{"id": "cached", "name": "キャッシュ"}]
    job = engine_module._FileJob(name="dialogue.wav")
    job.segments = [
        TranscriptSegment(
            0.0, 3.0, "こんにちは", speaker="spk_0", engine_speaker="spk_0",
            speaker_status="unknown", speaker_confidence=0.1,
        ),
    ]
    host._file = job
    running = host.state()
    vp = running["engine"]["voiceprint_state"]
    assert calls == [False]
    assert vp["profiles"] == [{"id": "cached", "name": "キャッシュ"}]
    assert vp["suggestions"][0]["speaker"] == "spk_0"
    assert vp["suggestions"][0]["why"] == "new_voice"

    host._file = None
    idle = host.state()
    assert calls[-1] is True
    assert host._voiceprint_profiles == [{"id": "sato", "name": "佐藤"}]
    assert idle["engine"]["voiceprint_state"]["suggestions"] == []
    host.close()
