"""ベンチマークのエンジン（EngineHost）の終了処理: 読み込み中・録音中・二重の close()。

``RealtimePipeline.close()`` の約束（待ち切れなければ TimeoutError、そのときアプリは
プロセスを終える）を、ベンチマークのアプリが守るかを確かめる。
"""

from __future__ import annotations

import threading
import time
from dataclasses import replace

import numpy as np
import pytest

import test_benchmark as fake
from whisper_diarization_suite.benchmark import engine as engine_module
from whisper_diarization_suite.benchmark.engine import BusyError, EngineHost, exit_if_not_released
from whisper_diarization_suite.config import PipelineConfig
from whisper_diarization_suite.pipeline import RealtimePipeline


class _BlockingVad(fake._WholeVad):
    """読み込み（warmup）の中で、``release`` が立つまで止まる VAD（GPU の長いコンパイルの代わり）。"""

    def __init__(self, release: threading.Event) -> None:
        self.release = release
        self.calls = 0

    def speech_spans(self, samples: np.ndarray, sample_rate: int) -> list[tuple[float, float]]:
        self.calls += 1
        if self.calls == 1:
            self.release.wait(30.0)
        return super().speech_spans(samples, sample_rate)


class _SlowAsr(fake._Asr):
    """1 窓に 0.3 秒かかる ASR（溜まった音声の処理に時間がかかる PC の代わり）。"""

    def transcribe(self, samples: np.ndarray, sample_rate: int, **kwargs: object) -> list:  # type: ignore[override]
        time.sleep(0.3)
        return super().transcribe(samples, sample_rate, **kwargs)  # type: ignore[arg-type]


def _config() -> PipelineConfig:
    return replace(
        PipelineConfig.windows_cpu(overlap_transcription=False),
        condition_audio=False,
        hallucination_retry=False,
        carry_prompt=False,
        decode_layout="timeline",
        timeline_seconds=10.0,
    )


def test_close_while_loading_gives_up_quickly_and_refuses_new_loads() -> None:
    release = threading.Event()
    host = EngineHost(
        pipeline_factory=lambda device: RealtimePipeline(
            _config(), transcriber=fake._Asr(), diarizer=None, vad=_BlockingVad(release)
        ),
        system_info=fake._system,
        idle_stop_seconds=float("inf"),
    )
    try:
        host.load("AUTO")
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


def test_close_during_live_with_a_backlog_records_what_was_done(monkeypatch) -> None:
    monkeypatch.setattr(engine_module, "_FINISH_GRACE_SECONDS", 0.5)
    host = EngineHost(
        pipeline_factory=lambda device: RealtimePipeline(
            _config(), transcriber=_SlowAsr(), diarizer=None, vad=fake._WholeVad()
        ),
        live_stream_factory=lambda device: fake._FakeStream(seconds=300.0),
        system_info=fake._system,
        idle_stop_seconds=float("inf"),
    )
    host.load("AUTO")
    fake._wait(lambda: host.state()["engine"]["ready"])
    host.start_live(None)
    fake._wait(lambda: host.live_state()["heard_seconds"] >= 200)  # 処理より速く溜まる
    started = time.monotonic()
    assert host.close() is True
    assert time.monotonic() - started < 15.0  # 300 秒分の処理を待ち切らない
    runs = host.report(include_text=True)["runs"]
    assert runs and runs[-1]["kind"] == "live"
    assert len(runs[-1]["segments"]) < 30  # 残りは捨てた（全部なら 30 窓）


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
