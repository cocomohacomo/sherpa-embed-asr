"""The library's two steps on screen (docs/POSTPROCESS.md §7): a final shows
the ASR's text first (stage "asr", with its lag after the speech end), its
正文 replaces it (stage "text", with its own lag)."""

from __future__ import annotations

import threading
import time

import zipformer_pipeline as zp
from whisper_diarization_suite.benchmark.engine import latency_summary


def _pipe(text_follows: bool):
    pipe = zp.ZipformerRealtimePipeline.__new__(zp.ZipformerRealtimePipeline)
    pipe._live_lock = threading.Lock()
    pipe._live_board = zp.PartialBoard()
    pipe._live_finals, pipe._live_final_evs = [], []
    pipe._live_by_unix, pipe._live_track = {}, []
    pipe._live_names = zp._SpeakerNames()
    pipe._live_clock, pipe._live_arrived = zp.FeedClock(), {}
    pipe._live_final_at = []
    pipe.text_follows = text_follows
    pipe.relabel_rev = 0
    return pipe


def test_asr_text_first_then_its_seibunka() -> None:
    pipe = _pipe(True)
    now = time.monotonic()
    for k in range(1, 51):  # 5 s fed, 0.1 s steps, the last 1 s ago
        pipe._live_clock.fed(k / 10.0, now - 1.0 - (50 - k) / 10.0)
    pipe._on_live_event({"type": "final", "text": "きょうはいいてんき", "raw_text": "きょうはいいてんき",
                         "t0": 1.0, "t1": 3.2, "speech_t0": 1.0, "speech_t1": 3.0, "t0_unix": 100.0})
    # the final waits for its 正文 (its provisional line stays): one change on screen
    assert pipe.drain_live_finals() == []
    seg = pipe._live_finals[0]
    assert seg.stage == "asr" and 2.5 < seg.asr_lag < 3.5  # fed at 3.0 s = 2 s + 1 s ago
    pipe._on_live_event({"type": "normalized", "text": "今日はいい天気。", "original": "きょうはいいてんき",
                         "t0_unix": 100.0})
    assert pipe.drain_live_finals() == [seg]
    assert seg.text == "今日はいい天気。" and seg.raw_text == "きょうはいいてんき"
    assert seg.stage == "text" and 0.0 <= seg.text_lag < 0.5
    lat = latency_summary([seg])
    assert lat["asr"]["n"] == 1 and lat["text"]["n"] == 1 and lat["waiting"] == 0


def test_one_step_when_no_text_follows() -> None:
    pipe = _pipe(False)
    pipe._live_clock.fed(5.0, time.monotonic())
    pipe._on_live_event({"type": "final", "text": "はい。", "t0": 0.0, "t1": 1.0, "speech_t1": 0.8, "t0_unix": 1.0})
    seg = pipe.drain_live_finals()[0]
    assert seg.stage == "" and seg.asr_lag is not None and seg.text_lag is None
    assert latency_summary([seg])["text"] is None


def test_feed_clock_maps_stream_seconds() -> None:
    c = zp.FeedClock()
    assert c.wall_at(1.0) is None
    c.fed(0.1, 10.0)
    c.fed(0.2, 10.1)
    c.fed(0.2, 99.0)  # not past the last: ignored
    assert c.wall_at(0.05) == 10.0 and c.wall_at(0.15) == 10.1 and c.wall_at(5.0) == 10.1


def test_a_late_seibunka_shows_the_asr_text_first_and_keeps_the_order() -> None:
    pipe = _pipe(True)
    pipe._live_clock.fed(10.0, time.monotonic())
    for k, t in enumerate((1.0, 3.0)):
        pipe._on_live_event({"type": "final", "text": f"だい{k}", "t0": t, "t1": t + 1, "speech_t1": t + 1,
                             "t0_unix": 100.0 + t})
    pipe._on_live_event({"type": "normalized", "text": "第1", "original": "だい1", "t0_unix": 103.0})
    assert pipe.drain_live_finals() == []        # the second has its 正文, the first not: order kept
    pipe._live_final_at[0] -= zp.FINAL_HOLD_SEC  # the first waited long enough
    out = pipe.drain_live_finals()
    assert [s.text for s in out] == ["だい0", "第1"] and out[0].stage == "asr"


def test_the_end_of_a_run_releases_every_final() -> None:
    pipe = _pipe(True)
    pipe._live_clock.fed(5.0, time.monotonic())
    pipe._on_live_event({"type": "final", "text": "はい", "t0": 0.0, "t1": 1.0, "speech_t1": 1.0, "t0_unix": 1.0})
    assert pipe.drain_live_finals() == []
    assert [s.text for s in pipe.drain_live_finals(everything=True)] == ["はい"]
