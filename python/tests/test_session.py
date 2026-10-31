"""StreamingSession: non-blocking push, drop-with-silence, shedding."""

from __future__ import annotations

import threading
import time
import unittest

import numpy as np

from asr_sherpa_lfm.session import PushResult, StreamingSession, wait_until_idle


class _Cfg:
    sample_rate = 16000
    emit_partials = True


class _Engine:
    def __init__(self, delay: float = 0.0, fail_after: int = -1) -> None:
        self.config = _Cfg()
        self.on_event = None
        self.delay = delay
        self.fail_after = fail_after
        self.samples = 0
        self.calls = 0
        self.flushed = False
        self.shedding_level = 0
        self.levels: list[int] = []
        self.gate = threading.Event()
        self.gate.set()

    def reset(self) -> None:
        self.samples = 0

    def push_pcm(self, chunk) -> None:  # noqa: ANN001
        self.gate.wait()
        self.calls += 1
        if self.calls == self.fail_after:
            raise RuntimeError("decoder exploded")
        time.sleep(self.delay)
        self.samples += len(chunk)
        self.levels.append(self.shedding_level)
        if self.on_event:
            self.on_event({"type": "final", "text": str(self.calls)})

    def flush(self) -> None:
        self.flushed = True


class StreamingSessionTests(unittest.TestCase):
    def test_push_returns_immediately_and_stop_drains(self) -> None:
        eng = _Engine(delay=0.02)
        events: list[dict] = []
        with StreamingSession(eng, events.append) as live:
            t = time.perf_counter()
            for _ in range(10):
                self.assertIs(live.push(np.zeros(1600, np.float32)), PushResult.QUEUED)
            self.assertLess(time.perf_counter() - t, 0.05)
        self.assertEqual(eng.samples, 16000)
        self.assertTrue(eng.flushed)
        self.assertEqual(sum(e["type"] == "final" for e in events), 10)

    def test_overflow_drops_but_keeps_timeline(self) -> None:
        eng = _Engine()
        eng.gate.clear()  # worker stuck → backlog grows
        live = StreamingSession(eng, max_backlog_seconds=0.5, shed_seconds=0)
        live.start()
        results = [live.push(np.ones(1600, np.float32)) for _ in range(8)]
        self.assertIn(PushResult.DROPPED, results)
        eng.gate.set()
        live.stop()
        self.assertEqual(eng.samples, 8 * 1600)  # silence substituted
        self.assertGreater(live.status().dropped_seconds, 0)

    def test_load_shedding_levels_and_restore(self) -> None:
        eng = _Engine()
        eng.gate.clear()
        events: list[dict] = []
        live = StreamingSession(eng, events.append, max_backlog_seconds=0, shed_seconds=0.2)
        live.start()
        for _ in range(10):
            live.push(np.zeros(1600, np.float32))  # 1.0 s backlog
        eng.gate.set()
        self.assertTrue(wait_until_idle(live))
        live.stop()
        self.assertEqual(max(eng.levels), 2)
        self.assertEqual(eng.shedding_level, 0)  # reset when the session ends
        kinds = [e.get("text") for e in events if e["type"] == "metrics"]
        self.assertIn("load_shedding", kinds)
        self.assertIn("load_restored", kinds)
        self.assertTrue(eng.config.emit_partials)  # restored

    def test_worker_error_raised_from_stop(self) -> None:
        eng = _Engine(fail_after=2)
        live = StreamingSession(eng)
        live.start()
        live.push(np.zeros(160, np.float32))
        live.push(np.zeros(160, np.float32))
        time.sleep(0.1)
        self.assertIs(live.push(np.zeros(160, np.float32)), PushResult.FAILED)
        with self.assertRaises(RuntimeError):
            live.stop()

    def test_callback_errors_do_not_stop_session(self) -> None:
        eng = _Engine()

        def bad(_ev):  # noqa: ANN001
            raise ValueError("ui bug")

        with StreamingSession(eng, bad) as live:
            live.push(np.zeros(160, np.float32))
        self.assertEqual(eng.samples, 160)
        self.assertGreaterEqual(live.status().callback_failures, 1)


if __name__ == "__main__":
    unittest.main()
