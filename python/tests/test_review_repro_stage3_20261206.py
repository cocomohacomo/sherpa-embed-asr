"""Stage-3 lifecycle regression tests using an injected model-free fake engine."""
from __future__ import annotations

import threading
import unittest
from collections import deque
from types import SimpleNamespace

import numpy as np

from sherpa_embed_asr.api import Transcriber


class FakeEngine:
    def __init__(self, *, fail_flush: bool = False) -> None:
        self._handle = object()
        self.fail_flush = fail_flush
        self.pushed: list[np.ndarray] = []
        self._lib = SimpleNamespace(asr_engine_stats_json=object())
        self.diarizer = None

    def push_pcm(self, pcm: np.ndarray) -> None:
        self.pushed.append(np.asarray(pcm).copy())

    def _read_text(self, _function) -> str:
        return '{"stream_offset_sec":0.0}'

    def flush(self) -> None:
        if self.fail_flush:
            raise RuntimeError("injected flush failure")

    def wait_text(self, _timeout: float) -> None:
        pass

    def drain(self) -> None:
        pass

    def export(self, _fmt: str) -> str:
        return '{"segments":[],"speakers":[]}'

    def reset(self) -> None:
        pass

    def clear_transcript(self) -> None:
        pass

    def close(self) -> None:
        self._handle = None


def make_transcriber(*, fail_flush: bool = False) -> Transcriber:
    # Bypass __init__: these tests target the Python wrapper state machine,
    # not model discovery, native library loading, or ASR inference.
    asr = Transcriber.__new__(Transcriber)
    asr.engine = FakeEngine(fail_flush=fail_flush)
    asr._lock = threading.RLock()
    asr._queue = deque()
    asr._finals = {}
    asr._final_text = []
    asr._resampler = None
    asr._active = False
    asr._queueing = True
    asr._base = 0.0
    asr._samples = 0
    asr._pcm_byte_remainder = b""
    asr._closed = False
    asr.on_event = None
    asr.raw_events = False
    return asr


class TranscriberLifecycleReproductionTests(unittest.TestCase):
    def test_invalid_sample_rate_does_not_start_stream(self) -> None:
        asr = make_transcriber()
        with self.assertRaises(ValueError):
            asr.feed(np.array([0.1], dtype=np.float32), sample_rate=-1)
        self.assertFalse(asr._active)
        self.assertIsNone(asr._resampler)

    def test_zero_sample_rate_is_rejected(self) -> None:
        asr = make_transcriber()
        with self.assertRaises(ValueError):
            asr.feed(np.array([0.1], dtype=np.float32), sample_rate=0)
        self.assertFalse(asr._active)
        self.assertEqual(asr.engine.pushed, [])

    def test_finish_failure_closes_engine_and_clears_stream(self) -> None:
        asr = make_transcriber(fail_flush=True)
        asr._begin()
        with self.assertRaisesRegex(RuntimeError, "injected flush failure"):
            asr.finish()
        self.assertFalse(asr._active)
        self.assertTrue(asr.closed)

    def test_close_clears_stream_and_rejects_reuse(self) -> None:
        asr = make_transcriber()
        asr._begin()
        asr.close()
        self.assertIsNone(asr.engine._handle)
        self.assertFalse(asr._active)
        with self.assertRaisesRegex(RuntimeError, "transcriber is closed"):
            asr.feed(np.array([0.1], dtype=np.float32))
        with self.assertRaisesRegex(RuntimeError, "transcriber is closed"):
            asr.finish()
    def test_refused_close_leaves_the_stream_intact(self) -> None:
        # close() from inside on_event is refused by the engine: nothing of
        # the Python stream may be cleared then
        asr = make_transcriber()
        asr._begin()
        asr._pcm_byte_remainder = b"\x01"
        asr._final_text.append("kept")

        def refuse() -> None:
            raise RuntimeError("close() from inside on_event")

        asr.engine.close = refuse
        with self.assertRaises(RuntimeError):
            asr.close()
        self.assertTrue(asr._active)
        self.assertFalse(asr.closed)
        self.assertEqual(asr._pcm_byte_remainder, b"\x01")
        self.assertEqual(asr._final_text, ["kept"])

    def test_odd_byte_chunks_are_carried_across_feed_calls(self) -> None:
        asr = make_transcriber()
        asr.feed(bytes((1,)), sample_rate=16000)
        self.assertEqual(asr.engine.pushed, [])
        asr.feed(bytes((0, 2)), sample_rate=16000)
        self.assertEqual(len(asr.engine.pushed), 1)
        self.assertAlmostEqual(float(asr.engine.pushed[0][0]), 1.0 / 32768.0)
        asr.feed(bytes((0,)), sample_rate=16000)
        self.assertEqual(len(asr.engine.pushed), 2)
        self.assertAlmostEqual(float(asr.engine.pushed[1][0]), 2.0 / 32768.0)
        asr.close()

    def test_finish_pushes_resampler_tail_before_native_flush(self) -> None:
        asr = make_transcriber()
        asr.feed(np.ones(30, dtype=np.float32), sample_rate=48000)
        before = sum(chunk.size for chunk in asr.engine.pushed)
        self.assertEqual(before, 1)
        transcript = asr.finish()
        total = sum(chunk.size for chunk in asr.engine.pushed)
        self.assertEqual(total, 10)
        self.assertEqual(transcript.duration, round(10 / 16000, 3))
        self.assertFalse(asr._active)
    def test_empty_stream_can_change_rate_before_first_sample(self) -> None:
        asr = make_transcriber()
        asr.feed(np.zeros(0, dtype=np.float32), sample_rate=16000)
        asr.feed(np.array([0.5], dtype=np.float32), sample_rate=48000)
        self.assertEqual(asr._resampler.src_rate, 48000)
        asr.close()
    def test_sample_rate_change_is_rejected_with_pending_byte(self) -> None:
        asr = make_transcriber()
        asr.feed(bytes((1,)), sample_rate=16000)
        with self.assertRaisesRegex(ValueError, "sample_rate changed within a stream"):
            asr.feed(bytes((0,)), sample_rate=48000)
        self.assertEqual(asr._pcm_byte_remainder, bytes((1,)))
        asr.close()
    def test_incomplete_byte_at_finish_is_rejected_and_closes(self) -> None:
        asr = make_transcriber()
        asr.feed(bytes((1,)), sample_rate=16000)
        with self.assertRaisesRegex(ValueError, "incomplete int16 PCM sample"):
            asr.finish()
        self.assertTrue(asr.closed)
        self.assertFalse(asr._active)


if __name__ == "__main__":
    unittest.main()
