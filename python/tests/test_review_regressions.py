"""Model-free regression tests of the whole-code review (one test per defect)."""

from __future__ import annotations

import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from sherpa_embed_asr.capture import ReconnectingCapture, sounddevice_opener
from sherpa_embed_asr.errors import CaptureError
from sherpa_embed_asr.journal import read_journal
from sherpa_embed_asr.live import LiveTranscriber
from sherpa_embed_asr.metrics import RtfAccumulator
from sherpa_embed_asr.session import StreamingSession
from sherpa_embed_asr.transcript import TranscriptStore


class _Engine:
    def __init__(self) -> None:
        self.config = SimpleNamespace(sample_rate=16000, emit_partials=False)
        self.on_event = None
        self.received: list[np.ndarray] = []

    def push_pcm(self, x: np.ndarray) -> None:
        self.received.append(np.asarray(x).copy())
        if self.on_event:
            self.on_event({"type": "final", "text": "x"})

    def flush(self) -> None:
        pass

    def reset(self) -> None:
        pass


class JournalTests(unittest.TestCase):
    def _read(self, data: bytes) -> list[dict]:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "j.jsonl"
            p.write_bytes(data)
            return read_journal(p)

    def test_write_torn_inside_a_character(self) -> None:
        whole = '{"text":"一"}\n'.encode()
        torn = '{"text":"二'.encode()[:-1]
        self.assertEqual(self._read(whole + torn), [{"text": "一"}])

    def test_line_separator_inside_a_text(self) -> None:
        rows = self._read('{"text":"a\u2028b"}\r\n{"text":"c"}\n'.encode())
        self.assertEqual([r["text"] for r in rows], ["a\u2028b", "c"])


class TranscriptTextEventTests(unittest.TestCase):
    def test_native_text_events_match_on_the_wall_clock(self) -> None:
        t = TranscriptStore()
        for i, text in enumerate(("一つ目", "二つ目")):
            t.add_event({"type": "final", "text": text, "speech_t0": 1.0 + i, "speech_t1": 1.8 + i,
                         "t0_unix": 1.7e9 + i, "t1_unix": 1.7e9 + i + 0.8})
        t.add_event({"type": "normalized", "text": "2つ目", "t0_unix": 1.7e9 + 1, "t1_unix": 1.7e9 + 1.8})
        t.add_event({"type": "correction", "applied": True, "text": "1つ目", "t0_unix": 1.7e9, "t1_unix": 1.7e9 + 0.8})
        self.assertEqual([(s.text, s.normalized) for s in t.segments], [("1つ目", None), ("二つ目", "2つ目")])


class PartialMetricsTests(unittest.TestCase):
    def test_a_native_partial_counts_once(self) -> None:
        from sherpa_embed_asr.native_abi import _AsrEvent
        from sherpa_embed_asr.native_engine import EVENT_NAMES, NativeStreamingAsr

        eng = NativeStreamingAsr.__new__(NativeStreamingAsr)
        eng.metrics = RtfAccumulator()
        eng.provider_used = "cpu"
        eng._pending = []
        eng._ev_lock = threading.RLock()
        eng.diarizer = None
        got: list[dict] = []
        eng._emit = got.append  # type: ignore[method-assign]
        ev = _AsrEvent()
        ev.type = next(k for k, v in EVENT_NAMES.items() if v == "partial")
        ev.text = "あ".encode()
        ev.audio_sec, ev.wall_sec = 1.0, 0.25
        eng._handle_event(ev)
        self.assertEqual([e["type"] for e in got], ["partial"])
        self.assertEqual(eng.metrics.partial_calls, 1)
        self.assertAlmostEqual(eng.metrics.partial_wall_sec, 0.25)


class SessionAbortTests(unittest.TestCase):
    def test_abort_from_on_event_on_the_worker(self) -> None:
        eng = _Engine()
        raised: list[BaseException] = []
        done = threading.Event()

        def on_event(ev: dict) -> None:
            if ev.get("type") != "final":
                return
            try:
                ses.abort()
            except BaseException as exc:  # noqa: BLE001
                raised.append(exc)
            done.set()

        ses = StreamingSession(eng, on_event)
        ses.start()
        worker = ses._thread
        ses.push(np.zeros(1600, np.float32))
        self.assertTrue(done.wait(5))
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(raised, [])
        self.assertIsNone(ses._thread)


class CaptureTests(unittest.TestCase):
    def test_reopened_device_without_audio_gives_up(self) -> None:
        """A device that opens but never delivers: one outage, bounded by reconnect_seconds."""
        now = [0.0]
        opens = [0]

        def opener():
            opens[0] += 1
            if opens[0] > 100:
                raise AssertionError("endless reconnect loop")
            now[0] += 1.0

            def gen():
                if opens[0] == 1:
                    yield np.ones(1600, np.float32)
                raise OSError("gone")

            return gen()

        lost, restored = [], []
        cap = ReconnectingCapture(opener, reconnect_seconds=5, retry_interval=0, on_lost=lost.append,
                                  on_restored=lambda: restored.append(1), clock=lambda: now[0])
        self.assertEqual(sum(c.size for c in cap), 1600)
        self.assertLess(opens[0], 10)
        self.assertEqual((len(lost), len(restored), cap.reconnects), (1, 0, 0))

    def test_device_errors_surface_at_open_and_blocks_have_no_joins(self) -> None:
        class Stream:
            fail = True

            def __init__(self, callback, **_kw) -> None:
                self.callback = callback

            def start(self) -> None:
                if Stream.fail:
                    raise OSError("device busy")
                t = np.arange(48000) / 48000.0
                x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32).reshape(-1, 1)
                for i in range(0, len(x), 4800):
                    self.callback(x[i:i + 4800], 4800, None, None)

            def stop(self) -> None:
                pass

            def close(self) -> None:
                pass

        sd = SimpleNamespace(InputStream=Stream, query_devices=lambda *_a: {
            "default_samplerate": 48000.0, "max_input_channels": 1})
        with mock.patch.dict("sys.modules", {"sounddevice": sd}):
            with self.assertRaises(CaptureError):
                next(iter(ReconnectingCapture(sounddevice_opener())))
            Stream.fail = False
            it = iter(sounddevice_opener()())
            y = np.concatenate([next(it) for _ in range(10)])
            it.close()
        want = 0.5 * np.sin(2 * np.pi * 440 * np.arange(y.size) / 16000.0)
        self.assertGreater(y.size, 15900)
        self.assertLess(float(np.abs(y - want)[100:].max()), 0.01)

    def test_live_transcriber_starts_again_after_stop(self) -> None:
        eng = _Engine()
        live = LiveTranscriber(eng, opener=lambda: iter([np.ones(1600, np.float32)]), reconnect_seconds=0)
        for _ in range(2):
            live.start()
            live._thread.join(5)
            live.stop()
        self.assertEqual(sum(x.size for x in eng.received), 3200)


class InstallRootTests(unittest.TestCase):
    def test_env_root_is_used_by_the_native_helpers(self) -> None:
        from sherpa_embed_asr.install_root import default_root

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"SHERPA_EMBED_ASR_ROOT": d}):
            self.assertEqual(default_root(), Path(d).resolve())
            self.assertEqual(default_root("."), Path(".").resolve())


if __name__ == "__main__":
    unittest.main()
