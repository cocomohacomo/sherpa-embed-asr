"""StreamingSession / SpillBuffer / recorder / journal (Phase 13 zero-loss)."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from unittest import mock
import wave
from pathlib import Path

import numpy as np

from sherpa_embed_asr import spill as spill_mod
from sherpa_embed_asr.journal import Journal, read_journal, recover_segments
from sherpa_embed_asr.recorder import AudioRecorder
from sherpa_embed_asr.session import PushResult, StreamingSession, wait_until_idle
from sherpa_embed_asr.spill import SpillBuffer


class _Cfg:
    sample_rate = 16000
    emit_partials = True


class _Engine:
    def __init__(self, delay: float = 0.0, fail_after: int = -1) -> None:
        self.config = _Cfg()
        self.on_event = None
        self.delay = delay
        self.fail_after = fail_after
        self.received: list[np.ndarray] = []
        self.calls = 0
        self.flushed = False
        self.shedding_level = 0
        self.levels: list[int] = []
        self.partials_seen: list[bool] = []
        self.gate = threading.Event()
        self.gate.set()

    @property
    def samples(self) -> int:
        return sum(c.size for c in self.received)

    def reset(self) -> None:
        self.received.clear()

    def push_pcm(self, chunk) -> None:  # noqa: ANN001
        self.gate.wait()
        self.calls += 1
        if self.calls == self.fail_after:
            raise RuntimeError("decoder exploded")
        time.sleep(self.delay)
        self.received.append(np.asarray(chunk).copy())
        self.levels.append(self.shedding_level)
        self.partials_seen.append(self.config.emit_partials)
        if self.on_event:
            self.on_event({"type": "final", "text": str(self.calls), "t0": 0.0, "t1": 0.1, "speech_t1": 0.1})

    def flush(self) -> None:
        self.flushed = True


def _ramp(n: int, start: int) -> np.ndarray:
    return (np.arange(start, start + n) % 997).astype(np.float32) / 997.0


class SpillBufferTests(unittest.TestCase):
    def test_fifo_across_memory_and_disk(self) -> None:
        old = spill_mod._PART_SAMPLES
        spill_mod._PART_SAMPLES = 5000  # force several disk parts
        try:
            buf = SpillBuffer(max_memory_seconds=0.2, max_spill_seconds=60)
            src = [_ramp(1600, i * 1600) for i in range(20)]
            where = [buf.push(c) for c in src]
            self.assertIn("memory", where)
            self.assertIn("spilled", where)
            buf.close()
            out = []
            while (c := buf.pop(timeout=0.01)) is not None:
                out.append(c)
            np.testing.assert_array_equal(np.concatenate(out), np.concatenate(src))
            self.assertEqual(buf.backlog_samples, 0)
            buf.cleanup()
        finally:
            spill_mod._PART_SAMPLES = old

    def test_unwritable_disk_falls_back_to_silence_and_reports(self) -> None:
        # A folder under a regular file cannot be created on any OS
        # ("/proc/..." is just C:\\proc\\... on Windows).
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "file"
            blocker.write_bytes(b"x")
            buf = SpillBuffer(max_memory_seconds=0.1, spill_dir=str(blocker / "spill"))
            buf.push(np.ones(1600, np.float32))
            self.assertEqual(buf.push(np.ones(1600, np.float32)), "lost")
            self.assertEqual(buf.lost_samples, 1600)
            self.assertIsNotNone(buf.last_error)


class StreamingSessionTests(unittest.TestCase):
    def test_push_returns_immediately_and_stop_drains(self) -> None:
        eng = _Engine(delay=0.02)
        events: list[dict] = []
        with StreamingSession(eng, events.append) as live:
            t = time.perf_counter()
            for _ in range(10):
                self.assertTrue(live.push(np.zeros(1600, np.float32)))
            self.assertLess(time.perf_counter() - t, 0.05)
        self.assertEqual(eng.samples, 16000)
        self.assertTrue(eng.flushed)
        self.assertEqual(sum(e["type"] == "final" for e in events), 10)

    def test_push_while_stopping_never_raises(self) -> None:
        eng = _Engine(delay=0.05)
        live = StreamingSession(eng)
        live.start()
        for _ in range(5):
            live.push(np.zeros(1600, np.float32))
        stopper = threading.Thread(target=live.stop)
        stopper.start()
        # The worker is still draining (running) while the buffer is closed.
        results = [live.push(np.zeros(1600, np.float32)) for _ in range(20)]
        stopper.join(10)
        self.assertTrue(all(r in (PushResult.FAILED, PushResult.QUEUED, PushResult.SPILLED) for r in results))
        self.assertIn(PushResult.FAILED, results)

    def test_overload_spills_and_loses_nothing(self) -> None:
        eng = _Engine()
        eng.gate.clear()  # worker stuck → backlog grows past RAM cap
        live = StreamingSession(eng, max_backlog_seconds=0.5, shed_seconds=0)
        live.start()
        src = [_ramp(1600, i * 1600) for i in range(40)]
        results = [live.push(c) for c in src]
        self.assertIn(PushResult.SPILLED, results)
        self.assertNotIn(PushResult.LOST, results)
        self.assertTrue(all(results))
        eng.gate.set()
        live.stop()
        np.testing.assert_array_equal(np.concatenate(eng.received), np.concatenate(src))
        self.assertEqual(live.status().lost_seconds, 0.0)

    def test_shedding_only_stops_partials(self) -> None:
        eng = _Engine()
        eng.gate.clear()
        events: list[dict] = []
        live = StreamingSession(eng, events.append, shed_seconds=0.2)
        live.start()
        for _ in range(10):
            live.push(np.zeros(1600, np.float32))  # 1.0 s backlog
        eng.gate.set()
        self.assertTrue(wait_until_idle(live))
        live.stop()
        self.assertEqual(eng.samples, 16000)  # every chunk transcribed
        self.assertEqual(max(eng.levels), 2)
        self.assertIn(False, eng.partials_seen)  # partials shed …
        self.assertTrue(eng.config.emit_partials)  # … and restored
        kinds = [e.get("text") for e in events if e["type"] == "metrics"]
        self.assertIn("load_shedding", kinds)
        self.assertIn("load_restored", kinds)

    def test_pause_skips_audio_and_recording(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = _Engine()
            wav = Path(tmp) / "rec.wav"
            with StreamingSession(eng, record_path=wav) as live:
                live.push(np.zeros(1600, np.float32))
                live.pause()
                self.assertIs(live.push(np.zeros(3200, np.float32)), PushResult.PAUSED)
                live.resume()
                live.push(np.zeros(1600, np.float32))
            self.assertEqual(eng.samples, 3200)
            with wave.open(str(wav)) as wf:
                self.assertEqual(wf.getnframes(), 3200)

    def test_recording_matches_asr_input_across_stop(self) -> None:
        # S-06: a push the closed buffer refuses is not recorded either
        with tempfile.TemporaryDirectory() as tmp:
            eng = _Engine(delay=0.02)
            wav = Path(tmp) / "rec.wav"
            live = StreamingSession(eng, record_path=wav)
            live.start()
            stopper = threading.Thread(target=live.stop)
            pushed = 0
            for i in range(60):
                if i == 10:
                    stopper.start()
                if live.push(np.full(1600, 0.1, np.float32)) is not PushResult.FAILED:
                    pushed += 1600
            stopper.join(10)
            self.assertEqual(eng.samples, pushed)
            with wave.open(str(wav)) as wf:
                self.assertEqual(wf.getnframes(), pushed)

    def test_stop_waits_for_a_push_in_flight(self) -> None:
        # S-06, forced interleaving: the buffer took the chunk, the push is
        # inside the recorder write when stop starts. stop must wait for it,
        # and the WAV must hold exactly the PCM the ASR received.
        with tempfile.TemporaryDirectory() as tmp:
            eng = _Engine()
            wav = Path(tmp) / "rec.wav"
            live = StreamingSession(eng, record_path=wav)
            live.start()
            src = [_ramp(1600, i * 1600) for i in range(6)]
            for c in src[:5]:
                live.push(c)
            inside, release = threading.Event(), threading.Event()
            real = live._recorder.write

            def slow(chunk):  # noqa: ANN001, ANN202
                inside.set()
                release.wait(5)
                return real(chunk)

            live._recorder.write = slow
            pusher = threading.Thread(target=live.push, args=(src[5],))
            pusher.start()
            self.assertTrue(inside.wait(5))
            stopper = threading.Thread(target=live.stop)
            stopper.start()
            stopper.join(0.3)
            self.assertTrue(stopper.is_alive())  # waits for the push in flight
            release.set()
            pusher.join(5)
            stopper.join(10)
            self.assertFalse(stopper.is_alive())
            self.assertIs(live.push(src[0]), PushResult.FAILED)
            got = np.concatenate(eng.received)
            np.testing.assert_array_equal(got, np.concatenate(src))
            with wave.open(str(wav)) as wf:
                rec = np.frombuffer(wf.readframes(wf.getnframes()), "<i2")
            np.testing.assert_array_equal(rec, (np.clip(got, -1.0, 1.0) * 32767.0).astype("<i2"))

    def test_stop_from_on_event_after_record_failure(self) -> None:
        # the record_failed event is sent outside the push lock: an on_event
        # that stops the session from the pushing thread must not deadlock
        with tempfile.TemporaryDirectory() as tmp:
            eng = _Engine()
            live = StreamingSession(eng, record_path=Path(tmp) / "rec.wav")
            stopped = []

            def on_event(ev):  # noqa: ANN001, ANN202
                if ev.get("text") == "record_failed":
                    live.stop()
                    stopped.append(True)

            live.on_event = on_event
            live.start()

            def boom(_chunk):  # noqa: ANN001, ANN202
                raise OSError(28, "No space left on device")

            live._recorder.write = boom
            t = threading.Thread(target=live.push, args=(np.zeros(1600, np.float32),), daemon=True)
            t.start()
            t.join(5)
            self.assertFalse(t.is_alive(), "push deadlocked in on_event -> stop()")
            self.assertEqual(stopped, [True])

    def test_failed_recorder_is_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            live = StreamingSession(_Engine(), record_path=Path(tmp) / "rec.wav")
            live.start()
            rec = live._recorder
            rec.write = mock.Mock(side_effect=OSError(28, "No space left on device"))
            live.push(np.zeros(1600, np.float32))
            self.assertIsNone(live._recorder)
            self.assertTrue(rec._fh.closed)  # file released at once
            live.stop()

    def test_worker_failure_keeps_undecoded_audio(self) -> None:
        # P1: a decoder failure must not discard the queue silently
        with tempfile.TemporaryDirectory() as tmp:
            eng = _Engine(fail_after=3)
            eng.gate.clear()
            events: list = []
            live = StreamingSession(eng, on_event=events.append, spill_dir=tmp)
            live.start()
            src = [_ramp(1600, i * 1600) for i in range(10)]
            for c in src:
                live.push(c)
            eng.gate.set()
            with self.assertRaises(RuntimeError):
                live.stop()
            ev = [e for e in events if e.get("text") == "session_failed"][0]
            done = sum(c.size for c in eng.received)
            self.assertAlmostEqual(ev["processed_seconds"] * 16000, done)
            self.assertAlmostEqual(ev["unprocessed_seconds"] * 16000, 16000 - done)
            self.assertTrue(ev["recoverable"])
            st = live.status()
            self.assertEqual(st.lost_seconds, 0.0)
            self.assertAlmostEqual(st.unprocessed_seconds * 16000, 16000 - done)
            with wave.open(ev["salvage_path"]) as wf:
                rec = np.frombuffer(wf.readframes(wf.getnframes()), "<i2")
            want = (np.clip(np.concatenate(src)[done:], -1, 1) * 32767.0).astype("<i2")
            np.testing.assert_array_equal(rec, want)  # exactly the undecoded part

    def _fail_session(self, tmp, **kw):  # noqa: ANN001, ANN202
        eng = _Engine(fail_after=3)
        eng.gate.clear()
        events: list = []
        live = StreamingSession(eng, on_event=events.append, spill_dir=tmp, **kw)
        live.start()
        for i in range(10):
            live.push(_ramp(1600, i * 1600))
        eng.gate.set()
        with self.assertRaises(RuntimeError):
            live.stop()
        return live, [e for e in events if e.get("text") == "session_failed"][0]

    def test_salvage_names_never_collide(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("time.strftime", return_value="same"):
                _, a = self._fail_session(tmp)
                _, b = self._fail_session(tmp)
            self.assertTrue(a["recoverable"] and b["recoverable"])
            self.assertNotEqual(a["salvage_path"], b["salvage_path"])

    def test_salvage_write_failure_is_in_status(self) -> None:
        from sherpa_embed_asr.recorder import AudioRecorder

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(AudioRecorder, "write", side_effect=OSError("disk full")):
            live, ev = self._fail_session(tmp)
            st = live.status()
            self.assertFalse(ev["recoverable"])
            self.assertIn("disk full", st.salvage_error)
            self.assertGreater(st.unprocessed_seconds, 0)

    def test_close_sinks_closes_both_when_one_fails(self) -> None:
        live = StreamingSession(_Engine())
        rec, jr = mock.Mock(), mock.Mock()
        rec.close.side_effect = OSError("close failed")
        live._recorder, live._journal = rec, jr
        with self.assertRaises(OSError):
            live._close_sinks()
        jr.close.assert_called_once()
        self.assertIsNone(live._recorder)
        self.assertIsNone(live._journal)

    def test_salvage_failure_keeps_the_audio_for_a_retry(self) -> None:
        real = AudioRecorder.write
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(AudioRecorder, "write", side_effect=OSError("disk full")):
                live, ev = self._fail_session(tmp, max_backlog_seconds=0.2)
            self.assertFalse(ev["recoverable"])
            with mock.patch.object(AudioRecorder, "write", real):
                info = live.retry_salvage()
            self.assertTrue(info["recoverable"])
            self.assertIsNone(live.status().salvage_error)
            got = 0
            for path in info["salvage_paths"]:
                with wave.open(path) as wf:
                    got += wf.getnframes()
            self.assertAlmostEqual(got / 16000, info["unprocessed_seconds"])

    def test_salvage_close_failure_keeps_the_spill(self) -> None:
        real = AudioRecorder.close
        calls = {"n": 0}

        def failing_close(self):  # noqa: ANN001, ANN202
            calls["n"] += 1
            real(self)
            if calls["n"] == 1:
                raise OSError("flush failed")

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(AudioRecorder, "close", failing_close):
                live, ev = self._fail_session(tmp, max_backlog_seconds=0.2)
                self.assertFalse(ev["recoverable"])
                self.assertEqual(ev["salvage_paths"], [])  # the incomplete copy is removed
                info = live.retry_salvage()
            self.assertTrue(info["recoverable"])
            with wave.open(info["salvage_path"]) as wf:
                self.assertAlmostEqual(wf.getnframes() / 16000, info["unprocessed_seconds"])

    def test_salvage_read_failure_keeps_the_spill(self) -> None:
        # a spill that cannot be read in full is not salvaged as zeros: the
        # attempt fails, the copy is removed, and the spill stays for a retry
        real = SpillBuffer.held_chunks
        calls = {"n": 0}

        def failing(self, *a, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("spill part is short")
            return real(self, *a, **kw)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(SpillBuffer, "held_chunks", failing):
                live, ev = self._fail_session(tmp, max_backlog_seconds=0.2)
                self.assertFalse(ev["recoverable"])
                self.assertIn("short", ev["salvage_error"])
                self.assertEqual(ev["salvage_paths"], [])
                info = live.retry_salvage()
            self.assertTrue(info["recoverable"])
            with wave.open(info["salvage_path"]) as wf:
                self.assertAlmostEqual(wf.getnframes() / 16000, info["unprocessed_seconds"])

    def test_lost_audio_is_silence_in_the_recording_too(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = _Engine()
            eng.gate.clear()
            rec = Path(tmp) / "rec.wav"
            live = StreamingSession(eng, record_path=rec, max_backlog_seconds=0.1,
                                    max_spill_seconds=0.0, spill_dir=tmp)
            live.start()
            res = [live.push(_ramp(1600, i * 1600)) for i in range(4)]
            eng.gate.set()
            live.stop()
            self.assertIn(PushResult.LOST, res)
            with wave.open(str(rec)) as wf:
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), "<i2")
            fed = np.concatenate(eng.received)
            np.testing.assert_array_equal(pcm, (np.clip(fed, -1, 1) * 32767.0).astype("<i2"))

    def test_push_after_pause_is_not_queued(self) -> None:
        live = StreamingSession(_Engine())
        live.start()
        live.pause()
        self.assertEqual(live.push(_ramp(160, 0)), PushResult.PAUSED)
        live.resume()
        live.stop()

    def test_failed_journal_is_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            live = StreamingSession(_Engine(), journal_path=Path(tmp) / "j.jsonl")
            live.start()
            jr = live._journal
            jr.failed = "OSError: disk full"
            live._forward({"type": "final", "text": "x", "t0": 0.0, "t1": 1.0})
            self.assertTrue(jr._fh.closed)
            self.assertIsNone(live._journal)
            live.stop()

    def test_recorder_write_failure_keeps_header_consistent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.wav"
            rec = AudioRecorder(path)
            rec.write(np.full(100, 0.5, np.float32))
            with mock.patch.object(rec, "_write_all", side_effect=[OSError("short"), None]):
                with self.assertRaises(OSError):
                    rec.write(np.full(50, 0.5, np.float32))
            rec.close()
            self.assertEqual(path.stat().st_size, 44 + 200)
            with wave.open(str(path)) as wf:
                self.assertEqual(wf.getnframes(), 100)

    def test_failed_start_leaves_nothing_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eng = _Engine()
            eng.reset = mock.Mock(side_effect=RuntimeError("init failed"))
            live = StreamingSession(eng, record_path=Path(tmp) / "rec.wav", journal_path=Path(tmp) / "j.jsonl")
            with self.assertRaises(RuntimeError):
                live.start()
            self.assertFalse(live.running)
            self.assertIsNone(live._recorder)
            self.assertIsNone(live._journal)

    def test_stop_from_on_event_on_the_worker(self) -> None:
        # P2-02: stop() called on the worker thread (from on_event) neither
        # raises nor leaves the recording open
        with tempfile.TemporaryDirectory() as tmp:
            eng = _Engine()
            wav = Path(tmp) / "rec.wav"
            live = StreamingSession(eng, record_path=wav)
            errors: list = []

            def on_event(ev):  # noqa: ANN001, ANN202
                if ev.get("type") == "final":
                    try:
                        live.stop()
                    except Exception as exc:  # noqa: BLE001
                        errors.append(exc)

            live.on_event = on_event
            live.start()
            rec = live._recorder
            for i in range(5):
                live.push(_ramp(1600, i * 1600))
            for _ in range(200):
                if not live.running:
                    break
                time.sleep(0.01)
            self.assertEqual(errors, [])
            self.assertFalse(live.running)
            self.assertTrue(rec._fh.closed)

    def test_journal_written_per_final(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "j.jsonl"
            with StreamingSession(_Engine(), journal_path=path) as live:
                for _ in range(3):
                    live.push(np.zeros(160, np.float32))
            rows = read_journal(path)
            self.assertEqual([r["text"] for r in rows], ["1", "2", "3"])

    def test_worker_error_raised_from_stop(self) -> None:
        eng = _Engine(fail_after=2)
        live = StreamingSession(eng)
        live.start()
        live.push(np.zeros(160, np.float32))
        live.push(np.zeros(160, np.float32))
        time.sleep(0.3)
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


class RecorderJournalTests(unittest.TestCase):
    def test_recorder_refuses_overwrite_and_is_valid_wav(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.wav"
            with AudioRecorder(path, flush_seconds=0) as rec:
                rec.write(np.full(800, 0.5, np.float32))
                # Header already valid mid-recording (crash safety).
                with wave.open(str(path)) as wf:
                    self.assertEqual(wf.getnframes(), 800)
            with self.assertRaises(FileExistsError):
                AudioRecorder(path)

    def test_torn_last_line_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "j.jsonl"
            j = Journal(path)
            j.write_final({"type": "final", "text": "a", "t1": 1.0})
            j.close()
            with open(path, "a", encoding="utf-8") as fh:
                fh.write('{"text": "tor')
            self.assertEqual([r["text"] for r in read_journal(path)], ["a"])

    def test_recover_transcribes_only_the_tail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "r.wav"
            with AudioRecorder(wav) as rec:
                rec.write(np.zeros(16000 * 3, np.float32))
            jpath = Path(tmp) / "r.jsonl"
            jpath.write_text(json.dumps({"text": "前半", "t0": 0.0, "t1": 1.0, "speech_t1": 1.0}) + "\n", encoding="utf-8")
            eng = _Engine()
            rows = recover_segments(jpath, wav, lambda: eng)
            self.assertEqual(rows[0]["text"], "前半")
            self.assertEqual(eng.samples, 16000 * 2)  # only after 1.0 s
            self.assertTrue(all(r.get("recovered") for r in rows[1:]))
            self.assertGreaterEqual(rows[1]["t0"], 1.0)


if __name__ == "__main__":
    unittest.main()


class ReconnectingCaptureTests(unittest.TestCase):
    def test_reconnects_and_fills_outage_with_silence(self) -> None:
        from sherpa_embed_asr.capture import ReconnectingCapture

        now = [0.0]
        opens = [0]

        def opener():
            opens[0] += 1
            if opens[0] == 1:
                def gen():
                    for _ in range(3):
                        now[0] += 0.1
                        yield np.ones(1600, np.float32)
                    raise OSError("USB unplugged")
                return gen()
            if opens[0] == 2:
                now[0] += 2.0  # device absent for a while
                raise OSError("not yet")
            if opens[0] == 3:
                def gen2():
                    for _ in range(2):
                        now[0] += 0.1
                        yield np.ones(1600, np.float32)
                return gen2()
            now[0] += 5.0  # gone for good → reconnect window expires
            raise OSError("gone")

        lost, restored = [], []
        cap = ReconnectingCapture(
            opener, reconnect_seconds=10, retry_interval=0,
            on_lost=lost.append, on_restored=lambda: restored.append(1),
            clock=lambda: now[0],
        )
        chunks = []
        for c in cap:
            chunks.append(c)
            if len(chunks) > 100:
                break
        audio = np.concatenate(chunks)
        voiced = int((audio > 0).sum())
        self.assertEqual(voiced, 5 * 1600)
        self.assertAlmostEqual(cap.gap_seconds, 2.0, delta=0.11)
        self.assertEqual(len(audio) - voiced, int(cap.gap_seconds * 16000))
        self.assertEqual(len(lost), 2)  # unplug + final stream end
        self.assertEqual(len(restored), 1)

    def test_no_reconnect_when_disabled(self) -> None:
        from sherpa_embed_asr.capture import ReconnectingCapture

        cap = ReconnectingCapture(lambda: iter([np.ones(160, np.float32)]), reconnect_seconds=0, retry_interval=0)
        chunks = list(cap)
        self.assertEqual(sum(c.size for c in chunks), 160)

    def test_no_reconnect_when_disabled_even_if_the_clock_does_not_move(self) -> None:
        # Windows: time.monotonic() ticks every ~15.6 ms, so "elapsed > 0" was
        # often false and a finite source was reopened and replayed.
        from sherpa_embed_asr.capture import ReconnectingCapture

        opens = [0]

        def opener():
            opens[0] += 1
            return iter([np.ones(160, np.float32)])

        cap = ReconnectingCapture(opener, reconnect_seconds=0, retry_interval=0, clock=lambda: 0.0)
        chunks = []
        for c in cap:
            chunks.append(c)
            if len(chunks) > 10:
                break
        self.assertEqual((opens[0], sum(c.size for c in chunks)), (1, 160))


class LiveTranscriberTests(unittest.TestCase):
    def test_capture_to_session_end_to_end(self) -> None:
        from sherpa_embed_asr.live import LiveTranscriber

        src = [_ramp(1600, i * 1600) for i in range(12)]
        eng = _Engine()
        live = LiveTranscriber(eng, opener=lambda: iter(src), reconnect_seconds=0)
        live.start()
        live._thread.join(timeout=5)  # finite fake device
        live.stop()
        np.testing.assert_array_equal(np.concatenate(eng.received), np.concatenate(src))
