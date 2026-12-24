"""Non-blocking, zero-loss streaming session (suite ``StreamingSession``+).

``SimulateStreamingAsr.push_pcm`` decodes on the caller's thread; called
from an audio-device callback it would stall capture. This session:

* ``push()`` returns immediately. Input goes to a :class:`SpillBuffer`
  (RAM up to ``max_backlog_seconds``, then temp files) — **nothing is
  dropped** when the engine falls behind (Phase 12 replaced overflow with
  silence; Phase 13 spills). Silence substitution only happens when the
  disk is unwritable or ``max_spill_seconds`` is exceeded, and is reported
  (``audio_lost``).
* The engine may run its own parallel back-end (``parallel_workers``):
  VAD stays here, utterances are analysed/decoded on a pool and emitted in
  order. Pool back-pressure blocks this worker, never the caller.
* **Load shedding never touches finals or speakers**: under backlog only
  partial (interim) decodes stop; they return when the backlog drains.
* ``pause()`` / ``resume()``: paused audio is neither recorded nor
  transcribed and the timeline closes up (suite semantics).
* Optional ``record_path`` (crash-safe WAV) and ``journal_path`` (fsync'ed
  JSONL of finals, see :func:`journal.recover_segments`).
* Callback exceptions never stop transcription (``callback_failed``); a
  worker exception is re-raised from :meth:`stop` after the finals that
  were already produced have been delivered.
"""

from __future__ import annotations

import enum
import itertools
import os
import tempfile
import threading
import wave
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .spill import SpillBuffer

EventCallback = Callable[[dict], None]


class PushResult(enum.Enum):
    QUEUED = "queued"  # in RAM
    SPILLED = "spilled"  # behind: written to the disk spill (kept!)
    PAUSED = "paused"  # intentionally ignored (session paused)
    LOST = "lost"  # last resort: disk unusable → silence placeholder
    FAILED = "failed"  # worker stopped on an error / session not running

    # Back-compat with Phase 12 callers that tested for DROPPED.
    DROPPED = "lost"

    def __bool__(self) -> bool:
        return self in (PushResult.QUEUED, PushResult.SPILLED, PushResult.PAUSED)


@dataclass
class SessionStatus:
    running: bool
    paused: bool
    backlog_seconds: float
    spilled_seconds: float
    pending_seconds: float
    processed_seconds: float
    lost_seconds: float
    shedding_level: int
    realtime_lag_seconds: float
    callback_failures: int
    error: Optional[str]
    # audio taken but never decoded because the worker failed (not "lost":
    # it is kept in salvage_path, or in the recording from processed_seconds)
    unprocessed_seconds: float = 0.0
    salvage_path: Optional[str] = None
    salvage_error: Optional[str] = None  # why undecoded audio could not be kept

    @property
    def dropped_seconds(self) -> float:  # Phase 12 name
        return self.lost_seconds


class StreamingSession:
    """Spill-backed queue + worker thread around a ``SimulateStreamingAsr``."""

    def __init__(
        self,
        engine,  # SimulateStreamingAsr (duck-typed for tests)
        on_event: Optional[EventCallback] = None,
        *,
        max_backlog_seconds: float = 60.0,
        max_spill_seconds: float = 4 * 3600.0,
        spill_dir: Optional[str | Path] = None,
        shed_seconds: float = 8.0,
        record_path: Optional[str | Path] = None,
        journal_path: Optional[str | Path] = None,
    ) -> None:
        self.engine = engine
        self.on_event = on_event
        self.shed_seconds = float(shed_seconds)
        self._sr = int(getattr(engine.config, "sample_rate", 16000))
        self._buf_args = dict(
            sample_rate=self._sr,
            max_memory_seconds=float(max_backlog_seconds),
            max_spill_seconds=float(max_spill_seconds),
            spill_dir=spill_dir,
        )
        self._buf = SpillBuffer(**self._buf_args)
        self._lock = threading.Lock()
        # push: buffer + recorder as one step; stop/abort close the buffer
        # under it, so every chunk the buffer took is recorded before the
        # recorder closes and none it refused is (S-06)
        self._push_lock = threading.Lock()
        self._unprocessed = 0  # samples taken but not decoded (worker failure)
        self._salvage_paths: list[Path] = []
        self._salvage_error: Optional[str] = None
        self._salvage_head: Optional[np.ndarray] = None
        self._salvaged = 0
        self._processed_at_fail = 0.0
        self._stop_in_worker = False
        self._processed = 0
        self._callback_failures = 0
        self._error: Optional[BaseException] = None
        self._thread: Optional[threading.Thread] = None
        self._abort = False
        self._paused = False
        self._lost_reported = 0
        self.shedding_level = 0
        self._base_partials = bool(getattr(engine.config, "emit_partials", False))
        self.record_path = Path(record_path) if record_path else None
        self.journal_path = Path(journal_path) if journal_path else None
        self._recorder = None
        self._journal = None
        self._t_start = 0.0

    # ------------------------------------------------------------------
    def __enter__(self) -> "StreamingSession":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        if exc_type is not None:
            self.abort()
            return
        self.stop()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def backlog_seconds(self) -> float:
        """Input not yet through VAD + finalized-but-not-emitted audio."""
        pend = float(getattr(self.engine, "pending_seconds", 0.0) or 0.0)
        return self._buf.backlog_samples / self._sr + pend

    def status(self) -> SessionStatus:
        backlog = self.backlog_seconds
        with self._lock:
            processed = self._processed / self._sr
        elapsed = time.monotonic() - self._t_start if self._t_start else 0.0
        return SessionStatus(
            running=self.running,
            paused=self._paused,
            backlog_seconds=backlog,
            spilled_seconds=self._buf.disk_samples / self._sr,
            pending_seconds=float(getattr(self.engine, "pending_seconds", 0.0) or 0.0),
            processed_seconds=processed,
            lost_seconds=self._buf.lost_samples / self._sr,
            shedding_level=self.shedding_level,
            realtime_lag_seconds=max(0.0, backlog) if elapsed else 0.0,
            callback_failures=self._callback_failures,
            error=repr(self._error) if self._error else None,
            unprocessed_seconds=self._unprocessed / self._sr,
            salvage_path=str(self._salvage_paths[0]) if self._salvage_paths else None,
            salvage_error=self._salvage_error,
        )

    # ------------------------------------------------------------------
    def start(self) -> None:
        if self.running:
            raise RuntimeError("StreamingSession already running")
        self._abort = False
        self._error = None
        self._paused = False
        self._processed = 0  # the engine is reset below: its clock starts at 0 again
        self._unprocessed = 0
        self._salvage_paths = []
        self._salvage_error = None
        self._salvage_head = None
        self._salvaged = 0
        self._stop_in_worker = False
        if self._buf._closed:  # noqa: SLF001 — restart after stop()
            self._buf.cleanup()  # audio a failed salvage kept is given up here
            self._buf = SpillBuffer(**self._buf_args)
        try:  # all or nothing: a failure leaves no sink open and no thread
            if self.record_path is not None:
                from .recorder import AudioRecorder

                self._recorder = AudioRecorder(self.record_path, sample_rate=self._sr)
            if self.journal_path is not None:
                from .journal import Journal

                self._journal = Journal(self.journal_path)
            self.engine.on_event = self._forward
            self.engine.reset()
            self._t_start = time.monotonic()
            thread = threading.Thread(
                target=self._run, name="asr-streaming-session", daemon=True
            )
            thread.start()
            self._thread = thread
        except BaseException:
            self._thread = None
            try:
                self._close_sinks()
            finally:
                self._buf.close()
            raise

    def pause(self) -> None:
        """After pause() returns no audio is queued or recorded until resume()."""
        with self._push_lock:
            self._paused = True

    def resume(self) -> None:
        with self._push_lock:
            self._paused = False

    def push(self, pcm) -> PushResult:  # noqa: ANN001
        """Queue PCM (16 kHz mono float32); never blocks on decoding. One
        producer (the audio callback): pushes from several threads are
        serialised and their order is not defined."""
        if self._error is not None or not self.running:
            return PushResult.FAILED
        if self._paused:
            return PushResult.PAUSED
        chunk = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            return PushResult.QUEUED
        record_error = None
        failed_recorder = None
        with self._push_lock:
            if self._paused:  # pause() raced the check above
                return PushResult.PAUSED
            try:
                where = self._buf.push(chunk)
            except RuntimeError:
                # stop()/abort() closed the buffer while the worker is still
                # draining: called from an audio callback, never raise. Not
                # recorded either: the recording holds what the ASR was given.
                return PushResult.FAILED
            if self._recorder is not None:
                try:
                    # the recording holds what the ASR is given: lost audio
                    # (spill full) is the same silence there
                    self._recorder.write(chunk if where != "lost" else np.zeros_like(chunk))
                except OSError as exc:
                    failed_recorder, self._recorder = self._recorder, None
                    record_error = str(exc)
        if failed_recorder is not None:  # release its file now (stop() no longer sees it)
            try:
                failed_recorder.close()
            except Exception as exc:  # noqa: BLE001 - the write already failed
                record_error += f"; close: {exc}"
        if record_error is not None:  # outside the lock: on_event may call stop()
            self._emit_safe({"type": "metrics", "text": "record_failed", "warning": record_error})
        if where == "memory":
            return PushResult.QUEUED
        if where == "spilled":
            return PushResult.SPILLED
        self._emit_safe(
            {
                "type": "metrics",
                "text": "audio_lost",
                "warning": self._buf.last_error or "max_spill_seconds exceeded",
                "lost_seconds": chunk.size / self._sr,
            }
        )
        return PushResult.LOST

    def stop(self, timeout: Optional[float] = None) -> None:
        """Process everything queued (incl. spill), flush, join the worker."""
        if self._thread is None:
            return
        with self._push_lock:
            self._buf.close()
        if threading.current_thread() is self._thread:
            # called from on_event on the worker: it cannot join itself. The
            # worker drains what is queued, flushes and closes the sinks.
            self._stop_in_worker = True
            return
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("StreamingSession worker did not finish")
        self._thread = None
        self._close_sinks()
        if self._error is not None:
            err, self._error = self._error, None
            raise err

    def abort(self) -> None:
        """Discard queued audio and stop after the current chunk."""
        self._abort = True
        with self._push_lock:
            self._buf.close()
        if self._thread is not None:
            if threading.current_thread() is self._thread:
                # from on_event on the worker (see stop()): it ends after this
                # chunk and closes the buffer and the sinks itself
                self._stop_in_worker = True
                return
            self._thread.join()
            self._thread = None
        self._buf.cleanup()
        self._close_sinks()

    # ------------------------------------------------------------------
    def _close_sinks(self) -> None:
        """Close the recorder and the journal; one failing does not leave the
        other open. The first error is raised after both were tried."""
        first: Optional[BaseException] = None
        for name in ("_recorder", "_journal"):
            sink = getattr(self, name)
            setattr(self, name, None)
            if sink is None:
                continue
            try:
                sink.close()
            except BaseException as exc:  # noqa: BLE001 — re-raised below
                first = first or exc
        if first is not None:
            raise first

    def _run(self) -> None:
        failed: Optional[np.ndarray] = None
        try:
            while True:
                chunk = self._buf.pop(timeout=0.1)
                if chunk is None:
                    if self._buf._closed and self._buf.backlog_samples == 0:  # noqa: SLF001
                        break
                    continue
                if self._abort:
                    continue
                self._update_shedding()
                failed = chunk  # not decoded until push_pcm returns
                self.engine.push_pcm(chunk)
                failed = None
                with self._lock:
                    self._processed += chunk.size
            if not self._abort:
                self.engine.flush()
        except BaseException as exc:  # noqa: BLE001 — surfaced via stop()
            self._error = exc
            info = self._salvage(failed)
            self._emit_safe(
                {
                    "type": "metrics",
                    "text": "session_failed",
                    "warning": f"{type(exc).__name__}: {exc}",
                    **info,
                }
            )
        finally:
            self._set_shedding(0)
            if self._salvage_error is None:  # else kept for retry_salvage()
                self._buf.cleanup()
            if self._stop_in_worker:  # sinks closed before the session reads as stopped
                try:
                    self._close_sinks()
                except Exception as exc:  # noqa: BLE001 — no caller to raise to
                    self._error = self._error or exc
                    self._emit_safe({"type": "metrics", "text": "record_error",
                                     "warning": f"{type(exc).__name__}: {exc}"})
                finally:
                    self._thread = None

    def _salvage(self, failed: Optional[np.ndarray]) -> dict:
        """After a worker failure: take no more audio, and keep what was taken
        but not decoded (the failing chunk and the queue) in a WAV next to
        the recording / spill files, so it is reported and can be decoded
        again. processed_seconds is where it starts on the session axis, so
        a retry does not decode anything twice."""
        with self._push_lock:
            self._buf.close()
        with self._lock:
            processed = self._processed / self._sr
        self._processed_at_fail = processed
        self._salvage_head = failed
        self._unprocessed = (0 if failed is None else failed.size) + self._buf.backlog_samples
        return self._drain_salvage()

    def retry_salvage(self) -> dict:
        """After a failed salvage (``status().salvage_error``): write what is
        still held (spill files are kept until then) to a new file."""
        if self.running or self._salvage_error is None:
            raise RuntimeError("nothing to salvage")
        return self._drain_salvage()

    def _drain_salvage(self) -> dict:
        # Streamed chunk by chunk (the queue, often on disk, never comes back
        # into memory at once) and non-destructive: the spill files are
        # dropped only once the salvage file is closed and its length checked.
        # Any failure (open, write, close/flush, check) keeps everything for
        # retry_salvage(), which writes the whole of it to a new file.
        expect = self._unprocessed
        rec, err, path = None, None, None
        written = 0
        try:
            rec, err = self._open_salvage()
            if rec is not None:
                path = self._salvage_paths[-1]
                head = [] if self._salvage_head is None else [self._salvage_head]
                for chunk in itertools.chain(head, self._buf.held_chunks()):
                    rec.write(chunk)
                    written += chunk.size
                r, rec = rec, None
                r.close()
                with wave.open(str(path), "rb") as wf:  # what is on disk, not what was handed over
                    if wf.getnframes() != expect or written != expect:
                        raise OSError(f"salvage file holds {wf.getnframes()} of {expect} samples")
        except Exception as exc:  # noqa: BLE001 — kept for a retry
            err = f"{type(exc).__name__}: {exc}"
        finally:
            if rec is not None:
                try:
                    rec.close()
                except Exception:  # noqa: BLE001 — already failed
                    pass
        self._salvage_error = err
        if err is None:
            self._salvaged = expect
            self._salvage_head = None
            self._buf.cleanup()
        else:
            self._salvaged = 0
            if path is not None:  # an incomplete copy is not a salvage file
                self._salvage_paths.remove(path)
                try:
                    path.unlink()
                except OSError:
                    pass
        info: dict = {"processed_seconds": self._processed_at_fail, "unprocessed_seconds": expect / self._sr,
                      "salvage_path": str(self._salvage_paths[0]) if self._salvage_paths else None,
                      "salvage_paths": [str(x) for x in self._salvage_paths],
                      "salvaged_seconds": self._salvaged / self._sr, "recoverable": err is None}
        if err:
            info["salvage_error"] = err
        return info

    def _open_salvage(self):  # noqa: ANN202
        """A new file next to the recording / spill files, else in the temp
        directory; exclusive creation, so two failures never share a name."""
        from .recorder import AudioRecorder

        bases = [self.record_path or (self._buf.spill_dir or Path(tempfile.gettempdir())) / "session",
                 Path(tempfile.gettempdir()) / "sherpa-session"]
        err = None
        stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
        for base in bases:
            for i in range(100):
                path = Path(f"{base}.unprocessed-{stamp}{'' if i == 0 else f'-{i}'}.wav")
                try:
                    rec = AudioRecorder(path, sample_rate=self._sr)
                except FileExistsError:
                    continue
                except Exception as exc:  # noqa: BLE001 — try the next place
                    err = f"{type(exc).__name__}: {exc}"
                    break
                self._salvage_paths.append(path)
                return rec, None
        return None, err or "no free salvage file name"

    def _update_shedding(self) -> None:
        if self.shed_seconds <= 0:
            return
        backlog = self.backlog_seconds
        level = self.shedding_level
        if backlog > 2 * self.shed_seconds:
            level = 2
        elif backlog > self.shed_seconds:
            level = max(level, 1)
        elif backlog < 0.5 * self.shed_seconds:
            level = 0
        if level != self.shedding_level:
            self._set_shedding(level)

    def _set_shedding(self, level: int) -> None:
        """Level ≥ 1 stops partial decodes only — finals/speakers never."""
        prev = self.shedding_level
        self.shedding_level = level
        eng = self.engine
        if hasattr(eng, "shedding_level"):
            eng.shedding_level = level
        eng.config.emit_partials = self._base_partials and level == 0
        if level != prev:
            self._emit_safe(
                {
                    "type": "metrics",
                    "text": "load_shedding" if level > prev else "load_restored",
                    "shedding_level": level,
                    "backlog_seconds": self.backlog_seconds,
                }
            )

    def _forward(self, event: dict) -> None:
        if self._journal is not None and event.get("type") == "final":
            self._journal.write_final(event)
            if self._journal.failed:
                msg = self._journal.failed
                failed_journal, self._journal = self._journal, None
                try:
                    failed_journal.close()  # release the handle now
                except Exception as exc:  # noqa: BLE001
                    msg += f"; close: {exc}"
                self._emit_safe({"type": "metrics", "text": "journal_failed", "warning": msg})
        self._emit_safe(event)

    def _emit_safe(self, event: dict) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(event)
        except Exception:  # noqa: BLE001 — never stop transcription
            with self._lock:
                self._callback_failures += 1


def wait_until_idle(session: StreamingSession, timeout: float = 30.0) -> bool:
    """Test/helper: block until the backlog is processed."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if session.backlog_seconds <= 0:
            return True
        time.sleep(0.01)
    return False
