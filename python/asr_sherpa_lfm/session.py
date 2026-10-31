"""Non-blocking streaming session (suite ``StreamingSession`` parity).

``SimulateStreamingAsr.push_pcm`` decodes and diarizes on the caller's
thread; called from an audio-device callback it would stall capture. This
wrapper queues PCM (``push`` returns immediately) and runs the engine on a
worker thread, with the suite's robustness rules adapted to a low-latency
VAD engine:

* bounded backlog (``max_backlog_seconds``); overflow is **dropped and
  replaced by silence of equal length** so timestamps stay aligned
  (suite ``audio_dropped`` semantics);
* **load shedding** when the backlog grows: level 1 (> ``shed_seconds``)
  stops partial decodes and segmentation (overlap/aizuchi), level 2
  (> 2×) also skips speaker assignment; restored below half;
* callback exceptions never stop transcription (``callback_failed``);
* a worker exception is re-raised from :meth:`stop` after the finals that
  were already produced have been delivered.
"""

from __future__ import annotations

import enum
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

EventCallback = Callable[[dict], None]


class PushResult(enum.Enum):
    QUEUED = "queued"
    DROPPED = "dropped"  # backlog full → silence substituted
    FAILED = "failed"  # worker stopped on an error / session not running

    def __bool__(self) -> bool:
        return self is PushResult.QUEUED


@dataclass
class SessionStatus:
    running: bool
    backlog_seconds: float
    processed_seconds: float
    dropped_seconds: float
    shedding_level: int
    callback_failures: int
    error: Optional[str]


_STOP = object()


class StreamingSession:
    """Queue + worker thread around a :class:`SimulateStreamingAsr`."""

    def __init__(
        self,
        engine,  # SimulateStreamingAsr (duck-typed for tests)
        on_event: Optional[EventCallback] = None,
        *,
        max_backlog_seconds: float = 60.0,
        shed_seconds: float = 8.0,
    ) -> None:
        self.engine = engine
        self.on_event = on_event
        self.max_backlog_seconds = float(max_backlog_seconds)
        self.shed_seconds = float(shed_seconds)
        self._sr = float(getattr(engine.config, "sample_rate", 16000))
        self._q: "queue.Queue[object]" = queue.Queue()
        self._lock = threading.Lock()
        self._backlog = 0  # samples queued, not yet processed
        self._processed = 0
        self._dropped = 0
        self._callback_failures = 0
        self._error: Optional[BaseException] = None
        self._thread: Optional[threading.Thread] = None
        self._abort = False
        self.shedding_level = 0
        self._base_partials = bool(getattr(engine.config, "emit_partials", False))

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
    def backlog_seconds(self) -> float:
        with self._lock:
            return self._backlog / self._sr

    def status(self) -> SessionStatus:
        with self._lock:
            return SessionStatus(
                running=self.running,
                backlog_seconds=self._backlog / self._sr,
                processed_seconds=self._processed / self._sr,
                dropped_seconds=self._dropped / self._sr,
                shedding_level=self.shedding_level,
                callback_failures=self._callback_failures,
                error=repr(self._error) if self._error else None,
            )

    # ------------------------------------------------------------------
    def start(self) -> None:
        if self.running:
            raise RuntimeError("StreamingSession already running")
        self._abort = False
        self._error = None
        self.engine.on_event = self._forward
        self.engine.reset()
        self._thread = threading.Thread(
            target=self._run, name="asr-streaming-session", daemon=True
        )
        self._thread.start()

    def push(self, pcm) -> PushResult:
        """Queue PCM (16 kHz mono float32); never blocks on decoding."""
        if self._error is not None or not self.running:
            return PushResult.FAILED
        chunk = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            return PushResult.QUEUED
        cap = int(self.max_backlog_seconds * self._sr)
        with self._lock:
            if cap > 0 and self._backlog + chunk.size > cap:
                self._dropped += chunk.size
                self._backlog += chunk.size
                self._q.put(chunk.size)  # silence placeholder keeps time
                dropped = True
            else:
                self._backlog += chunk.size
                self._q.put(chunk)
                dropped = False
        if dropped:
            self._emit_safe(
                {
                    "type": "metrics",
                    "text": "audio_dropped",
                    "dropped_seconds": chunk.size / self._sr,
                }
            )
            return PushResult.DROPPED
        return PushResult.QUEUED

    def stop(self, timeout: Optional[float] = None) -> None:
        """Process everything queued, flush the engine, join the worker."""
        if self._thread is None:
            return
        self._q.put(_STOP)
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("StreamingSession worker did not finish")
        self._thread = None
        if self._error is not None:
            err, self._error = self._error, None
            raise err

    def abort(self) -> None:
        """Discard queued audio and stop after the current chunk."""
        self._abort = True
        self._q.put(_STOP)
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    # ------------------------------------------------------------------
    def _run(self) -> None:
        try:
            while True:
                item = self._q.get()
                if item is _STOP:
                    break
                if self._abort:
                    continue
                if isinstance(item, int):
                    chunk = np.zeros(item, dtype=np.float32)
                else:
                    chunk = item  # type: ignore[assignment]
                self._update_shedding()
                self.engine.push_pcm(chunk)
                with self._lock:
                    self._backlog -= chunk.size
                    self._processed += chunk.size
            if not self._abort:
                self.engine.flush()
        except BaseException as exc:  # noqa: BLE001 — surfaced via stop()
            self._error = exc
            self._emit_safe(
                {
                    "type": "metrics",
                    "text": "session_failed",
                    "warning": f"{type(exc).__name__}: {exc}",
                }
            )
        finally:
            self._set_shedding(0)

    def _update_shedding(self) -> None:
        backlog = self.backlog_seconds
        level = self.shedding_level
        if self.shed_seconds <= 0:
            return
        if backlog > 2 * self.shed_seconds:
            level = 2
        elif backlog > self.shed_seconds:
            level = max(level, 1)
        elif backlog < 0.5 * self.shed_seconds:
            level = 0
        if level != self.shedding_level:
            self._set_shedding(level)

    def _set_shedding(self, level: int) -> None:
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
