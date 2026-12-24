"""Microphone → transcript in one object (suite ``LiveTranscriber`` parity).

Capture runs on its own thread (:class:`ReconnectingCapture`), pushes into
a zero-loss :class:`StreamingSession` (spill, journal, recording,
pause/resume) whose worker drives the (optionally parallel) engine.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Optional

from .capture import Opener, ReconnectingCapture, sounddevice_opener
from .session import StreamingSession


class LiveTranscriber:
    def __init__(
        self,
        engine,  # SimulateStreamingAsr (already init()-ed)
        *,
        device: Optional[int | str] = None,
        opener: Optional[Opener] = None,
        on_event: Optional[Callable[[dict], None]] = None,
        record_path: Optional[str | Path] = None,
        journal_path: Optional[str | Path] = None,
        reconnect_seconds: Optional[float] = 300.0,
        **session_kwargs,
    ) -> None:
        self.on_event = on_event
        self.session = StreamingSession(
            engine,
            on_event,
            record_path=record_path,
            journal_path=journal_path,
            **session_kwargs,
        )
        self.capture = ReconnectingCapture(
            opener or sounddevice_opener(device),
            reconnect_seconds=reconnect_seconds,
            on_lost=lambda why: self._notify("capture_disconnected", why),
            on_restored=lambda: self._notify("capture_reconnected", ""),
        )
        self._thread: Optional[threading.Thread] = None
        self.capture_error: Optional[BaseException] = None

    def _notify(self, code: str, msg: str) -> None:
        if self.on_event is not None:
            try:
                self.on_event({"type": "metrics", "text": code, "warning": msg})
            except Exception:  # noqa: BLE001
                pass

    def _pump(self) -> None:
        try:
            for chunk in self.capture:
                self.session.push(chunk)
            if not self.capture.stopping:  # the device stayed away: nothing more will come
                self._notify("capture_end", "the audio device did not come back")
        except BaseException as exc:  # noqa: BLE001
            self.capture_error = exc
            self._notify("capture_end", f"{type(exc).__name__}: {exc}")

    def start(self) -> None:
        self.session.start()
        self.capture_error = None
        self.capture.rearm()  # after stop(): capture again
        self._thread = threading.Thread(target=self._pump, name="asr-capture", daemon=True)
        self._thread.start()

    def pause(self) -> None:
        self.session.pause()

    def resume(self) -> None:
        self.session.resume()

    def status(self):  # noqa: ANN201
        return self.session.status()

    def stop(self) -> None:
        """Stop capture, transcribe everything captured, close sinks."""
        self.capture.stop()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        self.session.stop()
