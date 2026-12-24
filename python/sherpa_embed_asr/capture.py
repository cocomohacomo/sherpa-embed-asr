"""Microphone capture with automatic reconnection (suite parity).

:class:`ReconnectingCapture` wraps any *opener* — a callable returning an
iterator of float32 16 kHz mono chunks — so the logic is testable without
hardware. On an exception, end-of-stream, or no audio for
``stall_seconds`` (Windows may silently stop a device), it reopens the
device for up to ``reconnect_seconds`` (``None`` = forever, ``0`` = never)
and **fills the outage with equal-length silence**, keeping transcript
and recording timestamps aligned with wall-clock time.

:func:`sounddevice_opener` is the real-device opener (``sounddevice`` is
an optional extra and only imported when used); it opens the device at its
native rate/channels and downmixes / resamples to 16 kHz mono.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Callable, Iterator, Optional

import numpy as np

from .audio_io import Resampler
from .errors import CaptureError

Opener = Callable[[], Iterator[np.ndarray]]


def _close(stream: Iterator[np.ndarray]) -> None:
    close = getattr(stream, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001 — a lost device may fail to close
            pass


class ReconnectingCapture:
    def __init__(
        self,
        opener: Opener,
        *,
        sample_rate: int = 16000,
        reconnect_seconds: Optional[float] = 300.0,
        stall_seconds: float = 3.0,
        retry_interval: float = 1.0,
        on_lost: Optional[Callable[[str], None]] = None,
        on_restored: Optional[Callable[[], None]] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.opener = opener
        self.sample_rate = int(sample_rate)
        self.reconnect_seconds = reconnect_seconds
        self.stall_seconds = float(stall_seconds)
        self.retry_interval = float(retry_interval)
        self.on_lost = on_lost
        self.on_restored = on_restored
        self.clock = clock
        self.gap_seconds = 0.0  # total silence inserted for outages
        self.reconnects = 0
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    @property
    def stopping(self) -> bool:
        """:meth:`stop` was called (the end is not the device's)."""
        return self._stop.is_set()

    def rearm(self) -> None:
        """Allow iterating again after :meth:`stop`."""
        self._stop.clear()

    def _open(self) -> Iterator[np.ndarray]:
        try:
            return iter(self.opener())
        except Exception as exc:  # noqa: BLE001
            raise CaptureError(f"cannot open audio device: {exc}") from exc

    def __iter__(self) -> Iterator[np.ndarray]:
        stream = self._open()
        last_audio = self.clock()  # when the last chunk ended = where an outage starts
        opened_at = last_audio
        outage = False  # from a loss until audio really arrives again
        while not self._stop.is_set():
            try:
                chunk = next(stream)
                if chunk is not None:
                    audio = np.asarray(chunk, dtype=np.float32).reshape(-1)
                    if outage:
                        outage = False
                        # Silence for the whole outage keeps the timeline
                        # aligned (this chunk's own length is not outage).
                        gap = max(0.0, self.clock() - last_audio - audio.size / self.sample_rate)
                        self.gap_seconds += gap
                        n = int(gap * self.sample_rate)
                        for i in range(0, n, self.sample_rate):
                            yield np.zeros(min(self.sample_rate, n - i), dtype=np.float32)
                        self.reconnects += 1
                        if self.on_restored:
                            self.on_restored()
                    last_audio = self.clock()
                    yield audio
                    continue
                # opener's "no data yet" tick
                if self.clock() - max(last_audio, opened_at) <= self.stall_seconds:
                    continue
                reason = f"no audio for {self.stall_seconds:.0f} s"
            except StopIteration:
                reason = "stream ended"
            except Exception as exc:  # noqa: BLE001 — device error
                reason = f"{type(exc).__name__}: {exc}"
            _close(stream)  # the device before it is opened again
            if not outage:
                outage = True
                if self.on_lost:
                    self.on_lost(reason)
            else:  # reopened, and lost again before any audio: not a tight loop
                self._stop.wait(self.retry_interval)
            stream = self._reconnect(last_audio)
            if stream is None:
                return
            opened_at = self.clock()
        _close(stream)

    def _reconnect(self, since: float) -> Optional[Iterator[np.ndarray]]:
        limit = self.reconnect_seconds
        if limit is not None and limit <= 0:
            # 0 = never. Not "elapsed > 0": time.monotonic() advances in
            # ~15.6 ms steps on Windows, so the elapsed time is often exactly
            # 0 and the source was reopened (a finite source replayed).
            return None
        while not self._stop.is_set():
            if limit is not None and self.clock() - since > limit:
                return None
            try:
                return self._open()
            except CaptureError:
                self._stop.wait(self.retry_interval)
        return None


def sounddevice_opener(
    device: Optional[int | str] = None,
    *,
    sample_rate: int = 16000,
    block_seconds: float = 0.1,
) -> Opener:
    """Opener for a real input device (requires the optional ``sounddevice``)."""

    def _open() -> Iterator[np.ndarray]:
        try:
            import sounddevice as sd  # type: ignore
        except ImportError as exc:
            raise CaptureError("pip install sounddevice for microphone capture") from exc
        info = sd.query_devices(device, "input")
        native = int(info["default_samplerate"]) or sample_rate
        channels = max(1, min(2, int(info["max_input_channels"])))
        q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=600)

        def _cb(indata, frames, t, status):  # noqa: ANN001
            try:
                q.put_nowait(indata.copy())
            except queue.Full:
                pass

        stream = sd.InputStream(
            device=device,
            channels=channels,
            samplerate=native,
            blocksize=int(native * block_seconds),
            dtype="float32",
            callback=_cb,
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        return _read(stream, q, native)

    # The device is opened above, not in this generator: a generator's body
    # runs at the first next(), so a failed open looked like a success.
    def _read(stream, q, native: int) -> Iterator[np.ndarray]:  # noqa: ANN001
        resampler = Resampler(native, sample_rate)  # low-pass, and no joins between blocks
        try:
            while True:
                try:
                    block = q.get(timeout=0.5)
                except queue.Empty:
                    yield None  # type: ignore[misc] — stall tick
                    continue
                mono = block.mean(axis=1) if block.ndim > 1 else block
                yield resampler(mono)
        finally:
            try:
                stream.stop()
            finally:
                stream.close()

    return _open
