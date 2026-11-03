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

from .errors import CaptureError

Opener = Callable[[], Iterator[np.ndarray]]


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

    def _open(self) -> Iterator[np.ndarray]:
        try:
            return iter(self.opener())
        except Exception as exc:  # noqa: BLE001
            raise CaptureError(f"cannot open audio device: {exc}") from exc

    def __iter__(self) -> Iterator[np.ndarray]:
        stream = self._open()
        last_audio = self.clock()
        while not self._stop.is_set():
            reason = None
            try:
                chunk = next(stream)
                if chunk is None:  # opener's "no data yet" tick
                    if self.clock() - last_audio > self.stall_seconds:
                        reason = f"no audio for {self.stall_seconds:.0f} s"
                    else:
                        continue
                else:
                    last_audio = self.clock()
                    yield np.asarray(chunk, dtype=np.float32).reshape(-1)
                    continue
            except StopIteration:
                reason = "stream ended"
            except Exception as exc:  # noqa: BLE001 — device error
                reason = f"{type(exc).__name__}: {exc}"
            lost_at = last_audio
            if self.on_lost:
                self.on_lost(reason or "lost")
            stream = self._reconnect(lost_at)
            if stream is None:
                return
            # Silence for the whole outage keeps the timeline aligned.
            gap = max(0.0, self.clock() - lost_at)
            self.gap_seconds += gap
            n = int(gap * self.sample_rate)
            step = self.sample_rate
            for i in range(0, n, step):
                yield np.zeros(min(step, n - i), dtype=np.float32)
            last_audio = self.clock()
            self.reconnects += 1
            if self.on_restored:
                self.on_restored()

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
        stream.start()
        try:
            while True:
                try:
                    block = q.get(timeout=0.5)
                except queue.Empty:
                    yield None  # type: ignore[misc] — stall tick
                    continue
                mono = block.mean(axis=1) if block.ndim > 1 else block
                yield _resample(mono, native, sample_rate)
        finally:
            stream.stop()
            stream.close()

    return _open


def _resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or x.size == 0:
        return x.astype(np.float32)
    n = int(round(x.size * dst / src))
    pos = np.linspace(0, x.size - 1, n)
    return np.interp(pos, np.arange(x.size), x).astype(np.float32)
