"""Transcript result shapes expected by EngineHost."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    speaker: str | None = None
    overlapped: bool = False
    overlap_ranges: tuple[tuple[float, float], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # JSON / UI expect a list for ranges.
        data["overlap_ranges"] = [list(pair) for pair in self.overlap_ranges]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TranscriptSegment":
        ranges = data.get("overlap_ranges") or ()
        return cls(
            start=float(data.get("start", 0)),
            end=float(data.get("end", 0)),
            text=str(data.get("text", "")),
            speaker=data.get("speaker"),
            overlapped=bool(data.get("overlapped", False)),
            overlap_ranges=tuple(
                (float(a), float(b)) for a, b in ranges
            ),
        )


@dataclass
class TranscriptResult:
    segments: list[TranscriptSegment] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    audio_seconds: float = 0.0
    processing_seconds: float = 0.0
    text: str = ""
    # Stopped by the user before the end (audio_seconds = the part processed).
    stopped: bool = False
    total_audio_seconds: float = 0.0

    @property
    def rtf(self) -> float:
        if self.audio_seconds <= 0:
            return 0.0
        return self.processing_seconds / self.audio_seconds

    @property
    def meets_realtime_budget(self) -> bool:
        return self.rtf <= 1.2

    @property
    def duration_seconds(self) -> float:
        return self.audio_seconds


class FileCancelled(Exception):
    """A file job was cancelled (nothing is kept)."""


class FileControl:
    """Pause / resume / stop / cancel of a running file job.

    The pipeline calls :meth:`wait` before each chunk: it blocks while
    paused and returns at once after stop / cancel. ``stop`` keeps what was
    processed so far (the result covers the audio up to that point);
    ``cancel`` discards it (``FileCancelled``).
    """

    def __init__(self) -> None:
        self._go = threading.Event()
        self._go.set()
        self._lock = threading.Lock()
        self.stopped = False
        self.cancelled = False

    @property
    def paused(self) -> bool:
        return not self._go.is_set() and not (self.stopped or self.cancelled)

    def pause(self) -> None:
        with self._lock:
            if not (self.stopped or self.cancelled):
                self._go.clear()

    def resume(self) -> None:
        self._go.set()

    def stop(self) -> None:
        with self._lock:
            self.stopped = True
        self._go.set()

    def cancel(self) -> None:
        with self._lock:
            self.cancelled = True
        self._go.set()

    @property
    def ended(self) -> bool:
        return self.stopped or self.cancelled

    def wait(self, timeout: float | None = None) -> bool:
        """Block while paused; True = go on, False = stop / cancel requested."""
        self._go.wait(timeout)
        return not self.ended


def compact_speakers(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Speakers renumbered spk_0, spk_1, ... in order of first appearance.

    Engine ids are internal: merged or retracted speakers leave gaps and are
    not reused. For display the labels that actually carry text are numbered
    without gaps (same speaker → same label)."""
    order: dict[str, str] = {}
    out = []
    for seg in segments:
        spk = seg.speaker
        if spk is not None:
            if spk not in order:
                order[spk] = f"spk_{len(order)}"
            spk = order[spk]
        out.append(TranscriptSegment(seg.start, seg.end, seg.text, spk, seg.overlapped, seg.overlap_ranges))
    return out
