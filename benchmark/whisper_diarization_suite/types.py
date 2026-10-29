"""Transcript result shapes expected by EngineHost."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    speaker: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TranscriptSegment":
        return cls(
            start=float(data.get("start", 0)),
            end=float(data.get("end", 0)),
            text=str(data.get("text", "")),
            speaker=data.get("speaker"),
        )


@dataclass
class TranscriptResult:
    segments: list[TranscriptSegment] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    audio_seconds: float = 0.0
    processing_seconds: float = 0.0
    text: str = ""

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
