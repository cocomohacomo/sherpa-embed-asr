"""Stage timing bag compatible with EngineHost._stages()."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StageTimes:
    asr: float = 0.0
    diarize: float = 0.0
    diarize_wait: float = 0.0
    vad: float = 0.0
    condition: float = 0.0
    polish: float = 0.0
    segment: float = 0.0
    # Interim (partial) decodes for the UI preview; included in ``total``.
    partial: float = 0.0
    partial_calls: int = 0
    total: float = 0.0
    asr_calls: int = 0
    slices: int = 0
    audio_seconds: float = 0.0
    extras: dict = field(default_factory=dict)

    @property
    def rtf(self) -> float:
        if self.audio_seconds <= 0:
            return 0.0
        return self.total / self.audio_seconds
