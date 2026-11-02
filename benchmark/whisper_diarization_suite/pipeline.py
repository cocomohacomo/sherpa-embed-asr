"""RealtimePipeline typing alias — Zipformer implements this surface."""

from __future__ import annotations

from typing import Any, Protocol
from concurrent.futures import Future


class RealtimePipeline(Protocol):
    asr_device: str
    ready: bool
    loading: bool
    on_diagnostic: Any
    warmup_breakdown: dict[str, float]
    realtime_lag_seconds: float
    shedding_level: int
    dropped_audio_seconds: float
    stats: Any

    def start_warmup(self) -> Future[float]: ...

    def transcribe_file(self, path, *, on_progress: Any = None) -> Any: ...

    def close(self, timeout: float = 30.0) -> None: ...
