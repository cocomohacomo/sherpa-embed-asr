"""Capture stream protocol used by EngineHost mic test / live."""

from __future__ import annotations

from typing import Iterator, Protocol


class CaptureStream(Protocol):
    def __enter__(self) -> "CaptureStream": ...

    def __exit__(self, *args) -> None: ...

    def frames(self, stop) -> Iterator: ...
