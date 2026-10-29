"""Diagnostic callback payload for EngineHost."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    source: str = "pipeline"
