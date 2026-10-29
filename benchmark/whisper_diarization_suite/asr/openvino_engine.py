"""OpenVINO compile-cache helpers (optional; Zipformer may not use IR cache)."""

from __future__ import annotations

from pathlib import Path


def compile_cache_candidates() -> list[Path]:
    return []
