"""Adapter surface for whisper-diarization-suite benchmark entrypoints.

When the suite source becomes available locally, map its CLI/UI here without
changing the compare.json schema used by the 配布セット report.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

# Observed / expected suite layouts (to be confirmed when clone works).
SUITE_ENTRY_CANDIDATES = (
    "benchmark/run_benchmark.py",
    "apps/benchmark/main.py",
    "scripts/benchmark.py",
    "bench/run.py",
    "ui/benchmark_app.py",
)


def discover_suite_entrypoint(suite_root: Path) -> Optional[Path]:
    for rel in SUITE_ENTRY_CANDIDATES:
        path = suite_root / rel
        if path.is_file():
            return path
    return None


def suite_metrics_schema() -> dict:
    """Canonical columns for side-by-side comparison."""
    return {
        "backend": str,
        "mode": str,
        "rtf": float,
        "wall_clock_sec": float,
        "audio_sec": float,
        "rss_bytes": int,
        "cer": float,
        "passes_rtf_gate": bool,
        "status": str,
        "wav": str,
    }
