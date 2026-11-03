"""Stream audio through the Python engine and observe the decoded pieces."""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np


def stream(
    cfg: Any,
    pcm: np.ndarray,
    *,
    on_event: Optional[Callable[[dict], None]] = None,
    on_job: Optional[Callable[[Any], None]] = None,
    chunk: int = 1600,
) -> None:
    """Run one recording. ``on_job(job)`` sees every utterance job before it
    is emitted: ``job.pieces`` (``speaker``, ``text``; one per speaker piece)
    and ``job.cut_end`` (the job ends at an early / turn commit, not at VAD).
    The engine has no public hook for pieces; this is the one place that
    reaches into it (python/tests/test_diagnostics.py keeps it honest)."""
    from ..pipeline import SimulateStreamingAsr

    eng = SimulateStreamingAsr(cfg)
    if on_event is not None:
        eng.on_event = on_event
    if on_job is not None:
        emit = eng._emit_job  # noqa: SLF001

        def observed(job: Any) -> None:
            on_job(job)
            emit(job)

        eng._emit_job = observed  # noqa: SLF001
    eng.init()
    try:
        for i in range(0, pcm.size, chunk):
            eng.push_pcm(pcm[i : i + chunk])
        eng.flush()
    finally:
        eng.close()
