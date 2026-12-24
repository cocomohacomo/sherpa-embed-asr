"""Utterance jobs and the zero-loss parallel finalizer back-end."""

from __future__ import annotations

import queue
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from .engine import SimulateStreamingAsr


@dataclass
class _JobPiece:
    """One speaker piece of an utterance (sample offsets into job.audio)."""

    lo: int
    hi: int
    s_lo: int
    s_hi: int
    speaker: Optional[str]
    overlaps: tuple
    speaker_count: int
    text: Optional[str] = None
    wall: float = 0.0
    times: Optional[list] = None
    # [(token, start relative to the piece, logprob)] (LLM interface)
    tokens: Optional[list] = None


@dataclass
class _UtteranceJob:
    """A finalized VAD utterance travelling through the job stages."""

    seq: int
    audio: np.ndarray
    audio_t0: float
    c0: int
    c1: int
    analysis: object = None
    segment_future: Optional[Future] = None
    relabel: object = None
    pieces: list = field(default_factory=list)
    dia_wall: float = 0.0
    warning: Optional[str] = None
    # The utterance ends at a commit cut (speech continues right after),
    # not at a VAD-closed pause: no forced sentence-end mark.
    cut_end: bool = False
    # Speakers the labeling created, with their use counts (retracted at
    # emit when none of their pieces has text).
    created: list = field(default_factory=list)
    # Set by _ParallelFinalizer.submit (stage B futures).
    analysis_future: Optional[Future] = None


_SENTINEL = object()


class _ParallelFinalizer:
    """Zero-loss parallel back-end for :class:`SimulateStreamingAsr`.

    Stage B (pool, stateless): ``_analyze_job`` and per-piece ``_run_asr``.
    Stage C (1 thread, stream order): ``_label_job`` — online clustering.
    Stage E (1 thread, stream order): ``_emit_job`` — events / metrics.

    sherpa-onnx releases the GIL inside ``decode_stream`` and the speaker
    extractor, and ORT sessions are safe for concurrent ``Run``; output is
    therefore identical to the serial path (verified in tests), only the
    wall clock shrinks. ``max_pending`` bounds RAM: ``submit`` blocks
    (back-pressure → the session spills input to disk; nothing is dropped).

    A stage failure is sticky: the first exception is raised once from
    :meth:`submit` / :meth:`drain`, later calls raise ``RuntimeError``
    chained to it (never a silent hang on a job that will not finish).
    The engine replaces a failed finalizer on ``reset()``.
    """

    def __init__(self, engine: "SimulateStreamingAsr", workers: int, max_pending: int = 32) -> None:
        self.engine = engine
        self.workers = max(1, int(workers))
        self.pool = ThreadPoolExecutor(self.workers, thread_name_prefix="asr-pool")
        self._label_q: "queue.Queue[object]" = queue.Queue()
        self._emit_q: "queue.Queue[object]" = queue.Queue()
        self._cond = threading.Condition()
        self._pending = 0
        self._pending_audio = 0
        self._partial_inflight = False
        self.max_pending = max(1, int(max_pending))
        self._failure: Optional[BaseException] = None
        self._failure_reported = False
        self._closed = False
        self._threads = [
            threading.Thread(target=self._label_loop, name="asr-label", daemon=True),
            threading.Thread(target=self._emit_loop, name="asr-emit", daemon=True),
        ]
        for t in self._threads:
            t.start()

    # -- producer side (engine / session thread) -------------------------
    @property
    def error(self) -> Optional[BaseException]:
        """First stage failure (None while healthy)."""
        return self._failure

    @property
    def failed(self) -> bool:
        return self._failure is not None

    @property
    def pending_jobs(self) -> int:
        with self._cond:
            return self._pending

    @property
    def pending_seconds(self) -> float:
        with self._cond:
            return self._pending_audio / float(self.engine.config.sample_rate)

    def _raise_if_failed(self) -> None:
        with self._cond:
            err = self._failure
            first = err is not None and not self._failure_reported
            if err is not None:
                self._failure_reported = True
        if err is None:
            return
        if first:
            raise err
        raise RuntimeError(f"parallel finalizer stopped after an earlier error: {err!r}") from err

    def submit(self, job: _UtteranceJob) -> None:
        self._raise_if_failed()
        if self._closed:
            raise RuntimeError("parallel finalizer is closed")
        with self._cond:
            while self._pending >= self.max_pending and self._failure is None:
                self._cond.wait(0.1)
            if self._failure is not None:
                failed = True
            else:
                failed = False
                self._pending += 1
                self._pending_audio += job.audio.size
        if failed:
            self._raise_if_failed()
        try:
            job.analysis_future = self.pool.submit(self.engine._analyze_job, job)
            # Segment decode does not depend on the speaker pieces: overlap
            # it with the analysis stage.
            job.segment_future = (
                self.pool.submit(self.engine._run_asr_detail, job.audio)
                if self.engine.config.asr_unit == "segment"
                else None
            )
        except BaseException:
            self._job_done(job)
            raise
        self._label_q.put(job)

    def submit_partial(
        self, audio: np.ndarray, t0: float, t1: float, start: int = -1
    ) -> bool:
        """Best-effort partial: only when no final work is waiting."""
        with self._cond:
            if self._pending or self._partial_inflight or self._failure is not None or self._closed:
                return False
            self._partial_inflight = True
        try:
            fut = self.pool.submit(self.engine._run_asr_tokens, audio)
        except BaseException:
            self._partial_done()
            raise
        self._emit_q.put(("partial", fut, audio.size, t0, t1, start))
        return True

    def _refuse_in_event(self) -> None:
        if threading.current_thread() in self._threads:
            raise RuntimeError("not allowed from inside on_event: the finals being emitted are not done")

    def drain(self) -> None:
        """Block until every submitted job has been emitted (or failed).

        Jobs already queued still run after a failure (their finals are
        delivered: zero-loss); every job ends in ``_job_done`` either way,
        so this cannot hang on the failed one. Called from an event (a stage
        thread) it could only wait for itself: refused.
        """
        self._refuse_in_event()
        with self._cond:
            while self._pending or self._partial_inflight:
                self._cond.wait(0.05)
        self._raise_if_failed()

    def close(self) -> None:
        """Stop the stage threads after the queued jobs (idempotent)."""
        if self._closed:
            return
        self._refuse_in_event()
        self._closed = True
        self._label_q.put(_SENTINEL)
        for t in self._threads:
            t.join(timeout=30)
        self.pool.shutdown(wait=True)

    # -- ordered stages -------------------------------------------------
    def _fail(self, exc: BaseException) -> None:
        with self._cond:
            if self._failure is None:
                self._failure = exc
            self._cond.notify_all()

    def _job_done(self, job: _UtteranceJob) -> None:
        with self._cond:
            self._pending = max(0, self._pending - 1)
            self._pending_audio = max(0, self._pending_audio - job.audio.size)
            self._cond.notify_all()

    def _partial_done(self) -> None:
        with self._cond:
            self._partial_inflight = False
            self._cond.notify_all()

    def _label_loop(self) -> None:
        eng = self.engine
        while True:
            job = self._label_q.get()
            if job is _SENTINEL:
                self._emit_q.put(_SENTINEL)
                return
            try:
                job.analysis_future.result()
                eng._label_job(job)
                seg = job.segment_future
                if seg is not None and (eng._segment_decode(job) or len(job.pieces) == 1):
                    futs = [seg]  # one piece spans the whole job audio
                else:
                    futs = [
                        self.pool.submit(eng._run_asr_detail, job.audio[p.lo : p.hi])
                        for p in job.pieces
                    ]
                self._emit_q.put(("final", job, futs))
            except BaseException as exc:  # noqa: BLE001
                self._job_done(job)
                self._fail(exc)

    def _emit_loop(self) -> None:
        eng = self.engine
        while True:
            item = self._emit_q.get()
            if item is _SENTINEL:
                return
            if item[0] == "partial":
                _, fut, n, t0, t1, start = item
                try:
                    text, wall, toks = fut.result()
                    eng._set_partial_tokens(start, toks)
                    eng._emit_partial(text, wall, n, t0, t1)
                except BaseException as exc:  # noqa: BLE001
                    self._fail(exc)
                finally:
                    self._partial_done()
                continue
            _, job, futs = item
            try:
                if job.segment_future is not None and futs[0] is job.segment_future:
                    if eng._segment_decode(job):
                        eng._split_segment(job, *futs[0].result())
                    else:
                        p0 = job.pieces[0]
                        p0.text, p0.wall, p0.times, p0.tokens = futs[0].result()
                else:
                    for piece, fut in zip(job.pieces, futs):
                        piece.text, piece.wall, piece.times, piece.tokens = fut.result()
                eng._emit_job(job)
            except BaseException as exc:  # noqa: BLE001
                self._fail(exc)
            finally:
                self._job_done(job)
