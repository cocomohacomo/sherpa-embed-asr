"""Early / turn / sentence commits of the open utterance (latency)."""

from __future__ import annotations

import numpy as np

from ..diarization import OnlineSpeakerClusterer


class CommitMixin:
    """Finalize the head of a long open utterance before VAD closes it."""

    def _maybe_sentence_commit(self, end: int) -> None:
        """Finalize the open utterance at a completed sentence (latency).

        Uses the latest partial decode (no extra ASR): a pause between two
        tokens (start-time gap >= sentence_commit_gap_sec) after text that
        the punctuation model's sentence-end table calls a strong sentence
        end. The cut snaps to the quietest frame inside that pause, at least
        sentence_commit_guard_sec behind the live edge. Sentence boundaries
        carry little acoustic context, so CER is unaffected while the
        median latency drops (docs/PHASE16).
        """
        cfg = self.config
        model = self._punct_model
        if not cfg.sentence_commit or model is None:
            return
        with self._diag_lock:
            lp = self._last_partial
        if lp is None or lp[0] != self._buffer_start:
            return  # stale (utterance already committed / finalized)
        sr = float(cfg.sample_rate)
        start = max(self._buffer_start, self._committed)
        if end - start < int(float(cfg.sentence_commit_min_sec) * sr):
            return
        origin, toks = lp
        guard = int(float(cfg.sentence_commit_guard_sec) * sr)
        text = ""
        best = None
        for i in range(len(toks) - 1):
            text += toks[i][0]
            t_i, t_n = toks[i][1], toks[i + 1][1]
            if t_n - t_i < float(cfg.sentence_commit_gap_sec) or len(text) < 4:
                continue
            lo = origin + int((t_i + 0.10) * sr)
            hi = origin + int(t_n * sr)
            if hi > end - guard or lo <= start:
                continue
            pe, evidence = model._end_prob(text)  # noqa: SLF001
            lo_p = np.log(max(pe, 1e-6) / max(1.0 - pe, 1e-6))
            if evidence >= cfg.sentence_commit_min_evidence and lo_p > cfg.sentence_commit_logodds:
                best = (lo, hi)
        if best is None:
            return
        lo, hi = best
        seg = self._ring.slice(lo, hi)
        frame = int(0.02 * sr)
        if seg.size >= frame:
            nf = seg.size // frame
            e = np.mean(seg[: nf * frame].reshape(nf, frame) ** 2, axis=1)
            cut = lo + int(np.argmin(e)) * frame + frame // 2
        else:
            cut = (lo + hi) // 2
        self._finalize_span(start, cut, self._take_preroll(start), cut)
        self._committed = cut
        self._buffer_start = cut
        self._partial_t0 = cut / sr
        self._set_partial_tokens(cut, None)
        self._sentence_commits += 1

    def _maybe_turn_commit(self, end: int) -> None:
        """Finalize the head of the open utterance at a speaker change.

        Every ``turn_commit_interval_sec`` of stream (default 0.5): pauses
        (>= turn_commit_pause_sec, 30 dB under the open audio's p90) whose
        surrounding windows embed as different voices; the earliest such
        pause becomes the cut. Turn boundaries are sentence boundaries, so
        ASR context is not split mid-sentence (docs/PHASE16).
        """
        cfg = self.config
        dia = self.diarizer
        if not cfg.turn_commit or not isinstance(dia, OnlineSpeakerClusterer):
            return
        if dia._embedder is None:  # noqa: SLF001 — fingerprint is too weak
            return
        sr = float(cfg.sample_rate)
        start = max(self._buffer_start, self._committed)
        win = int(float(cfg.turn_commit_window_sec) * sr)
        guard = int(float(cfg.turn_commit_guard_sec) * sr)
        if end - start < 2 * win + guard:
            return
        interval = float(cfg.turn_commit_interval_sec or 0.25)
        if interval <= 0:
            interval = 0.25
        if end - self._last_turn_try < int(interval * sr):
            return
        self._last_turn_try = end
        audio = self._ring.slice(start, end)
        cut, checked, p_lo, p_hi = dia.find_turn_cut(
            audio,
            int(sr),
            win,
            audio.size - win - guard,
            win,
            float(cfg.turn_commit_threshold),
            float(cfg.turn_commit_pause_sec),
            float(dia.config.pause_db),
            self._turn_checked - start,
        )
        self._turn_checked = start + checked
        if cut < 0:
            return
        cut += start
        # Head pads into the pause; the rest gets the pause as pre-roll
        # (silence only: no word is decoded twice, no onset is clipped).
        self._finalize_span(
            start, cut, self._take_preroll(start), max(cut, start + p_hi), cut_end=True
        )
        self._preroll_from = min(cut, start + p_lo)
        self._committed = cut
        self._buffer_start = cut
        self._partial_t0 = cut / sr
        self._set_partial_tokens(cut, None)
        self._turn_commits += 1

    def _take_preroll(self, start: int) -> int:
        """ASR pad start for a span beginning at the last commit cut."""
        p, self._preroll_from = self._preroll_from, -1
        return p if 0 <= p <= start and start == self._committed else start

    def _maybe_early_commit(self, end: int) -> None:
        """Finalize the head of a long ongoing utterance at a pause.

        Silero only closes a segment after ``min_silence_duration``;
        meetings with short pauses produce 10–20 s segments whose pieces
        would wait for the segment end. Once the open utterance exceeds
        ``early_commit_sec``, cut at the quietest 0.12 s stretch that is
        at least ``early_commit_guard_sec`` behind the live edge (a real
        pause, or forced beyond 1.5x), and finalize everything before it.
        """
        cfg = self.config
        limit = float(cfg.early_commit_sec)
        if limit <= 0:
            return
        sr = float(cfg.sample_rate)
        start = max(self._buffer_start, self._committed)
        if end - start < int(limit * sr):
            return
        # Throttle by stream position (deterministic for file / live).
        if end - self._last_commit_try < int(0.25 * sr):
            return
        self._last_commit_try = end
        guard = int(float(cfg.early_commit_guard_sec) * sr)
        lo = start + int(2.0 * sr)
        hi = end - guard
        if hi - lo < int(0.2 * sr):
            return
        audio = self._ring.slice(lo, hi)
        frame = int(0.02 * sr)
        nf = audio.size // frame
        if nf < 8:
            return
        db = 10.0 * np.log10(
            np.mean(audio[: nf * frame].reshape(nf, frame) ** 2, axis=1) + 1e-10
        )
        win = max(1, int(round(0.12 / 0.02)))
        smooth = np.convolve(db, np.ones(win) / win, mode="same")
        k = int(np.argmin(smooth))
        p90 = float(np.percentile(db, 90))
        depth = float(cfg.early_commit_quiet_db)
        rel = float(cfg.early_commit_quiet_rel)
        if rel > 0:
            depth = min(depth, rel * (p90 - float(np.percentile(db, 5))))
        quiet = smooth[k] < p90 - depth
        factor = float(cfg.early_commit_force_factor)
        forced = factor > 0 and end - start >= int(factor * limit * sr)
        if not (quiet or forced):
            return
        cut = lo + k * frame + frame // 2
        self._finalize_span(start, cut, self._take_preroll(start), cut, cut_end=True)
        self._committed = cut
        self._buffer_start = cut
        self._partial_t0 = cut / sr
        self._early_commits += 1
