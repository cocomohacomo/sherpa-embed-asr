"""Utterance job stages: analyze → label → decode → emit."""

from __future__ import annotations

from typing import Optional, Protocol, Sequence

import numpy as np

from ..diarization import OnlineSpeakerClusterer
from ..events import TranscriptSegment
from ..metrics import WallTimer
from .jobs import _JobPiece, _UtteranceJob
from .text import _char_stamps


class _SpeakerClusterer(Protocol):
    """Host pipeline contract (PCM split, not user naming).

    User voiceprint APIs (oed ``label_segment(t0, t1, speaker_id)``) must
    not be reached from these stages.
    """

    speaker_count: int

    def analyze(
        self,
        pcm: np.ndarray,
        sample_rate: Optional[int] = None,
    ) -> object:
        ...

    def label_analyzed(self, analysis: object, t0: float) -> Sequence:
        ...


class JobStagesMixin:
    """Diarization labeling, segment splitting and final/speaker events."""

    # --- job stages ---------------------------------------------------
    def _segment_decode(self, job: "_UtteranceJob") -> bool:
        """Whole-utterance decode applies (segment mode, several pieces)."""
        return self.config.asr_unit == "segment" and len(job.pieces) > 1

    def _split_segment(
        self,
        job: "_UtteranceJob",
        text: str,
        wall: float,
        times: Optional[list[float]],
        tokens: Optional[list] = None,
    ) -> None:
        """Distribute one utterance decode over the speaker pieces.

        Each character goes to the piece containing its start time (+
        ``asr_split_shift_sec``; snapping boundaries to token gaps or
        shifting gave no gain, docs/PHASE17). Punctuation / spaces follow
        the previous character. Without timestamps the text falls back to
        piece decoding.
        """
        from ..punct_model import _STRIP

        pieces = job.pieces
        if times is None:
            for p in pieces:
                p.text, p.wall, p.times, p.tokens = self._run_asr_detail(job.audio[p.lo : p.hi])
            return
        sr = float(self.config.sample_rate)
        shift = float(self.config.asr_split_shift_sec)
        bounds = [p.hi / sr for p in pieces[:-1]]
        texts = [""] * len(pieces)
        ptimes: list[list[float]] = [[] for _ in pieces]
        k = 0
        ti = 0
        for ch in text:
            if ch in _STRIP or ch.isspace():
                texts[k] += ch
                continue
            t = float(times[ti]) if ti < len(times) else (pieces[-1].hi / sr)
            ti += 1
            while k < len(bounds) and t + shift >= bounds[k]:
                k += 1
            texts[k] += ch
            # float32 like the native split (identical exported times)
            ptimes[k].append(float(np.float32(t - pieces[k].lo / sr)))
        total = sum(max(1, p.hi - p.lo) for p in pieces)
        # Tokens follow the same start-time rule as the characters.
        ptoks: list[list] = [[] for _ in pieces]
        k = 0
        for tok, t, lp in tokens or ():
            while k < len(bounds) and t + shift >= bounds[k]:
                k += 1
            ptoks[k].append((tok, t - pieces[k].lo / sr, lp))
        for p, tx, tm, tk in zip(pieces, texts, ptimes, ptoks):
            p.text = tx.strip()
            p.times = tm
            p.tokens = tk if tokens is not None else None
            p.wall = wall * max(1, p.hi - p.lo) / total

    def _analyze_job(self, job: "_UtteranceJob") -> None:
        """Stateless: embeddings / change points / segmentation frames."""
        dia: Optional[_SpeakerClusterer] = self.diarizer
        if dia is None:
            return
        try:
            with WallTimer() as timer:
                job.analysis = dia.analyze(
                    job.audio[job.c0 : job.c1], int(self.config.sample_rate)
                )
            job.dia_wall += timer.elapsed
        except Exception as exc:  # noqa: BLE001 — fail-open like suite
            job.warning = f"diarization_failed: {exc}"

    def _label_job(self, job: "_UtteranceJob") -> None:
        """Ordered: clustering (stateful) → pieces with speaker ids."""
        sr = float(self.config.sample_rate)
        audio, c0, c1 = job.audio, job.c0, job.c1
        dia: Optional[_SpeakerClusterer] = self.diarizer
        pieces: list[_JobPiece] = []
        if dia is not None and job.warning is None:
            core = audio[c0:c1]
            t_core = job.audio_t0 + c0 / sr
            try:
                with WallTimer() as timer:
                    analysis = job.analysis
                    if analysis is None:
                        analysis = dia.analyze(core, int(sr))
                        job.analysis = analysis
                    labeled = dia.label_analyzed(analysis, t_core)
                job.dia_wall += timer.elapsed
                if isinstance(dia, OnlineSpeakerClusterer):
                    job.created = dia.created_speakers()
                last = len(labeled) - 1
                count = dia.speaker_count
                for k, piece in enumerate(labeled):
                    a, b, spk = piece[0], piece[1], piece[2]
                    sa = getattr(piece, "speech_start", -1)
                    sb = getattr(piece, "speech_end", -1)
                    if sa < 0 or sb <= sa:
                        sa, sb = a, b
                    # Outer pieces keep the ASR pad; inner cuts are exact.
                    pieces.append(
                        _JobPiece(
                            lo=0 if k == 0 else c0 + a,
                            hi=audio.size if k == last else c0 + b,
                            s_lo=c0 + sa,
                            s_hi=c0 + sb,
                            speaker=spk,
                            overlaps=tuple(
                                (c0 + o0, c0 + o1, o_spk)
                                for o0, o1, o_spk in getattr(piece, "overlaps", ())
                            ),
                            speaker_count=count,
                        )
                    )
            except Exception as exc:  # noqa: BLE001 — fail-open like suite
                pieces = []
                job.warning = f"diarization_failed: {exc}"
        if not pieces:
            pieces = [_JobPiece(0, audio.size, c0, c1, None, (), 0)]
        job.pieces = pieces

    def _emit_job(self, job: "_UtteranceJob") -> None:
        """Ordered: metrics + events for every piece of one utterance."""
        if job.warning is not None:
            code, _, msg = job.warning.partition(": ")
            self._emit({"type": "metrics", "text": code, "warning": msg})
        if job.dia_wall > 0:
            self.metrics.add_diarization_wall(job.dia_wall)
        self._retract_textless_speakers(job)
        self._live_relabel(job)
        sr = float(self.config.sample_rate)
        t0 = job.audio_t0
        last = len(job.pieces) - 1
        for k, p in enumerate(job.pieces):
            s_t0, s_t1 = t0 + p.s_lo / sr, t0 + p.s_hi / sr
            self._emit_final(
                job.audio[p.lo : p.hi],
                t0 + p.lo / sr,
                t0 + p.hi / sr,
                s_t0,
                s_t1,
                p.speaker,
                overlaps=[
                    (max(t0 + o0 / sr, s_t0), min(t0 + o1 / sr, s_t1), o_spk)
                    for o0, o1, o_spk in p.overlaps
                ],
                text=p.text,
                wall=p.wall,
                speaker_count=p.speaker_count,
                char_times=p.times,
                cut_end=job.cut_end or k < last,
                tokens=p.tokens,
            )
        if job.relabel:
            self._emit_relabel(job.relabel, final=False)

    def _live_relabel(self, job: "_UtteranceJob") -> None:
        """Phase 19: periodic session re-clustering → live prototypes. Runs
        after the retraction (it rebuilds the prototypes, which makes them
        non-retractable) and before the job's events, as before."""
        dia = self.diarizer
        if not isinstance(dia, OnlineSpeakerClusterer) or job.warning is not None:
            return
        try:
            job.relabel = dia.maybe_live_relabel(job.audio_t0 + job.c1 / float(self.config.sample_rate))
        except Exception as exc:  # noqa: BLE001 — keep live labels
            job.relabel = None
            self._emit({"type": "metrics", "text": "relabel_failed", "warning": str(exc)})

    def _retract_textless_speakers(self, job: "_UtteranceJob") -> None:
        """A speaker this job created whose pieces all decoded to nothing
        (noise heard as a voice) is undone before any event: no phantom id,
        no gap in the numbering (the job's newer ids move down), no noise in
        the session history. Text-less pieces produce no events anyway
        (_emit_final). Then the deferred soft-cap merge runs."""
        dia = self.diarizer
        if not isinstance(dia, OnlineSpeakerClusterer):
            return
        if job.created:
            voiced: dict = {}
            partners = set()
            for p in job.pieces:
                voiced[p.speaker] = voiced.get(p.speaker, False) or bool((p.text or "").strip())
                partners.update(o[2] for o in p.overlaps if o[2])
            movable = dict(job.created)
            retracted = 0
            for spk, uses in reversed(job.created):  # newest first
                if voiced.get(spk, False) or spk in partners:
                    continue
                del movable[spk]
                renames = dia.retract(spk, uses, movable)
                if renames is None:
                    movable[spk] = uses
                    continue
                retracted += 1
                movable = {renames.get(k, k): v for k, v in movable.items()}
                for p in job.pieces:
                    p.speaker = renames.get(p.speaker, p.speaker)
                    p.overlaps = tuple((a, b, renames.get(o, o)) for a, b, o in p.overlaps)
        else:
            retracted = 0
        dia.enforce_soft_cap()
        # Counts were taken at labeling (before retraction / deferred merge).
        for p in job.pieces:
            if p.speaker_count is not None:
                p.speaker_count = max(0, min(p.speaker_count - retracted, dia.speaker_count))

    def _emit_relabel(self, segs: list, *, final: bool) -> list[dict]:
        rows = [{"t0": t0, "t1": t1, "from": old, "to": new} for t0, t1, old, new in segs]
        if rows:
            self._emit(
                {
                    "type": "speaker_relabel",
                    "segments": rows,
                    "changed": sum(1 for x in rows if x["from"] != x["to"]),
                    "final": final,
                    # same keys as the C++ engine (docs/REALTIME_FEEDBACK.md); the
                    # python reference has no user edits, so no "user" batches / names
                    "kind": "final" if final else "live",
                    "names": {},
                }
            )
        return rows

    def _emit_final(
        self,
        audio: np.ndarray,
        t0: float,
        t1: float,
        speech_t0: float,
        speech_t1: float,
        spk_id: Optional[str],
        overlaps: Optional[list[tuple[float, float, Optional[str]]]] = None,
        *,
        text: Optional[str] = None,
        wall: float = 0.0,
        speaker_count: Optional[int] = None,
        char_times: Optional[list] = None,
        cut_end: bool = False,
        tokens: Optional[list] = None,
    ) -> None:
        overlaps = [o for o in (overlaps or []) if o[1] > o[0]]
        if text is None:
            text, wall, char_times, tokens = self._run_asr_detail(audio)
        raw_text = text
        llm = bool(self.config.llm_context)
        dict_edits: Optional[list] = [] if llm else None
        text = self._postprocess_text(text, char_times, cut_end=cut_end, edits=dict_edits)
        audio_sec = audio.size / float(self.config.sample_rate)
        sample = self.metrics.add(
            audio_sec=audio_sec, wall_sec=wall, text=text, is_final=True
        )
        if not (raw_text or "").strip():
            return  # nothing heard (or noise dropped): no empty final / turn
        final_ev: dict = {
            "type": "final",
            "text": text,
            "raw_text": raw_text,
            "t0": t0,
            "t1": t1,
            # Unpadded VAD speech span (speaker-turn timing).
            "speech_t0": speech_t0,
            "speech_t1": speech_t1,
            "rtf": sample.rtf,
            "audio_sec": audio_sec,
            "wall_sec": wall,
            "provider_used": self.provider_used,
            # Phase 19: absolute start time of every non-punctuation char
            # of raw_text (empty when the decoder gave no timestamps).
            "chars": _char_stamps(raw_text, char_times, t0),
        }
        if self.diarizer is not None:
            final_ev["speaker"] = spk_id
            final_ev["spk_id"] = spk_id
            # Suite-compatible overlap fields + the partner voice (Suite
            # only had times; one speaker per ASR segment).
            final_ev["overlapped"] = bool(overlaps)
            final_ev["overlap_ranges"] = [[a, b] for a, b, _ in overlaps]
            final_ev["overlap_speakers"] = [o for _, _, o in overlaps]
            final_ev["backchannel"] = self._is_backchannel(
                text, speech_t1 - speech_t0
            )
            # Optional per-segment speaker identification (custom diarizer).
            info = getattr(self.diarizer, "speaker_info", None)
            if info is not None:
                final_ev.update(info(speech_t0, speech_t1, spk_id))
        if llm:
            final_ev["id"] = self._next_final_id()
        self._emit(final_ev)
        if llm:
            self._emit_llm_context(final_ev, tokens, t0, dict_edits or [], cut_end)

        if self.diarizer is not None:
            self._emit(
                {
                    "type": "speaker",
                    "spk_id": spk_id,
                    "speaker": spk_id,
                    "text": text,
                    "t0": speech_t0,
                    "t1": speech_t1,
                    "speaker_count": (
                        speaker_count
                        if speaker_count is not None
                        else self.diarizer.speaker_count
                    ),
                    "overlapped": bool(overlaps),
                    "backchannel": final_ev["backchannel"],
                }
            )
            for o_t0, o_t1, o_spk in overlaps:
                # Second simultaneous voice (overlapped aizuchi / cross-talk).
                self._emit(
                    {
                        "type": "overlap",
                        "spk_id": o_spk,
                        "speaker": o_spk,
                        "primary": spk_id,
                        "t0": o_t0,
                        "t1": o_t1,
                        "backchannel": (o_t1 - o_t0)
                        <= self._backchannel_seconds(),
                    }
                )
            seg = TranscriptSegment(
                start=speech_t0,
                end=speech_t1,
                text=text,
                speaker=spk_id,
                overlapped=bool(overlaps),
                backchannel=final_ev["backchannel"],
            )
            for turn_ev in self.turn_merger.add(seg):
                self._emit(turn_ev.to_dict())
        # LLM post-process is async; finals already emitted above.
        self._request_polish(text, t0, t1)
        self._emit(
            {
                "type": "metrics",
                "text": "rtf_warn"
                if self.metrics.rtf > self.config.rtf_warn_threshold
                else "rtf_ok",
                **self.metrics.summary(),
            }
        )

    def _backchannel_seconds(self) -> float:
        return float(self.turn_merger.options.backchannel_seconds)

    def _is_backchannel(self, text: str, speech_sec: float) -> bool:
        """Short aizuchi: pure backchannel text, or very short speech."""
        from ..cer import is_pure_backchannel_text

        if speech_sec > 2.0 * self._backchannel_seconds():
            return False
        stripped = (text or "").strip()
        if stripped and is_pure_backchannel_text(stripped):
            return True
        return speech_sec <= self._backchannel_seconds() and len(stripped) <= 4
