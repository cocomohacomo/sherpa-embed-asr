"""Transcript result shapes expected by EngineHost."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Sequence


def is_anonymous_speaker(spk: str | None) -> bool:
    """True for engine-assigned ``spk_N`` (not a user voiceprint name)."""
    return bool(spk) and str(spk).startswith("spk_")


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    speaker: str | None = None
    overlapped: bool = False
    overlap_ranges: tuple[tuple[float, float], ...] = ()
    # Phase 20 voiceprint (empty when identification is off).
    speaker_status: str | None = None
    speaker_confidence: float | None = None
    speaker_name: str | None = None
    speaker_enrolled: bool = False
    speech_t0: float | None = None
    speech_t1: float | None = None
    engine_speaker: str | None = None
    # realtime feedback (docs/REALTIME_FEEDBACK.md): the engine id at emission
    # (relabel rows refer to it), how often the shown speaker changed since and
    # who changed it last ("auto" relabel / "user" correction) for the screen
    emitted_speaker: str | None = None
    speaker_rev: int = 0
    speaker_by: str | None = None
    edited: bool = False  # the user corrected the text on screen
    # text worker (C++ engine): text is the 正文 once it arrived, raw_text the
    # final as recognized; corrected = an applied context correction;
    # suggestions = edits left for the user ({"kind", "from", "to", ...}).
    raw_text: str | None = None
    corrected: bool = False
    suggestions: list = field(default_factory=list)
    doubt: str = ""  # the text with 【】 around what the ASR doubted (no alternative)
    language: str = ""  # another language's model wrote it ("" = the main, Japanese)
    # seconds of the utterance's start the engine no longer held: the text
    # misses its beginning (0 = complete; docs/DECODE_INTEGRITY_DECISIONS.md)
    lost_head_sec: float = 0.0
    # same-reading spellings the engine is not sure of (docs/HOMOPHONE.md):
    # [{"id", "at", "len", "reading", "current", "options": [{"text", "p"}]}],
    # at / len in characters of text; the screen shows [a/b/other] there
    choices: list = field(default_factory=list)
    unix_t0: float | None = None
    # what the library's speed looks like on screen (docs/POSTPROCESS.md §7):
    # stage "asr" = the text as the ASR decoded it, "text" = after the text
    # post-processing (正文化) replaced it, "" = one step (no text worker);
    # asr_lag = seconds from the end of the speech (the audio fed) to the text
    # shown, text_lag = seconds from that to its 正文
    stage: str = ""
    asr_lag: float | None = None
    text_lag: float | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # JSON / UI expect a list for ranges.
        data["overlap_ranges"] = [list(pair) for pair in self.overlap_ranges]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TranscriptSegment":
        ranges = data.get("overlap_ranges") or ()
        conf = data.get("speaker_confidence")
        return cls(
            start=float(data.get("start", 0)),
            end=float(data.get("end", 0)),
            text=str(data.get("text", "")),
            speaker=data.get("speaker"),
            overlapped=bool(data.get("overlapped", False)),
            overlap_ranges=tuple(
                (float(a), float(b)) for a, b in ranges
            ),
            speaker_status=data.get("speaker_status"),
            speaker_confidence=(
                None if conf is None or conf == "" else float(conf)
            ),
            speaker_name=data.get("speaker_name"),
            speaker_enrolled=bool(data.get("speaker_enrolled", False)),
            raw_text=data.get("raw_text"),
            corrected=bool(data.get("corrected", False)),
            suggestions=list(data.get("suggestions") or []),
            choices=list(data.get("choices") or []),
            language=str(data.get("language") or ""),
            lost_head_sec=float(data.get("lost_head_sec") or 0.0),
            unix_t0=data.get("unix_t0"),
            speech_t0=(
                None
                if data.get("speech_t0") is None
                else float(data["speech_t0"])
            ),
            speech_t1=(
                None
                if data.get("speech_t1") is None
                else float(data["speech_t1"])
            ),
            engine_speaker=data.get("engine_speaker"),
        )


def identification_counts(
    segments: Sequence[TranscriptSegment],
) -> dict[str, int]:
    """Count distinct speakers and voiceprint-identified pieces."""
    speakers = {seg.speaker for seg in segments if seg.speaker}
    identified = [
        seg
        for seg in segments
        if seg.speaker_enrolled or seg.speaker_status == "identified"
    ]
    identified_speakers = {
        seg.speaker for seg in identified if seg.speaker
    }
    return {
        "speakers": len(speakers),
        "identified_segments": len(identified),
        "identified_speakers": len(identified_speakers),
    }


@dataclass
class TranscriptResult:
    segments: list[TranscriptSegment] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    audio_seconds: float = 0.0
    processing_seconds: float = 0.0
    text: str = ""
    # Stopped by the user before the end (audio_seconds = the part processed).
    stopped: bool = False
    total_audio_seconds: float = 0.0

    @property
    def rtf(self) -> float:
        if self.audio_seconds <= 0:
            return 0.0
        return self.processing_seconds / self.audio_seconds

    @property
    def meets_realtime_budget(self) -> bool:
        return self.rtf <= 1.2

    @property
    def duration_seconds(self) -> float:
        return self.audio_seconds


class FileCancelled(Exception):
    """A file job was cancelled (nothing is kept)."""


class FileControl:
    """Pause / resume / stop / cancel of a running file job.

    The pipeline calls :meth:`wait` before each chunk: it blocks while
    paused and returns at once after stop / cancel. ``stop`` keeps what was
    processed so far (the result covers the audio up to that point);
    ``cancel`` discards it (``FileCancelled``).
    """

    def __init__(self) -> None:
        self._go = threading.Event()
        self._go.set()
        self._lock = threading.Lock()
        self.stopped = False
        self.cancelled = False

    @property
    def paused(self) -> bool:
        return not self._go.is_set() and not (self.stopped or self.cancelled)

    def pause(self) -> None:
        with self._lock:
            if not (self.stopped or self.cancelled):
                self._go.clear()

    def resume(self) -> None:
        self._go.set()

    def stop(self) -> None:
        with self._lock:
            self.stopped = True
        self._go.set()

    def cancel(self) -> None:
        with self._lock:
            self.cancelled = True
        self._go.set()

    @property
    def ended(self) -> bool:
        return self.stopped or self.cancelled

    def wait(self, timeout: float | None = None) -> bool:
        """Block while paused; True = go on, False = stop / cancel requested."""
        self._go.wait(timeout)
        return not self.ended


def compact_speakers(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Anonymous ``spk_N`` renumbered in order of first appearance.

    Engine ids are internal: merged or retracted speakers leave gaps and are
    not reused. Enrolled / user-named ids (Phase 20 voiceprints) stay as
    typed so the screen can show a real name.
    """
    order: dict[str, str] = {}
    out = []
    for seg in segments:
        spk = seg.speaker
        if spk is not None and is_anonymous_speaker(spk):
            if spk not in order:
                order[spk] = f"spk_{len(order)}"
            spk = order[spk]
        out.append(replace(seg, speaker=spk))
    return out
