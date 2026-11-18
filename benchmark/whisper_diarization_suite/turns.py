"""Speaker turn merging (anonymous spk; unbounded)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from .types import TranscriptSegment


@dataclass
class TurnOptions:
    # 0 = no limit: consecutive lines of the same speaker are one turn however
    # long the pause or the turn (the bench's default)
    max_gap_seconds: float = 0.0
    max_turn_seconds: float = 0.0
    backchannel_seconds: float = 1.0
    # Suite UI 互換: 話者なしは既定でまとめない。0 秒上限は「切らない」。
    merge_unknown: bool = False
    absorb_backchannel: bool = True


@dataclass
class MergedTurn:
    start: float
    end: float
    text: str
    speaker: str | None = None
    parts: list[dict[str, Any]] = field(default_factory=list)
    speaker_status: str | None = None
    speaker_name: str | None = None
    speaker_enrolled: bool = False
    # text worker: the recognized text (before 正文化 / correction), edits
    # left for the user, and whether a correction was applied
    raw_text: str = ""
    suggestions: list[dict[str, Any]] = field(default_factory=list)
    corrected: bool = False
    # the engine's id of the speaker (what speaker corrections are sent with);
    # ``speaker`` is what the screen shows (compacted number or a name)
    engine_speaker: str | None = None
    # another language's model wrote it ("" = the main, Japanese); a change
    # of language starts a new turn (docs/MULTILINGUAL.md)
    language: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SpeakerTurnMerger:
    options: TurnOptions
    turns: list[MergedTurn] = field(default_factory=list)
    open_index: int | None = None

    def add(self, segment: TranscriptSegment) -> None:
        spk = segment.speaker
        part = {
            "start": segment.start,
            "end": segment.end,
            "text": segment.text,
            "speaker": spk,
            "speaker_status": segment.speaker_status,
            "speaker_confidence": segment.speaker_confidence,
            "speaker_name": segment.speaker_name,
            "speaker_enrolled": segment.speaker_enrolled,
            "speech_t0": segment.speech_t0,
            "speech_t1": segment.speech_t1,
            "raw_text": segment.raw_text if segment.raw_text is not None else segment.text,
            "suggestions": list(segment.suggestions),
            "choices": list(getattr(segment, "choices", None) or []),
            "corrected": bool(segment.corrected),
            "engine_speaker": segment.engine_speaker,
            "edited": bool(getattr(segment, "edited", False)),
            "language": str(getattr(segment, "language", "") or ""),
            "stage": str(getattr(segment, "stage", "") or ""),
            "asr_lag": getattr(segment, "asr_lag", None),
            "text_lag": getattr(segment, "text_lag", None),
        }
        same_speaker = bool(self.turns) and self.turns[-1].speaker == spk
        if spk is None and not self.options.merge_unknown:
            same_speaker = False
        gap_ok = bool(self.turns) and (
            self.options.max_gap_seconds <= 0
            or segment.start - self.turns[-1].end <= self.options.max_gap_seconds
        )
        limit = self.options.max_turn_seconds
        length_ok = bool(self.turns) and (
            limit <= 0 or (segment.end - self.turns[-1].start) <= limit
        )
        same_language = bool(self.turns) and self.turns[-1].language == part["language"]
        if same_speaker and gap_ok and length_ok and same_language:
            last = self.turns[-1]
            last.end = segment.end
            sep = " " if part["language"] else ""  # words of other languages are spaced
            last.text = (last.text + sep + segment.text).strip()
            last.raw_text = (last.raw_text + sep + part["raw_text"]).strip()
            last.suggestions.extend(part["suggestions"])
            last.corrected = last.corrected or part["corrected"]
            last.parts.append(part)
            _promote_turn_identity(last, segment)
            self.open_index = len(self.turns) - 1
            return
        self.turns.append(
            MergedTurn(
                start=segment.start,
                end=segment.end,
                text=segment.text,
                speaker=spk,
                parts=[part],
                speaker_status=segment.speaker_status,
                speaker_name=segment.speaker_name,
                speaker_enrolled=bool(segment.speaker_enrolled),
                raw_text=part["raw_text"],
                suggestions=list(part["suggestions"]),
                corrected=part["corrected"],
                engine_speaker=segment.engine_speaker,
                language=part["language"],
            )
        )
        self.open_index = len(self.turns) - 1

    def close(self) -> None:
        self.open_index = None


_STATUS_RANK = {
    "identified": 3,
    "unidentifiable": 2,
    "unknown": 1,
}


def _promote_turn_identity(
    turn: MergedTurn, segment: TranscriptSegment
) -> None:
    """Keep the strongest voiceprint label when merging parts."""
    if segment.speaker_enrolled:
        turn.speaker_enrolled = True
    if segment.speaker_name:
        turn.speaker_name = segment.speaker_name
    incoming = segment.speaker_status or (
        "identified" if segment.speaker_enrolled else None
    )
    if not incoming:
        return
    current = turn.speaker_status
    if _STATUS_RANK.get(incoming, 0) >= _STATUS_RANK.get(current or "", 0):
        turn.speaker_status = incoming


def merge_speaker_turns(
    segments: Sequence[TranscriptSegment],
    options: TurnOptions | None = None,
) -> list[MergedTurn]:
    merger = SpeakerTurnMerger(options or TurnOptions())
    for segment in segments:
        merger.add(segment)
    merger.close()
    return list(merger.turns)
