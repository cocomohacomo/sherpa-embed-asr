"""Speaker turn merging (anonymous spk; unbounded)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from .types import TranscriptSegment


@dataclass
class TurnOptions:
    max_gap_seconds: float = 3.0
    max_turn_seconds: float = 60.0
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
        }
        same_speaker = bool(self.turns) and self.turns[-1].speaker == spk
        if spk is None and not self.options.merge_unknown:
            same_speaker = False
        gap_ok = bool(self.turns) and (
            segment.start - self.turns[-1].end <= self.options.max_gap_seconds
        )
        limit = self.options.max_turn_seconds
        length_ok = bool(self.turns) and (
            limit <= 0 or (segment.end - self.turns[-1].start) <= limit
        )
        if same_speaker and gap_ok and length_ok:
            last = self.turns[-1]
            last.end = segment.end
            last.text = (last.text + segment.text).strip()
            last.parts.append(part)
            self.open_index = len(self.turns) - 1
            return
        self.turns.append(
            MergedTurn(
                start=segment.start,
                end=segment.end,
                text=segment.text,
                speaker=spk,
                parts=[part],
            )
        )
        self.open_index = len(self.turns) - 1

    def close(self) -> None:
        self.open_index = None


def merge_speaker_turns(
    segments: Sequence[TranscriptSegment],
    options: TurnOptions | None = None,
) -> list[MergedTurn]:
    merger = SpeakerTurnMerger(options or TurnOptions())
    for segment in segments:
        merger.add(segment)
    merger.close()
    return list(merger.turns)
