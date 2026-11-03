"""Event / segment shapes mirrored from suite types + TurnEvent.

Product C ABI already emits partial/final/speaker/polished/metrics.
Python harness adds suite-compatible turn lifecycle events.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional

from .config_schema import default as _default


TurnKind = Literal["opened", "updated", "closed"]


@dataclass
class TranscriptSegment:
    """Finalized ASR(+speaker) segment — suite ``TranscriptSegment`` subset."""

    start: float
    end: float
    text: str
    speaker: Optional[str] = None
    overlapped: bool = False
    backchannel: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MergedTurn:
    """Merged speaker turn — suite ``MergedTurn`` subset."""

    start: float
    end: float
    text: str
    speaker: Optional[str] = None
    overlapped: bool = False
    backchannel: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TurnEvent:
    """Suite ``TurnEvent``: opened / updated / closed."""

    kind: TurnKind
    index: int
    turn: MergedTurn

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "turn",
            "kind": self.kind,
            "index": self.index,
            "turn": self.turn.to_dict(),
            "spk_id": self.turn.speaker,
            "t0": self.turn.start,
            "t1": self.turn.end,
            "text": self.turn.text,
            "backchannel": self.turn.backchannel,
        }


@dataclass
class TurnOptions:
    """Suite ``TurnOptions`` names; product defaults differ on purpose.

    ``absorb_backchannel`` is **on** here (suite default off): a listener's
    short aizuchi becomes its own closed turn and does *not* close the
    speaker's open turn, so 「…ですが」「はい」「…という話です」 stays one turn.
    """

    max_gap_seconds: float = _default("turn_max_gap_seconds")
    max_turn_seconds: float = _default("turn_max_turn_seconds")
    backchannel_seconds: float = _default("turn_backchannel_seconds")
    merge_unknown: bool = True
    absorb_backchannel: bool = _default("turn_absorb_backchannel")


def _join_text(left: str, right: str) -> str:
    """Suite rule: no space in Japanese; one space between ASCII alnum."""
    left, right = left.strip(), right.strip()
    if not left or not right:
        return left or right
    if left[-1].isascii() and left[-1].isalnum() and right[0].isascii() and right[0].isalnum():
        return f"{left} {right}"
    return left + right


@dataclass
class SpeakerTurnMerger:
    """Incremental turn merger emitting suite-compatible TurnEvents."""

    options: TurnOptions = field(default_factory=TurnOptions)
    turns: list[MergedTurn] = field(default_factory=list)
    open_index: Optional[int] = None

    def _snapshot(self, kind: TurnKind, idx: int) -> TurnEvent:
        return TurnEvent(kind=kind, index=idx, turn=MergedTurn(**asdict(self.turns[idx])))

    def _is_aizuchi(self, seg: TranscriptSegment, open_turn: MergedTurn) -> bool:
        opt = self.options
        if not opt.absorb_backchannel or seg.speaker == open_turn.speaker:
            return False
        short = (seg.end - seg.start) <= opt.backchannel_seconds
        if not (seg.backchannel or short):
            return False
        return seg.start - open_turn.end <= opt.max_gap_seconds

    def _joinable(self, seg: TranscriptSegment, turn: MergedTurn) -> bool:
        opt = self.options
        same = seg.speaker == turn.speaker and (
            seg.speaker is not None or opt.merge_unknown
        )
        if not same or seg.start - turn.end > opt.max_gap_seconds:
            return False
        return opt.max_turn_seconds <= 0 or (
            max(seg.end, turn.end) - turn.start
        ) <= opt.max_turn_seconds

    def add(self, segment: TranscriptSegment) -> list[TurnEvent]:
        """Append or extend a turn; return lifecycle events."""
        events: list[TurnEvent] = []
        open_turn = (
            self.turns[self.open_index] if self.open_index is not None else None
        )
        if open_turn is not None and self._is_aizuchi(segment, open_turn):
            # Aizuchi: own (closed) turn; the speaker's turn stays open.
            self.turns.append(
                MergedTurn(
                    start=segment.start,
                    end=segment.end,
                    text=segment.text.strip(),
                    speaker=segment.speaker,
                    overlapped=segment.overlapped,
                    backchannel=True,
                )
            )
            idx = len(self.turns) - 1
            return [self._snapshot("opened", idx), self._snapshot("closed", idx)]

        if open_turn is not None and self._joinable(segment, open_turn):
            open_turn.end = max(open_turn.end, segment.end)
            open_turn.text = _join_text(open_turn.text, segment.text)
            open_turn.overlapped = open_turn.overlapped or segment.overlapped
            open_turn.backchannel = False
            assert self.open_index is not None
            return [self._snapshot("updated", self.open_index)]

        if self.open_index is not None:
            events.append(self._snapshot("closed", self.open_index))
        self.turns.append(
            MergedTurn(
                start=segment.start,
                end=segment.end,
                text=segment.text.strip(),
                speaker=segment.speaker,
                overlapped=segment.overlapped,
                backchannel=segment.backchannel,
            )
        )
        self.open_index = len(self.turns) - 1
        events.append(self._snapshot("opened", self.open_index))
        return events

    def close_open(self) -> list[TurnEvent]:
        """Emit closed for the open turn if any."""
        if self.open_index is None:
            return []
        idx = self.open_index
        self.open_index = None
        return [self._snapshot("closed", idx)]


def merge_speaker_turns(
    segments: list[TranscriptSegment],
    options: Optional[TurnOptions] = None,
) -> list[MergedTurn]:
    """Batch merge (same result as streaming ``SpeakerTurnMerger``)."""
    merger = SpeakerTurnMerger(options or TurnOptions())
    for seg in sorted(segments, key=lambda s: (s.start, s.end)):
        merger.add(seg)
    merger.close_open()
    return merger.turns
