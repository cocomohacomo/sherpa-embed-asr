"""Event / segment shapes mirrored from suite types + TurnEvent.

Product C ABI already emits partial/final/speaker/polished/metrics.
Python harness adds suite-compatible turn lifecycle events.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional


TurnKind = Literal["opened", "updated", "closed"]


@dataclass
class TranscriptSegment:
    """Finalized ASR(+speaker) segment — suite ``TranscriptSegment`` subset."""

    start: float
    end: float
    text: str
    speaker: Optional[str] = None
    overlapped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MergedTurn:
    """Merged speaker turn — suite ``MergedTurn`` subset."""

    start: float
    end: float
    text: str
    speaker: Optional[str] = None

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
        }


@dataclass
class TurnOptions:
    """Suite ``TurnOptions`` defaults (unbounded speakers; no fixed N)."""

    max_gap_seconds: float = 3.0
    max_turn_seconds: float = 60.0
    backchannel_seconds: float = 1.0
    merge_unknown: bool = True
    absorb_backchannel: bool = True


@dataclass
class SpeakerTurnMerger:
    """Incremental turn merger emitting TurnEvents."""

    options: TurnOptions = field(default_factory=TurnOptions)
    turns: list[MergedTurn] = field(default_factory=list)

    def add(self, segment: TranscriptSegment) -> list[TurnEvent]:
        """Append or extend a turn; return lifecycle events."""
        events: list[TurnEvent] = []
        spk = segment.speaker
        if (
            self.turns
            and self.turns[-1].speaker == spk
            and segment.start - self.turns[-1].end
            <= self.options.max_gap_seconds
            and (segment.end - self.turns[-1].start)
            <= self.options.max_turn_seconds
        ):
            last = self.turns[-1]
            last.end = segment.end
            last.text = (last.text + segment.text).strip()
            idx = len(self.turns) - 1
            events.append(
                TurnEvent(kind="updated", index=idx, turn=MergedTurn(**asdict(last)))
            )
            return events

        turn = MergedTurn(
            start=segment.start,
            end=segment.end,
            text=segment.text,
            speaker=spk,
        )
        self.turns.append(turn)
        idx = len(self.turns) - 1
        events.append(
            TurnEvent(kind="opened", index=idx, turn=MergedTurn(**asdict(turn)))
        )
        return events

    def close_open(self) -> list[TurnEvent]:
        """Emit closed for the last turn if any."""
        if not self.turns:
            return []
        idx = len(self.turns) - 1
        turn = self.turns[idx]
        return [
            TurnEvent(kind="closed", index=idx, turn=MergedTurn(**asdict(turn)))
        ]
