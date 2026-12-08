"""A final whose start the engine no longer held is marked on its segment,
kept through save / load, and shown on the page."""
from __future__ import annotations

from pathlib import Path

from pipeline_events import segment_from_final_event
from whisper_diarization_suite.types import TranscriptSegment


def test_lost_head_reaches_the_segment_and_survives_a_round_trip() -> None:
    ev = {"type": "final", "text": "した", "t0": 1.0, "t1": 2.0, "lost_head_sec": 0.75}
    seg = segment_from_final_event(ev)
    assert seg.lost_head_sec == 0.75
    assert TranscriptSegment.from_dict(seg.to_dict()).lost_head_sec == 0.75
    whole = segment_from_final_event({"type": "final", "text": "はい", "t0": 0.0, "t1": 1.0})
    assert whole.lost_head_sec == 0.0


def test_page_marks_a_lost_head() -> None:
    js = (Path(__file__).resolve().parents[1] / "whisper_diarization_suite" / "benchmark" / "page_assets"
          / "page.js").read_text(encoding="utf-8")
    assert "function lostBadge" in js and js.count("lostBadge(") >= 3
