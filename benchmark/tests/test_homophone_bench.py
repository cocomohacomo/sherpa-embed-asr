"""Homophone choices in the bench (docs/HOMOPHONE.md): the "normalized" event's
choices reach the shown segment, a pick goes to the engine and every final
the engine changed is applied to the segments on screen; the page has the
controls and the one-screen layout."""

from __future__ import annotations

import threading
from types import SimpleNamespace

from whisper_diarization_suite.benchmark.page import PAGE
from whisper_diarization_suite.types import TranscriptSegment
from zipformer_pipeline import ZipformerRealtimePipeline, apply_text_event

CHOICE = {"id": 7, "final": 1, "at": 5, "len": 2, "reading": "うちわ", "current": "内輪",
          "options": [{"text": "内輪", "p": 0.7}, {"text": "団扇", "p": 0.3}]}


def _seg(text: str, unix: float) -> TranscriptSegment:
    return TranscriptSegment(start=0.0, end=1.0, text=text, unix_t0=unix)


def test_normalized_event_carries_choices() -> None:
    seg = _seg("あおぐね、うちわで。", 100.0)
    ev = {"type": "normalized", "t0_unix": 100.0, "text": "あおぐね、内輪で。", "edits": {}, "choices": [CHOICE]}
    assert apply_text_event(ev, {100.0: seg})
    assert seg.text == "あおぐね、内輪で。" and seg.raw_text == "あおぐね、うちわで。"
    assert seg.choices == [CHOICE]
    assert seg.to_dict()["choices"] == [CHOICE]
    # a later event for the same final (the pick) replaces them
    apply_text_event({"type": "normalized", "t0_unix": 100.0, "text": "あおぐね、団扇で。", "edits": {"by": "user"}}, {100.0: seg})
    assert seg.text == "あおぐね、団扇で。" and seg.choices == []


class _Engine:
    """The engine's side of a pick: one event for the picked final, one decided by the re-estimate."""

    def __init__(self) -> None:
        self.on_event = None
        self.calls: list = []

    def choose_homophone(self, choice_id: int, text: str) -> int:
        self.calls.append((choice_id, text))
        self.on_event({"type": "normalized", "t0_unix": 100.0, "text": "あおぐね、団扇で。", "edits": {"by": "user"}, "choices": []})
        self.on_event({"type": "normalized", "t0_unix": 200.0, "text": "団扇を配った。", "edits": {"by": "auto"}, "choices": []})
        return 2


def test_pick_updates_every_shown_segment() -> None:
    a, b = _seg("あおぐね、内輪で。", 100.0), _seg("内輪を配った。", 200.0)
    a.choices = [dict(CHOICE)]
    b.choices = [dict(CHOICE, id=8, at=0)]
    other: list = []
    eng = _Engine()
    eng.on_event = other.append  # the running session's handler keeps receiving events
    fake = SimpleNamespace(streaming_engine=eng, _live_lock=threading.Lock(), _live_track=[(a, "spk_0", 0, 0)],
                           _file_track=[], _last_file={"raw": [b]}, relabel_rev=0)
    fake._feedback_engine = lambda method: ZipformerRealtimePipeline._feedback_engine(fake, method)
    r = ZipformerRealtimePipeline.choose_homophone(fake, 7, "団扇")
    assert r == {"ok": True, "changed": 2, "auto": 1}
    assert eng.calls == [(7, "団扇")]
    assert a.text == "あおぐね、団扇で。" and a.choices == []
    assert b.text == "団扇を配った。" and b.choices == []
    assert len(other) == 2 and eng.on_event == other.append  # handler restored
    assert fake.relabel_rev == 1


def test_page_has_the_controls() -> None:
    assert "/api/homophone/choose" in PAGE
    assert "homo-opt" in PAGE and "other" in PAGE
    for target in ("file", "live"):
        assert f'<section id="tab-{target}" class="tab fit">' in PAGE
        assert f'class="side-tabs" data-target="{target}"' in PAGE
    for side in ("settings", "terms", "view", "speaker"):
        assert PAGE.count(f'data-side-panel="{side}"') == 2
    # scroll: the transcript box is the only scroller of the left pane; no forced jump on a partial
    assert "overflow-anchor: none" in PAGE
    assert "box.scrollTop = box.scrollHeight;\n  }" not in PAGE
