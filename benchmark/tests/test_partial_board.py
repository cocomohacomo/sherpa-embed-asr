"""Provisional lines: every utterance keeps its newest partial until the
final that covers it (partial_board.py)."""

from __future__ import annotations

from partial_board import PartialBoard


def _p(text, t0, t1, ch=0):
    return {"type": "partial", "text": text, "t0": t0, "t1": t1, "channel": ch}


def _f(raw, t0, t1, ch=0):
    return {"type": "final", "text": raw + "。", "raw_text": raw, "t0": t0, "t1": t1, "channel": ch}


def test_final_replaces_its_line() -> None:
    b = PartialBoard()
    b.on_partial(_p("こんにち", 1.0, 2.0))
    b.on_partial(_p("こんにちは", 1.0, 2.4))
    assert [x["text"] for x in b.lines()] == ["こんにちは"]
    b.on_final(_f("こんにちは", 0.9, 2.5))
    assert b.lines() == []


def test_empty_partial_keeps_what_is_shown() -> None:
    b = PartialBoard()
    b.on_partial(_p("おはよう", 1.0, 2.0))
    assert not b.on_partial(_p("", 3.0, 3.1))
    assert b.text() == "おはよう"


def test_split_final_keeps_the_rest_on_screen() -> None:
    # meet03: one partial line, the engine cut it into two finals
    b = PartialBoard()
    b.on_partial(_p("このプールは心地よい水の温度もちょうどいいし景色も最高だよ", 94.37, 102.0))
    b.on_final(_f("このプールは心地よい水の温度もちょうどいい", 94.2, 100.09))
    lines = b.lines()
    assert len(lines) == 1 and lines[0]["text"].startswith("し景色") and lines[0]["t0"] == 100.09
    b.on_final(_f("景色も最高だよ", 100.09, 102.15))
    assert b.lines() == []


def test_split_final_without_a_text_match_cuts_by_time() -> None:
    b = PartialBoard()
    b.on_partial(_p("あいうえおかきくけこ", 0.0, 10.0))
    b.on_final(_f("ABCDE", 0.0, 5.0))
    assert b.text() == "かきくけこ"


def test_a_final_of_another_channel_or_utterance_keeps_the_line() -> None:
    b = PartialBoard()
    b.on_partial(_p("一人目が話している", 1.0, 4.0, ch=0))
    b.on_partial(_p("二人目も話す", 2.0, 4.0, ch=1))
    b.on_final(_f("二人目も話す", 2.0, 4.1, ch=1))
    assert b.text() == "一人目が話している"
    b.on_final(_f("前の発話", 0.0, 0.8, ch=0))
    assert b.text() == "一人目が話している"


def test_newer_utterance_keeps_a_line_whose_final_is_coming() -> None:
    b = PartialBoard()
    b.on_partial(_p("前の発話", 1.0, 3.0))
    b.on_partial(_p("次", 3.5, 4.0))  # the final of the first one is still queued
    assert [x["text"] for x in b.lines()] == ["前の発話", "次"]
    b.on_final(_f("前の発話", 0.9, 3.1))
    assert [x["text"] for x in b.lines()] == ["次"]


def test_a_line_whose_final_was_dropped_goes_away() -> None:
    b = PartialBoard()
    b.on_partial(_p("ノイズ", 1.0, 1.5))  # its final is dropped (short, unsure)
    b.on_partial(_p("ずっと後の発話", 3.0, 8.0))
    assert [x["text"] for x in b.lines()] == ["ずっと後の発話"]


def test_restarted_utterance_replaces_the_older_line() -> None:
    b = PartialBoard()
    b.on_partial(_p("長い発話の前半と後半", 1.0, 9.0))
    b.on_final(_f("長い発話の前半", 0.9, 5.0))
    b.on_partial(_p("と後半です", 5.0, 9.5))  # the engine hears the rest again
    assert [x["text"] for x in b.lines()] == ["と後半です"]


def test_a_shorter_decode_of_the_same_words_keeps_the_longer_line() -> None:
    b = PartialBoard()
    b.on_partial(_p("何この鬼畜が", 102.66, 104.8))
    b.on_partial(_p("何", 102.66, 105.4))
    assert b.text() == "何この鬼畜が"
    b.on_partial(_p("何この鬼畜があなたのような", 102.66, 106.4))
    assert b.text() == "何この鬼畜があなたのような"
    b.on_partial(_p("なにこの", 102.66, 106.8))  # a different reading: shown as it is
    assert b.text() == "なにこの"
