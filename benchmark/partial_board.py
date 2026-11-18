"""The text still being heard, per utterance, until its final replaces it.

The bench shows partials as provisional lines at the newest end of the
transcript; each final overwrites the line(s) it covers. One slot for "the"
partial lost text on screen:

* any final cleared it, also a final of another channel or of an earlier
  utterance (input_mode=separate: two people talking at once);
* an utterance the engine cut into two finals (sentence / turn commits) lost
  its second half from the screen when the first final came, until the
  second one did.

Here every utterance (channel, start) keeps its newest non-empty partial.
A later partial that only shortens a line (the decoder dropped the last
words of the open buffer) keeps the longer text. A final removes what it covers: the whole line when it reaches the line's
end, else only the part of the text it matched (the rest stays, from the
final's end). A newer utterance's partial on the same channel retires an older
line of that channel when it starts inside it (the engine cut the utterance
and hears the rest again) or when the older line's final is long overdue
(dropped as noise or an empty decode) — it would otherwise stay for good.
The run's end clears the board (every final has come by then).
"""

from __future__ import annotations

import difflib
import threading
from typing import Any

# a final that ends within this of a line's end covers all of it
_END_SLACK_SEC = 0.35
# an older line whose final has not come while the newer utterance went on
# this long (stream seconds) had its final dropped
_STALE_SEC = 6.0


def _plain(text: str) -> str:
    return "".join(ch for ch in text if not ch.isspace() and ch not in "、。，．,.!?！？⁉‼「」『』…・")


def _covered_prefix(partial: str, final: str) -> int:
    """How many characters at the start of ``partial`` the final's text
    accounts for (0 when they do not match)."""
    if not partial or not final:
        return 0
    sm = difflib.SequenceMatcher(None, partial, final, autojunk=False)
    end = 0
    matched = 0
    for a, b, n in sm.get_matching_blocks():
        if n == 0:
            continue
        matched += n
        end = a + n
    # the final must be (mostly) found in the partial's head
    if matched < 0.5 * len(_plain(final)):
        return 0
    return end


class PartialBoard:
    """Thread-safe set of provisional lines (one per open utterance)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lines: dict[tuple[int, float], dict[str, Any]] = {}

    def clear(self) -> None:
        with self._lock:
            self._lines.clear()

    def on_partial(self, ev: dict) -> bool:
        """Record a partial event; True when the shown lines changed."""
        text = str(ev.get("text") or "")
        if not text.strip():
            return False  # an empty decode at an utterance's start: keep what is shown
        ch = int(ev.get("channel") or 0)
        t0 = float(ev.get("t0") or 0.0)
        t1 = float(ev.get("t1") or t0)
        key = (ch, round(t0, 2))
        with self._lock:
            for k in [k for k in self._lines if k[0] == ch and k[1] < key[1] - 1e-6]:
                old = self._lines[k]
                # the new utterance starts inside the old line (the engine cut
                # it and hears the rest again), or the old line's final is long
                # overdue (dropped as noise / empty): the old line goes
                if t0 < old["t1"] - _END_SLACK_SEC or t1 - old["t1"] > _STALE_SEC:
                    del self._lines[k]
            line = {"text": text, "t0": t0, "t1": t1, "channel": ch}
            if ev.get("language"):
                line["language"] = str(ev["language"])
            if ev.get("speaker"):
                line["speaker"] = str(ev["speaker"])
            old = self._lines.get(key)
            if old is not None:
                op, np_ = _plain(old["text"]), _plain(text)
                if len(np_) < len(op) and op.startswith(np_):
                    # a later decode of the same utterance lost its tail (the
                    # decoder drops the last words of an open buffer): what
                    # was shown stays until a partial says more or the final
                    # comes — no text flickers away
                    line["text"] = old["text"]
            self._lines[key] = line
            return old is None or old.get("text") != line["text"]

    def on_final(self, ev: dict) -> bool:
        """Remove what a final covers; True when the shown lines changed."""
        ch = int(ev.get("channel") or 0)
        f0 = float(ev.get("t0") or 0.0)
        f1 = float(ev.get("t1") or f0)
        raw = str(ev.get("raw_text") or ev.get("text") or "")
        changed = False
        with self._lock:
            for key in list(self._lines):
                line = self._lines[key]
                if key[0] != ch or line["t0"] >= f1 or line["t1"] <= f0 - _END_SLACK_SEC:
                    continue  # another channel, or a line the final does not reach
                changed = True
                if f1 >= line["t1"] - _END_SLACK_SEC:
                    del self._lines[key]
                    continue
                # the final ends inside the line: keep the part it did not say
                cut = _covered_prefix(line["text"], raw)
                if cut <= 0:
                    span = max(1e-3, line["t1"] - line["t0"])
                    cut = int(len(line["text"]) * min(1.0, max(0.0, (f1 - line["t0"]) / span)))
                rest = line["text"][cut:]
                if not _plain(rest):
                    del self._lines[key]
                    continue
                line["text"] = rest
                line["t0"] = f1
        return changed

    def lines(self) -> list[dict[str, Any]]:
        """The provisional lines, oldest first."""
        with self._lock:
            return [dict(v) for _, v in sorted(self._lines.items(), key=lambda kv: (kv[1]["t0"], kv[0][0]))]

    def text(self) -> str:
        return "".join(line["text"] for line in self.lines())
