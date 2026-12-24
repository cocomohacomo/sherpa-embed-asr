"""Transcript store + export (Phase 19): JSON / SRT / WebVTT / text.

Collects ``final`` events and the latest ``speaker_relabel`` event of a
session; exports with the *corrected* speaker of every segment (the relabel
segment that overlaps it most and was emitted with the same live id).
Character timestamps (``chars`` of each final, absolute seconds) are kept
in the JSON export.

The byte layout is shared with the native ``asr_engine_export`` (C ABI):
times with 3 decimals, subtitle milliseconds = floor(t * 1000 + 0.5), one
JSON segment per line, minimal JSON escaping (UTF-8 kept).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

FORMATS = ("json", "srt", "vtt", "txt")


def _esc(s: str) -> str:
    out = []
    for ch in s:
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _ms(t: float) -> int:
    return int(math.floor(max(0.0, t) * 1000.0 + 0.5))


def _clock(t: float, sep: str) -> str:
    ms = _ms(t)
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _hms(t: float) -> str:
    s = int(math.floor(max(0.0, t)))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _cue_text(s: str, vtt: bool) -> str:
    """A cue's text: one line (an empty line would end the cue); WebVTT: & < > as entities."""
    s = re.sub(r"( ?)[\r\n]+", " ", s)
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;") if vtt else s


@dataclass
class TranscriptSegmentRecord:
    start: float
    end: float
    text: str
    speaker_live: str = ""
    chars: list = field(default_factory=list)  # [(char, abs time)]
    overlapped: bool = False
    backchannel: bool = False
    normalized: Optional[str] = None
    t0_unix: Optional[float] = None  # the final's wall-clock span: later text events carry only that
    t1_unix: Optional[float] = None


@dataclass
class TranscriptStore:
    """Session transcript; feed it every engine event (``add_event``)."""

    segments: list[TranscriptSegmentRecord] = field(default_factory=list)
    relabel: list[dict[str, Any]] = field(default_factory=list)

    def clear(self) -> None:
        self.segments.clear()
        self.relabel = []

    @staticmethod
    def _shown(seg: TranscriptSegmentRecord) -> str:
        return seg.text if seg.normalized is None else seg.normalized

    def add_event(self, ev: dict) -> None:
        t = ev.get("type")
        if t == "final":
            text = (ev.get("text") or "").strip()
            if not text:
                return
            self.segments.append(
                TranscriptSegmentRecord(
                    start=float(ev.get("speech_t0", ev.get("t0", 0.0))),
                    end=float(ev.get("speech_t1", ev.get("t1", 0.0))),
                    text=text,
                    speaker_live=ev.get("spk_id") or "",
                    chars=[(c["c"], float(c["t"])) for c in ev.get("chars") or []],
                    overlapped=bool(ev.get("overlapped")),
                    backchannel=bool(ev.get("backchannel")),
                    t0_unix=ev.get("t0_unix"),
                    t1_unix=ev.get("t1_unix"),
                )
            )
        elif t in ("normalized", "correction"):
            # Normalization/correction events arrive after the final event.
            # Replace the matching segment text while retaining its original
            # timing, speaker assignment and character timestamps.
            if t == "correction" and not ev.get("applied"):
                return
            text = (ev.get("text") or "").strip()
            if not text and t != "normalized":
                return
            best = self._find(ev)
            if best is not None:
                if t == "normalized":
                    best.normalized = text
                else:
                    best.text = text
        elif t == "speaker_relabel":
            self.relabel = list(ev.get("segments") or [])

    def _find(self, ev: dict) -> Optional[TranscriptSegmentRecord]:
        """The final a text event is about: the largest overlap, epoch seconds
        against epoch seconds when both sides have them (the native engine's
        events carry ``t0_unix`` only), else on the session axis."""
        unix = "speech_t0" not in ev and "t0_unix" in ev
        t0 = float(ev.get("speech_t0", ev.get("t0_unix", ev.get("t0", 0.0))))
        t1 = float(ev.get("speech_t1", ev.get("t1_unix", ev.get("t1", 0.0))))
        best, best_overlap = None, 0.0
        for seg in self.segments:
            start, end = seg.start, seg.end
            if unix and seg.t0_unix is not None and seg.t1_unix is not None:
                start, end = float(seg.t0_unix), float(seg.t1_unix)
            overlap = min(end, t1) - max(start, t0)
            if overlap > best_overlap:
                best, best_overlap = seg, overlap
        return best

    # -- speakers ---------------------------------------------------------
    def speaker_of(self, seg: TranscriptSegmentRecord) -> str:
        """Corrected id: relabel segment with the same live id, max overlap."""
        best, best_ov = seg.speaker_live, 0.0
        for x in self.relabel:
            if x["from"] != seg.speaker_live:
                continue
            ov = min(seg.end, float(x["t1"])) - max(seg.start, float(x["t0"]))
            if ov > best_ov:
                best, best_ov = x["to"], ov
        return best

    def speakers(self) -> list[str]:
        out: list[str] = []
        for s in self.segments:
            spk = self.speaker_of(s)
            if spk and spk not in out:
                out.append(spk)
        return out

    # -- export -----------------------------------------------------------
    def to_json(self) -> str:
        lines = []
        for s in self.segments:
            chars = ",".join(f'{{"c":{_esc(c)},"t":{t:.3f}}}' for c, t in s.chars)
            lines.append(
                f'{{"start":{s.start:.3f},"end":{s.end:.3f},"speaker":{_esc(self.speaker_of(s))},'
                f'"speaker_live":{_esc(s.speaker_live)},"text":{_esc(s.text)},'
                + (f'"normalized":{_esc(s.normalized)},' if s.normalized is not None else "")
                + f'"overlapped":{"true" if s.overlapped else "false"},'
                f'"backchannel":{"true" if s.backchannel else "false"},"chars":[{chars}]}}'
            )
        spk = ",".join(_esc(x) for x in self.speakers())
        return '{"version":1,"speakers":[' + spk + '],"segments":[\n' + ",\n".join(lines) + "\n]}\n"

    def _cues(self, sep: str, voice: bool) -> str:
        out = []
        cue = 0
        for s in self.segments:
            if not self._shown(s):
                continue
            cue += 1
            text = _cue_text(self._shown(s), voice)
            spk = _cue_text(self.speaker_of(s), voice)
            if voice:
                body = f"<v {spk}>{text}" if spk else text
                out.append(f"{_clock(s.start, sep)} --> {_clock(s.end, sep)}\n{body}\n\n")
            else:
                body = f"[{spk}] {text}" if spk else text
                out.append(f"{cue}\n{_clock(s.start, sep)} --> {_clock(s.end, sep)}\n{body}\n\n")
        return "".join(out)

    def to_srt(self) -> str:
        return self._cues(",", voice=False)

    def to_vtt(self) -> str:
        return "WEBVTT\n\n" + self._cues(".", voice=True)

    def to_text(self) -> str:
        """One paragraph per run of the same (corrected) speaker."""
        out = []
        cur_spk: Optional[str] = None
        start = 0.0
        buf: list[str] = []
        for s in self.segments:
            text = self._shown(s)
            if not text:
                continue
            spk = self.speaker_of(s)
            if buf and spk == cur_spk:
                buf.append(text)
                continue
            if buf:
                out.append(self._para(start, cur_spk or "", buf))
            cur_spk, start, buf = spk, s.start, [text]
        if buf:
            out.append(self._para(start, cur_spk or "", buf))
        return "".join(out)

    @staticmethod
    def _para(start: float, spk: str, texts: list[str]) -> str:
        body = "".join(texts)
        return f"[{_hms(start)}] {spk}: {body}\n" if spk else f"[{_hms(start)}] {body}\n"

    def export(self, fmt: str) -> str:
        fmt = fmt.lower()
        if fmt == "json":
            return self.to_json()
        if fmt == "srt":
            return self.to_srt()
        if fmt == "vtt":
            return self.to_vtt()
        if fmt in ("txt", "text"):
            return self.to_text()
        raise ValueError(f"unknown transcript format {fmt!r} (json / srt / vtt / txt)")

    def save(self, path: str | Path, fmt: Optional[str] = None) -> Path:
        p = Path(path)
        p.write_text(self.export(fmt or p.suffix.lstrip(".") or "txt"), encoding="utf-8")
        return p
