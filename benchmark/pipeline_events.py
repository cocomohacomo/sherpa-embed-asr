"""Engine events → the bench's transcript rows: a final as a TranscriptSegment,
its 正文 / correction applied by time, the lag stamps of each stage, and the
speakers' display labels through live relabels. Split out of
zipformer_pipeline.py (which re-exports these names).
"""

from __future__ import annotations

import os

from whisper_diarization_suite.types import TranscriptSegment, is_anonymous_speaker


def _speaker_from_event(ev: dict) -> str | None:
    raw = ev.get("speaker")
    if raw is None:
        raw = ev.get("spk_id")
    if raw is None or raw == "":
        return None
    return str(raw)


def _stage_sec(seconds: float) -> float:
    """Suite UI rounds stage seconds to 3 decimals; keep a visible floor."""
    value = float(seconds or 0.0)
    if value <= 0.0:
        return 0.0
    return max(value, 0.001)


def segment_from_final_event(ev: dict) -> TranscriptSegment:
    """Map SimulateStreamingAsr ``final`` dict → suite TranscriptSegment."""
    ranges_raw = ev.get("overlap_ranges") or ()
    ranges: tuple[tuple[float, float], ...] = tuple(
        (float(a), float(b)) for a, b in ranges_raw
    )
    t0 = float(ev.get("t0", 0))
    t1 = float(ev.get("t1", 0))
    speech_t0 = float(ev.get("speech_t0", t0) or t0)
    speech_t1 = float(ev.get("speech_t1", t1) or t1)
    engine_spk = _speaker_from_event(ev)
    conf = ev.get("speaker_confidence")
    return TranscriptSegment(
        start=t0,
        end=t1,
        text=str(ev.get("text") or ""),
        speaker=engine_spk,
        overlapped=bool(ev.get("overlapped", False) or ranges),
        overlap_ranges=ranges,
        speaker_status=ev.get("speaker_status"),
        speaker_confidence=(
            None if conf is None or conf == "" else float(conf)
        ),
        speaker_name=ev.get("speaker_name"),
        speaker_enrolled=bool(ev.get("speaker_enrolled", False)),
        speech_t0=speech_t0,
        speech_t1=speech_t1,
        engine_speaker=engine_spk,
        emitted_speaker=engine_spk,
        unix_t0=None if ev.get("t0_unix") is None else float(ev["t0_unix"]),
        language=str(ev.get("language") or ""),
        lost_head_sec=float(ev.get("lost_head_sec") or 0.0),
    )


# Text processing on the C++ engine's text worker (docs/SEIBUNKA.md,
# docs/LIGHT_CORRECTION.md, docs/CER_TARGET.md). seibunka follows the library
# default (on), like the deletion guard; the others are opt-in. Env ASR_SEIBUNKA / ASR_CORRECTION /
# ASR_SESSION_TERMS / ASR_DELETION_GUARD (1/0) override the defaults.
# full spec by default, like the library (docs/LIGHT_CORRECTION.md)
def apply_text_event(ev: dict, by_unix: dict) -> bool:
    """A ``normalized`` / ``correction`` event onto its final's segment (matched
    by the final's unix start). True when a segment changed."""
    kind = ev.get("type")
    key = ev.get("t0_unix")
    seg = by_unix.get(None if key is None else round(float(key), 3))
    if seg is None:
        return False
    if kind == "correction":
        if ev.get("applied"):
            if seg.raw_text is None:
                seg.raw_text = seg.text
            seg.text = str(ev.get("text") or seg.text)
            seg.corrected = True
        elif not ev.get("options"):
            # only the ASR's own doubt, no alternative: nothing for the user to pick
            seg.doubt = str(ev.get("text") or "")
        else:
            seg.suggestions.append({"kind": "correction", "to": str(ev.get("text") or ""),
                                    "prob": float(ev.get("prob") or 0.0)})
        return True
    if kind == "normalized":
        if seg.raw_text is None:
            seg.raw_text = seg.text
        seg.text = str(ev.get("text") or "")
        edits = ev.get("edits") or {}
        # homophone choices still pending in this final (docs/HOMOPHONE.md); a
        # later event for the same final (the user's pick, the re-estimate) replaces them
        seg.choices = list(ev.get("choices") or edits.get("choices") or [])
        for e in edits.get("suggestions", []) or []:
            seg.suggestions.append({"kind": "seibunka", "from": e.get("from"), "to": e.get("to")})
        return True
    return False


# How long a final waits for its 正文 before the ASR text is shown instead
# (bench, final_postprocess=0). The 正文 comes 0.01 s after it (p90) today.
FINAL_HOLD_SEC = float(os.environ.get("ASR_BENCH_FINAL_HOLD", "0.5") or 0.5)


class FeedClock:
    """When the audio up to each stream second was handed to the engine
    (monotonic): the lag of a final = its arrival − when its speech end was fed."""

    def __init__(self) -> None:
        self._sec: list[float] = []
        self._wall: list[float] = []

    def clear(self) -> None:
        self._sec.clear()
        self._wall.clear()

    def fed(self, stream_sec: float, wall: float) -> None:
        if self._sec and stream_sec <= self._sec[-1]:
            return
        self._sec.append(stream_sec)
        self._wall.append(wall)

    def wall_at(self, stream_sec: float) -> float | None:
        """The wall time the audio at ``stream_sec`` was fed (None before any)."""
        import bisect

        i = bisect.bisect_left(self._sec, stream_sec)
        if i >= len(self._sec):
            return self._wall[-1] if self._wall else None
        return self._wall[i]


def stamp_final(seg: TranscriptSegment, ev: dict, clock: FeedClock, now: float, text_follows: bool) -> None:
    """The ASR stage of a final: its lag and whether a 正文 follows."""
    fed = clock.wall_at(float(ev.get("speech_t1", seg.end) or seg.end))
    seg.asr_lag = None if fed is None else round(max(0.0, now - fed), 3)
    seg.stage = "asr" if text_follows else ""


def stamp_text(ev: dict, by_unix: dict, arrived: dict, now: float) -> None:
    """The 正文 of a final came: its lag after the ASR text."""
    if ev.get("type") != "normalized":
        return
    key = ev.get("t0_unix")
    key = None if key is None else round(float(key), 3)
    seg = by_unix.get(key)
    if seg is None:
        return
    seg.stage = "text"
    t = arrived.pop(key, None)
    if t is not None and seg.text_lag is None:
        seg.text_lag = round(max(0.0, now - t), 3)


class _SpeakerNames:
    """Engine speaker id → display label.

    Anonymous ``spk_N`` are compacted in order of first appearance.
    Enrolled / user-named ids (Phase 20 voiceprints) are shown as typed.
    """

    def __init__(self) -> None:
        self._map: dict[str, str] = {}
        self._user: dict[str, str] = {}  # engine id -> name the user gave (rename)

    def set_user(self, names: dict[str, str]) -> None:
        """Names from the engine's relabel events (they list every named id)."""
        self._user = {str(k): str(v) for k, v in (names or {}).items() if v}

    def user_named(self, spk: str | None) -> bool:
        return spk is not None and spk in self._user

    def __call__(self, spk: str | None) -> str | None:
        if spk is None:
            return None
        if spk in self._user:
            return self._user[spk]
        if not is_anonymous_speaker(spk):
            self._map[spk] = spk
            return spk
        if spk not in self._map:
            n = sum(1 for v in self._map.values() if is_anonymous_speaker(v))
            self._map[spk] = f"spk_{n}"
        return self._map[spk]


def _apply_live_relabel(track: list, relabel: list[dict], names: "_SpeakerNames", by: str = "auto") -> bool:
    """Rewrite shown segments with a re-labeling (in place): each entry of
    ``track`` is (segment, engine id at emission, speech t0, speech t1).

    Relabel rows map the id a piece was EMITTED with to its id now, so the
    emitted id stays in the track (rewriting it made every later correction
    of the same line miss: a line could only be relabeled once)."""
    from sherpa_embed_asr.meeting_eval import apply_relabel

    changed = False
    for seg, raw, a, b in track:
        if raw is None:
            continue
        engine_new = apply_relabel(a, b, raw, relabel)
        new = names(engine_new)
        if engine_new != seg.engine_speaker:
            seg.engine_speaker = engine_new
            changed = True
        if new != seg.speaker:
            seg.speaker = new
            seg.speaker_rev += 1
            seg.speaker_by = by
            if names.user_named(engine_new):
                seg.speaker_name = new  # a name the user gave: not a voiceprint identification
            elif new and not is_anonymous_speaker(new):
                seg.speaker_name = new
                seg.speaker_enrolled = True
                seg.speaker_status = "identified"
            else:
                seg.speaker_name = None
            changed = True
    return changed


def _relabeled(finals: list[dict], segments: list[TranscriptSegment], relabel: list[dict]) -> list[TranscriptSegment]:
    """Apply the session's final re-labeling (``speaker_relabel`` final) to
    the file result: each final takes the corrected id of its speech span."""
    if not relabel:
        return segments
    from sherpa_embed_asr.meeting_eval import apply_relabel

    out = []
    for ev, seg in zip(finals, segments):
        spk = ev.get("spk_id") or ev.get("speaker")
        if spk:
            t0 = float(ev.get("speech_t0", seg.start))
            t1 = float(ev.get("speech_t1", seg.end))
            spk = apply_relabel(t0, t1, str(spk), relabel)
        from dataclasses import replace as _replace

        out.append(_replace(seg, speaker=spk or None, engine_speaker=spk or None))
    return out


