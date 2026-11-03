"""LLM accuracy interface (schema ``sherpa-embed-asr.llm-context/1``).

The engine streams, next to each ``final`` event, everything an LLM could
use to improve the transcript (docs/LLM_INTERFACE.md). The interface is
**output only**: the consumer runs the LLM and decides what to do with its
result; nothing is fed back into the engine.

* ``llm_session`` — once per session: schema, language, ASR model and the
  term dictionary (term / reading / aliases / boost).
* ``llm_context`` — one per final, with the same ``id`` as the final:
  times, speaker, final and raw ASR text, per-token text / start time /
  log-probability, a confidence summary with low-confidence character
  ranges, an optional kana reading, the dictionary replacements that were
  made, and whether the final stops at a commit cut (sentence may go on).

Consumer-side helper (not used by the engine): :func:`check_correction`
tells whether an LLM proposal stays within a guard, so a consumer can keep
an LLM from inventing content silently:

* ``punctuation`` — only punctuation / spaces may change.
* ``terms`` — every changed span must become a dictionary term (no deletions,
  no other words).
* ``free`` — anything (marked so the host can show it as a suggestion).
"""

from __future__ import annotations

import difflib
from typing import Any, Callable, Optional, Sequence

SCHEMA = "sherpa-embed-asr.llm-context/1"
GUARDS = ("punctuation", "terms", "free")

ReadingProvider = Callable[[str], str]


def default_reading_provider() -> Optional[ReadingProvider]:
    """Kana reading via ``pykakasi`` when installed (optional extra), else None."""
    try:
        import pykakasi  # type: ignore
    except ImportError:
        return None
    kks = pykakasi.kakasi()

    def reading(text: str) -> str:
        return "".join(x["hira"] for x in kks.convert(text))

    return reading


def _strip(text: str) -> str:
    from .punct_model import _STRIP

    return "".join(c for c in text if c not in _STRIP and not c.isspace())


def token_rows(
    tokens: Optional[Sequence[tuple[str, float, Optional[float]]]], t0: float
) -> list[dict[str, Any]]:
    """[(token, start relative to the piece, logprob)] → JSON rows (absolute t)."""
    rows = []
    for tok, t, lp in tokens or ():
        rows.append({"text": tok, "t": round(t0 + float(t), 3), "logprob": None if lp is None else round(float(lp), 4)})
    return rows


def confidence_summary(
    raw_text: str,
    tokens: Optional[Sequence[tuple[str, float, Optional[float]]]],
    low_logprob: float,
) -> dict[str, Any]:
    """Mean / min token log-prob and the raw_text character ranges [a, b) of
    tokens below ``low_logprob`` (indices into raw_text, punctuation skipped
    when matching tokens to characters)."""
    lps = [float(lp) for _t, _s, lp in tokens or () if lp is not None]
    out: dict[str, Any] = {
        "mean_logprob": round(sum(lps) / len(lps), 4) if lps else None,
        "min_logprob": round(min(lps), 4) if lps else None,
        "low": [],
    }
    if not tokens or not lps:
        return out
    # Walk raw_text and tokens together (tokens are the decoder's units).
    pos = 0
    spans: list[list[int]] = []
    for tok, _s, lp in tokens:
        piece = tok.strip()
        if not piece:
            continue
        idx = raw_text.find(piece, pos)
        if idx < 0:
            continue
        end = idx + len(piece)
        if lp is not None and float(lp) < low_logprob:
            if spans and spans[-1][1] == idx:
                spans[-1][1] = end
            else:
                spans.append([idx, end])
        pos = end
    out["low"] = spans
    return out


def session_record(
    *,
    language: str,
    asr_model: str,
    dictionary: Any = None,
    sample_rate: int = 16000,
) -> dict[str, Any]:
    """``llm_session`` event (dictionary = TermDictionary or None)."""
    entries = []
    if dictionary is not None:
        for e in getattr(dictionary, "entries", []) or []:
            entries.append(
                {"term": e.term, "reading": e.reading or None, "aliases": list(e.aliases), "boost": e.boost}
            )
    return {
        "type": "llm_session",
        "schema": SCHEMA,
        "language": language,
        "asr_model": asr_model,
        "sample_rate": int(sample_rate),
        "dictionary": entries,
    }


def context_record(
    final_ev: dict,
    *,
    tokens: Optional[Sequence[tuple[str, float, Optional[float]]]],
    token_t0: float,
    dictionary_edits: Sequence[dict],
    cut_end: bool,
    low_logprob: float,
    reading: Optional[ReadingProvider],
    postprocess: dict,
) -> dict[str, Any]:
    """``llm_context`` event for one ``final`` event (same ``id``)."""
    raw = str(final_ev.get("raw_text") or "")
    rec: dict[str, Any] = {
        "type": "llm_context",
        "schema": SCHEMA,
        "id": final_ev["id"],
        "t0": final_ev["t0"],
        "t1": final_ev["t1"],
        "speech_t0": final_ev["speech_t0"],
        "speech_t1": final_ev["speech_t1"],
        "speaker": final_ev.get("speaker"),
        "overlapped": bool(final_ev.get("overlapped", False)),
        "backchannel": bool(final_ev.get("backchannel", False)),
        "text": final_ev["text"],
        "raw_text": raw,
        "cut_end": bool(cut_end),
        "tokens": token_rows(tokens, token_t0),
        "confidence": confidence_summary(raw, tokens, low_logprob),
        "reading": None,
        "dictionary_edits": [dict(e) for e in dictionary_edits],
        "postprocess": dict(postprocess),
    }
    if reading is not None and raw:
        try:
            rec["reading"] = reading(raw)
        except Exception:  # noqa: BLE001 — optional enrichment
            rec["reading"] = None
    return rec


def check_correction(current: str, proposal: str, kind: str, dictionary: Any = None) -> tuple[bool, str]:
    """Consumer-side guard of ``kind`` → (accepted, reason). The engine never
    calls this; it is offered to consumers that apply LLM proposals."""
    if kind not in GUARDS:
        return False, f"unknown kind {kind!r} (expected one of {', '.join(GUARDS)})"
    if not isinstance(proposal, str) or not proposal.strip():
        return False, "empty proposal"
    if proposal == current:
        return False, "unchanged"
    if kind == "free":
        return True, "free"
    if kind == "punctuation":
        if _strip(proposal) != _strip(current):
            return False, "punctuation guard: characters other than punctuation changed"
        return True, "punctuation only"
    terms = [t for t in (getattr(dictionary, "terms", []) or []) if t] if dictionary is not None else []
    if not terms:
        return False, "terms guard: no dictionary"
    # Every changed range of the proposal must lie inside one occurrence of
    # a dictionary term in the proposal (a deletion: at a position inside).
    occ: list[tuple[int, int]] = []
    for t in terms:
        start = proposal.find(t)
        while start >= 0:
            occ.append((start, start + len(t)))
            start = proposal.find(t, start + 1)
    sm = difflib.SequenceMatcher(a=current, b=proposal, autojunk=False)
    for op, a0, a1, b0, b1 in sm.get_opcodes():
        if op == "equal":
            continue
        if op == "delete":
            inside = any(s0 < b0 < e0 for s0, e0 in occ)
        else:
            inside = any(s0 <= b0 and b1 <= e0 for s0, e0 in occ)
        if not inside:
            what = current[a0:a1] if op == "delete" else proposal[b0:b1]
            return False, f"terms guard: change {what!r} is not inside a dictionary term"
    return True, "dictionary terms only"
