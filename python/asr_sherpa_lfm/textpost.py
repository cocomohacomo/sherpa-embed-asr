"""Dependency-free text post-processing for finals (suite parity).

* :class:`TermDictionary` — suite JSON format
  (``[{"term": "句読点", "reading": "...", "aliases": ["くとうてん"]}]``);
  aliases are replaced in **one** regex pass (no chaining), longest first,
  and ASCII / katakana aliases never match inside a longer word of the
  same script (suite B24 rule).
* :func:`punctuate_rule` — Zipformer emits no punctuation; append 「。」 or
  「？」 at the utterance end. CER normalisation strips punctuation, so
  this never changes CER. No MeCab / CRF dependency.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

_END_PUNCT = "。．.！!？?、，,…"
_QUESTION_TAIL = re.compile(
    r"(ですか|ますか|でしょうか|ませんか|でしたか|ましたか|かな|かしら|のか|んですか|か)$"
)
_KATAKANA = re.compile(r"^[゠-ヿー]+$")
_ASCII = re.compile(r"^[A-Za-z0-9]+$")


class DictionaryFormatError(ValueError):
    """Term dictionary JSON is malformed (suite ``DictionaryFormatError``)."""


def to_katakana(text: str) -> str:
    """Hiragana → katakana (other characters unchanged)."""
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in text)


def edit_distance(a: str, b: str, limit: int) -> int:
    """Levenshtein distance, early exit at ``limit + 1``."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        best = i
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            best = min(best, cur[j])
        if best > limit:
            return limit + 1
        prev = cur
    return prev[-1]


_KATAKANA_RUN = re.compile(r"[ァ-ヺー]+")
# Fuzzy keys shorter than this match too many ordinary words.
FUZZY_MIN_LEN = 4


def fuzzy_limit(n: int) -> int:
    """Allowed edits for a key of n katakana: 1 (4–7), 2 (8+)."""
    return 1 if n < 8 else 2


@dataclass
class TermDictionary:
    """Suite-format term dictionary (Phase 13) + Phase 16 term biasing.

    * ``mapping``: alias → term, one regex pass (suite parity).
    * ``terms``: surface forms fed to the recognizer as hotwords
      (contextual biasing; modified_beam_search).
    * ``fuzzy``: katakana key → term. A whole katakana run of the output
      within :func:`fuzzy_limit` edits of exactly one key is replaced
      (``クバネテス`` → ``クバネティス``). Keys come from katakana terms and
      from ``reading`` (hiragana or katakana); keys shorter than
      ``FUZZY_MIN_LEN`` are not fuzzy-matched.
    """

    mapping: dict[str, str]
    terms: list[str] = field(default_factory=list)
    fuzzy: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "TermDictionary":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DictionaryFormatError(f"{path}: {exc}") from exc
        if not isinstance(data, list):
            raise DictionaryFormatError(f"{path}: top level must be a list")
        mapping: dict[str, str] = {}
        terms: list[str] = []
        fuzzy: dict[str, str] = {}
        for i, entry in enumerate(data):
            if not isinstance(entry, dict) or not isinstance(entry.get("term"), str):
                raise DictionaryFormatError(f"{path}[{i}]: needs a string 'term'")
            term = entry["term"].strip()
            aliases = entry.get("aliases", [])
            if not isinstance(aliases, list):
                raise DictionaryFormatError(f"{path}[{i}]: 'aliases' must be a list")
            reading = entry.get("reading", "")
            if reading is not None and not isinstance(reading, str):
                raise DictionaryFormatError(f"{path}[{i}]: 'reading' must be a string")
            if not term:
                continue
            if term not in terms:
                terms.append(term)
            for alias in aliases:
                if isinstance(alias, str) and alias and alias != term:
                    mapping[alias] = term
            for key in (term, to_katakana(reading or "")):
                if len(key) >= FUZZY_MIN_LEN and _KATAKANA.match(key):
                    fuzzy.setdefault(key, term)
        return cls(mapping, terms, fuzzy)

    def __post_init__(self) -> None:
        parts = []
        for alias in sorted(self.mapping, key=len, reverse=True):
            esc = re.escape(alias)
            if _ASCII.match(alias):
                esc = rf"(?<![A-Za-z0-9]){esc}(?![A-Za-z0-9])"
            elif _KATAKANA.match(alias):
                esc = rf"(?<![゠-ヿー]){esc}(?![゠-ヿー])"
            parts.append(esc)
        self._regex = re.compile("|".join(parts)) if parts else None
        self._targets = set(self.mapping.values()) | set(self.terms)

    def _fuzzy_run(self, run: str) -> str:
        if run in self._targets or len(run) < FUZZY_MIN_LEN:
            return run
        best, best_d, tie = None, 99, False
        for key, term in self.fuzzy.items():
            lim = fuzzy_limit(len(key))
            d = edit_distance(run, key, lim)
            if d > lim:
                continue
            if d < best_d:
                best, best_d, tie = term, d, False
            elif d == best_d and term != best:
                tie = True
        if best is None or tie:
            return run
        return best

    def apply(self, text: str) -> str:
        if not text:
            return text
        if self._regex is not None:
            text = self._regex.sub(lambda m: self.mapping[m.group(0)], text)
        if self.fuzzy:
            text = _KATAKANA_RUN.sub(lambda m: self._fuzzy_run(m.group(0)), text)
        return text


def punctuate_rule(text: str) -> str:
    """Append 。 / ？ to an unpunctuated utterance (idempotent)."""
    stripped = (text or "").rstrip()
    if not stripped or stripped[-1] in _END_PUNCT:
        return stripped
    return stripped + ("？" if _QUESTION_TAIL.search(stripped) else "。")
