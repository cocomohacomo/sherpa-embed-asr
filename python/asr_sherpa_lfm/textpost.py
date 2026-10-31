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
from dataclasses import dataclass
from pathlib import Path

_END_PUNCT = "。．.！!？?、，,…"
_QUESTION_TAIL = re.compile(
    r"(ですか|ますか|でしょうか|ませんか|でしたか|ましたか|かな|かしら|のか|んですか|か)$"
)
_KATAKANA = re.compile(r"^[゠-ヿー]+$")
_ASCII = re.compile(r"^[A-Za-z0-9]+$")


class DictionaryFormatError(ValueError):
    """Term dictionary JSON is malformed (suite ``DictionaryFormatError``)."""


@dataclass
class TermDictionary:
    mapping: dict[str, str]

    @classmethod
    def load(cls, path: str | Path) -> "TermDictionary":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DictionaryFormatError(f"{path}: {exc}") from exc
        if not isinstance(data, list):
            raise DictionaryFormatError(f"{path}: top level must be a list")
        mapping: dict[str, str] = {}
        for i, entry in enumerate(data):
            if not isinstance(entry, dict) or not isinstance(entry.get("term"), str):
                raise DictionaryFormatError(f"{path}[{i}]: needs a string 'term'")
            aliases = entry.get("aliases", [])
            if not isinstance(aliases, list):
                raise DictionaryFormatError(f"{path}[{i}]: 'aliases' must be a list")
            for alias in aliases:
                if isinstance(alias, str) and alias and alias != entry["term"]:
                    mapping[alias] = entry["term"]
        return cls(mapping)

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

    def apply(self, text: str) -> str:
        if not text or self._regex is None:
            return text
        return self._regex.sub(lambda m: self.mapping[m.group(0)], text)


def punctuate_rule(text: str) -> str:
    """Append 。 / ？ to an unpunctuated utterance (idempotent)."""
    stripped = (text or "").rstrip()
    if not stripped or stripped[-1] in _END_PUNCT:
        return stripped
    return stripped + ("？" if _QUESTION_TAIL.search(stripped) else "。")
