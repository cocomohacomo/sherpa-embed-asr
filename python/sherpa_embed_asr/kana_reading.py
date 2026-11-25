"""Kana readings from the product's own kana-kanji table (no external dictionary).

``models/seibunka/kana_kanji.tsv`` (reading → spellings with costs, from the
Mozc OSS dictionary; ``licenses/mozc_dictionary_oss.NOTICE.txt``) is inverted
to spelling → its cheapest reading, and a text is read by longest match.
Kana stays as it is (katakana becomes hiragana); characters the table does not
know are kept. The readings are reference information (llm_context ``reading``,
the CER error breakdown), not a morphological analysis: a host with MeCab /
UniDic can pass its own reader (``set_llm_reading_provider``).
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Optional

TABLE = Path("models") / "seibunka" / "kana_kanji.tsv"
_MAX = 12  # the longest spelling looked up

_LOCK = threading.Lock()
_CACHE: dict[str, "KanaReader"] = {}


def _hira(ch: str) -> str:
    o = ord(ch)
    return chr(o - 0x60) if 0x30A1 <= o <= 0x30F6 else ch


class KanaReader:
    def __init__(self, table: dict[str, str]) -> None:
        self._table = table
        self._longest = min(_MAX, max((len(k) for k in table), default=1))

    @classmethod
    def load(cls, path: Path | str) -> "KanaReader":
        best: dict[str, tuple[int, str]] = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                reading, _, rest = line.rstrip("\n").partition("\t")
                for item in rest.split(","):
                    surface, _, cost = item.rpartition(":")
                    if not surface or not cost.isdigit():
                        continue
                    c = int(cost)
                    old = best.get(surface)
                    if old is None or c < old[0]:
                        best[surface] = (c, reading)
        return cls({s: r for s, (_c, r) in best.items()})

    def __call__(self, text: str) -> str:
        out: list[str] = []
        i, n = 0, len(text)
        while i < n:
            for k in range(min(self._longest, n - i), 1, -1):  # longest spelling first
                r = self._table.get(text[i:i + k])
                if r is not None:
                    out.append(r)
                    i += k
                    break
            else:
                ch = text[i]
                r = self._table.get(ch)
                out.append(r if r is not None and not ("ぁ" <= ch <= "ヿ") else _hira(ch))
                i += 1
        return "".join(out)


def table_path(root: Optional[Path | str] = None) -> Optional[Path]:
    """The kana-kanji table of the install root (or ``root``), or None."""
    if root is None:
        from .install_root import discover_install_root

        root = discover_install_root()
    p = Path(root) / TABLE
    return p if p.is_file() else None


def default_reading_provider(root: Optional[Path | str] = None) -> Optional[Callable[[str], str]]:
    """The built-in reader (loaded once per table), or None without the table."""
    p = table_path(root)
    if p is None:
        return None
    key = str(p.resolve())
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = KanaReader.load(p)
        return _CACHE[key]
