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
from typing import Optional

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
class TermEntry:
    """One dictionary row (any input format)."""

    term: str
    reading: str = ""
    aliases: list[str] = field(default_factory=list)
    boost: Optional[float] = None  # per-term hotword score (None = by length)


_CSV_HEADER = {
    "term": "term", "用語": "term", "語": "term", "word": "term", "表記": "term",
    "reading": "reading", "読み": "reading", "よみ": "reading", "yomi": "reading",
    "aliases": "aliases", "alias": "aliases", "別名": "aliases", "誤記": "aliases",
    "boost": "boost", "weight": "boost", "score": "boost", "重み": "boost",
}
_ALIAS_SPLIT = re.compile(r"[|｜;；]")


def _entry_from_obj(obj: object, where: str) -> Optional[TermEntry]:
    if isinstance(obj, str):
        return TermEntry(obj.strip()) if obj.strip() else None
    if not isinstance(obj, dict) or not isinstance(obj.get("term"), str):
        raise DictionaryFormatError(f"{where}: needs a string 'term'")
    aliases = obj.get("aliases", [])
    if isinstance(aliases, str):
        aliases = [a for a in _ALIAS_SPLIT.split(aliases)]
    if not isinstance(aliases, list):
        raise DictionaryFormatError(f"{where}: 'aliases' must be a list")
    reading = obj.get("reading", "")
    if reading is not None and not isinstance(reading, str):
        raise DictionaryFormatError(f"{where}: 'reading' must be a string")
    boost = obj.get("boost", obj.get("weight"))
    if boost is not None:
        try:
            boost = float(boost)
        except (TypeError, ValueError) as exc:
            raise DictionaryFormatError(f"{where}: 'boost' must be a number") from exc
    term = obj["term"].strip()
    if not term:
        return None
    return TermEntry(
        term,
        (reading or "").strip(),
        [a.strip() for a in aliases if isinstance(a, str) and a.strip()],
        boost,
    )


def parse_dictionary(text: str, fmt: str = "auto", source: str = "dictionary") -> list[TermEntry]:
    """JSON (suite list / ``{"terms": [...]}`` / list of strings) or CSV / TSV.

    CSV columns: ``用語,読み,別名1|別名2,重み`` (header row optional, any
    order when present; one column = terms only). ``#`` lines are comments.
    """
    text = (text or "").lstrip("﻿")
    fmt = (fmt or "auto").lower()
    if fmt == "auto":
        fmt = "json" if text.lstrip()[:1] in ("[", "{") else "csv"
    if fmt == "json":
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise DictionaryFormatError(f"{source}: {exc}") from exc
        if isinstance(data, dict) and isinstance(data.get("terms"), list):
            data = data["terms"]
        if not isinstance(data, list):
            raise DictionaryFormatError(f"{source}: top level must be a list")
        out = [_entry_from_obj(o, f"{source}[{i}]") for i, o in enumerate(data)]
        return [e for e in out if e is not None]
    import csv
    import io

    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return []
    delim = "\t" if ("\t" in lines[0] and "," not in lines[0]) or fmt == "tsv" else ","
    rows = [r for r in csv.reader(io.StringIO("\n".join(lines)), delimiter=delim)]
    cols = ["term", "reading", "aliases", "boost"]
    first = [c.strip().lower() for c in rows[0]]
    if first and first[0] in _CSV_HEADER and all(c in _CSV_HEADER or not c for c in first):
        cols = [_CSV_HEADER.get(c, "") for c in first]
        rows = rows[1:]
    out: list[TermEntry] = []
    for n, row in enumerate(rows, 1):
        rec: dict[str, object] = {}
        extra: list[str] = []
        for k, cell in enumerate(row):
            name = cols[k] if k < len(cols) else "aliases"
            cell = cell.strip()
            if not cell or not name:
                continue
            if name == "aliases":
                extra += [a.strip() for a in _ALIAS_SPLIT.split(cell) if a.strip()]
            elif name == "boost":
                rec["boost"] = cell
            else:
                rec[name] = cell
        if "term" not in rec:
            continue
        rec["aliases"] = extra
        e = _entry_from_obj(rec, f"{source} 行 {n}")
        if e is not None:
            out.append(e)
    return out


# Readings shorter than this are not replaced inside hiragana text (too
# many ordinary words); katakana readings need a whole katakana run.
READING_MIN_LEN = 3
_HIRAGANA = re.compile(r"^[ぁ-ゖー]+$")
# A hiragana reading may follow one of these particles (と へび → と 蛇),
# but not other hiragana (こ ひなた stays).
READING_PARTICLES = "はがをにのとでもへやかねよなば"


@dataclass
class TermDictionary:
    """Term dictionary: decoder biasing + text correction.

    * ``terms`` / ``boosts``: hotwords for the recognizer (contextual
      biasing; per-term score by length unless ``boost`` is given).
    * ``mapping``: alias → term, one regex pass (suite parity).
    * ``readings``: kana spelling of a term → term. The ASR often writes a
      registered term in kana (日向 → ひなた, 狼 → オオカミ): a hiragana
      reading (>= ``READING_MIN_LEN``) is replaced where it starts a
      hiragana stretch or follows a particle (``READING_PARTICLES``); a
      katakana reading only as a whole katakana run.
    * ``fuzzy``: katakana key → term. A whole katakana run of the output
      within :func:`fuzzy_limit` edits of exactly one key is replaced
      (``クバネテス`` → ``クバネティス``). Keys come from katakana terms and
      from ``reading``; keys shorter than ``FUZZY_MIN_LEN`` are not fuzzy.
    """

    mapping: dict[str, str]
    terms: list[str] = field(default_factory=list)
    fuzzy: dict[str, str] = field(default_factory=dict)
    readings: dict[str, str] = field(default_factory=dict)
    boosts: dict[str, float] = field(default_factory=dict)
    # The parsed entries (term / reading / aliases / boost) as given; used by
    # the LLM interface (llm_session) and not by the replacement passes.
    entries: list = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> "TermDictionary":
        """``.json`` / ``.csv`` / ``.tsv`` / ``.txt`` (content sniffed when unsure)."""
        try:
            text = Path(path).read_text(encoding="utf-8-sig")
        except OSError as exc:
            raise DictionaryFormatError(f"{path}: {exc}") from exc
        suffix = Path(path).suffix.lower()
        fmt = {".json": "json", ".csv": "csv", ".tsv": "tsv"}.get(suffix, "auto")
        return cls.from_entries(parse_dictionary(text, fmt, str(path)))

    @classmethod
    def loads(cls, text: str, fmt: str = "auto") -> "TermDictionary":
        return cls.from_entries(parse_dictionary(text, fmt))

    @classmethod
    def from_entries(cls, entries: list[TermEntry]) -> "TermDictionary":
        mapping: dict[str, str] = {}
        terms: list[str] = []
        fuzzy: dict[str, str] = {}
        readings: dict[str, str] = {}
        boosts: dict[str, float] = {}
        for e in entries:
            term = e.term
            if term not in terms:
                terms.append(term)
            if e.boost is not None:
                boosts[term] = float(e.boost)
            for alias in e.aliases:
                if alias != term:
                    mapping[alias] = term
            for key in (term, to_katakana(e.reading)):
                if len(key) >= FUZZY_MIN_LEN and _KATAKANA.match(key):
                    fuzzy.setdefault(key, term)
            hira = e.reading
            if hira and _HIRAGANA.match(hira):
                for key in (hira, to_katakana(hira)):
                    if key != term and key not in mapping:
                        readings.setdefault(key, term)
        return cls(mapping, terms, fuzzy, readings, boosts, list(entries))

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
        rparts = []
        for key in sorted(self.readings, key=len, reverse=True):
            esc = re.escape(key)
            if _KATAKANA.match(key):
                if len(key) < 2:
                    continue
                rparts.append(rf"(?<![゠-ヿー]){esc}(?![゠-ヿー])")
            elif len(key) >= READING_MIN_LEN:
                rparts.append(rf"(?:(?<![ぁ-ゖー])|(?<=[{READING_PARTICLES}])){esc}")
        self._reading_regex = re.compile("|".join(rparts)) if rparts else None
        self._targets = set(self.mapping.values()) | set(self.terms)

    def hotword_score(self, term: str, base: float) -> float:
        """Per-term decoder bonus: explicit ``boost``, else scaled by length."""
        if term in self.boosts:
            return self.boosts[term]
        return base * hotword_length_factor(len(term))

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
        return self.apply_traced(text)[0]

    def apply_traced(self, text: str) -> tuple[str, list[dict]]:
        """:meth:`apply` plus the replacements made, in order:
        ``[{"from", "to", "kind": "alias" | "reading" | "fuzzy"}]``."""
        edits: list[dict] = []
        if not text:
            return text, edits

        def rec(kind: str, old: str, new: str) -> str:
            if new != old:
                edits.append({"from": old, "to": new, "kind": kind})
            return new

        if self._regex is not None:
            text = self._regex.sub(lambda m: rec("alias", m.group(0), self.mapping[m.group(0)]), text)
        if self._reading_regex is not None:
            text = self._reading_regex.sub(lambda m: rec("reading", m.group(0), self.readings[m.group(0)]), text)
        if self.fuzzy:
            text = _KATAKANA_RUN.sub(lambda m: rec("fuzzy", m.group(0), self._fuzzy_run(m.group(0))), text)
        return text, edits


# Hotword bonus by term length (chars): short terms collide with everyday
# words (会談 → 会議), long ones are distinctive. Tuned on JSUT (docs).
HOTWORD_LENGTH_FACTORS = (0.3, 0.6, 1.0)  # 1 char, 2 chars, >= 3 chars


def hotword_length_factor(n: int) -> float:
    return HOTWORD_LENGTH_FACTORS[min(max(n, 1), len(HOTWORD_LENGTH_FACTORS)) - 1]


def punctuate_rule(text: str) -> str:
    """Append 。 / ？ to an unpunctuated utterance (idempotent)."""
    stripped = (text or "").rstrip()
    if not stripped or stripped[-1] in _END_PUNCT:
        return stripped
    return stripped + ("？" if _QUESTION_TAIL.search(stripped) else "。")


# ---------------------------------------------------------------------------
# Kanji numerals → Arabic digits (finals / partials, AsrHarnessConfig.numerals)
# ---------------------------------------------------------------------------
# Newspaper style: 十八歳 → 18歳, 千四百七十三年 → 1473年, 百億円 → 100億円,
# 一億二千万 → 1億2000万, 三点五 → 3.5. A single numeral converts only before
# a counter (三人 → 3人); idioms / names never convert (十分, 一方, 万一 …).
# src/textpost.cpp ConvertNumerals mirrors this table and logic.
_NUM_DIGIT = {"〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9}
_NUM_SMALL = {"十": 10, "百": 100, "千": 1000}
_NUM_LARGE = ("兆", "億", "万")
_NUM_CHARS = "".join(_NUM_DIGIT) + "".join(_NUM_SMALL) + "".join(_NUM_LARGE)
_NUM_RUN = re.compile(f"[{_NUM_CHARS}]+(?:[点．.][{_NUM_CHARS}]+)?")
# Counters / units that make a lone numeral a quantity (longest first).
NUMERAL_COUNTERS = tuple(sorted((
    "年", "月", "日", "時", "分", "秒", "歳", "才", "人", "名", "円", "個", "回",
    "件", "本", "枚", "台", "匹", "頭", "羽", "冊", "杯", "階", "位", "割", "倍",
    "点", "週", "週間", "時間", "か月", "カ月", "ヶ月", "ケ月", "か所", "カ所",
    "ヶ所", "か国", "カ国", "ヶ国", "キロ", "メートル", "センチ", "ミリ", "グラム",
    "トン", "リットル", "パーセント", "%", "％", "ドル", "ユーロ", "歩", "軒",
    "社", "校", "号", "巻", "話", "曲", "票", "席", "種類", "つ", "部屋", "段",
), key=len, reverse=True))
# Never converted (checked before the numeral rules; longest first).
NUMERAL_IDIOMS = tuple(sorted((
    "十分", "一方", "一緒", "一般", "一体", "一応", "一生", "一瞬", "一切", "一層",
    "一同", "一言", "一部", "一番", "一度", "一旦", "一斉", "一致", "一定", "一流",
    "一面", "一連", "一環", "一律", "一括", "一向", "一段と", "一気", "一見",
    "一人一人", "一つ一つ", "一時的", "一時期", "一時停止", "一時金", "一休み",
    "万一", "万が一", "万全", "万能", "万歳", "万年筆", "万引き", "千差万別",
    "一石二鳥", "一朝一夕", "一期一会", "一長一短", "一進一退", "一喜一憂",
    "一心同体", "唯一無二", "二人三脚", "三寒四温", "千載一遇", "十人十色",
    "七転八倒", "八方美人", "四六時中", "三々五々", "九死に一生", "一石",
    "三日坊主", "三日月", "四日市", "二日市", "五日市", "八日市", "十日町",
    "八百屋", "八百長", "嘘八百", "唯一", "統一", "同一", "随一", "画一", "均一",
    "単一", "一環として", "第三者", "二の次", "三つ巴", "五月雨", "七夕", "十八番",
    "二日酔い", "四半期", "四半世紀", "一点張り",
), key=len, reverse=True))


_NUM_GROUP = re.compile(
    "^(?:[〇零一二三四五六七八九]+"
    "|(?:[一二三四五六七八九]?千)?(?:[一二三四五六七八九]?百)?"
    "(?:[一二三四五六七八九]?十)?[一二三四五六七八九]?)$"
)


def is_kanji_number(run: str) -> bool:
    """Well-formed numeral (兆 > 億 > 万 once each, 千 > 百 > 十 per group)."""
    rest = run
    for unit in _NUM_LARGE:
        if rest.count(unit) > 1:
            return False
        if unit in rest:
            head, rest = rest.split(unit, 1)
            if not head or not _NUM_GROUP.match(head):
                return False
    return bool(rest == "" or _NUM_GROUP.match(rest)) and run != ""


def _small_value(s: str) -> int:
    total = cur = 0
    seen = False
    for ch in s:
        if ch in _NUM_DIGIT:
            cur = cur * 10 + _NUM_DIGIT[ch]
            seen = True
        else:  # 十 / 百 / 千
            total += (cur if seen else 1) * _NUM_SMALL[ch]
            cur, seen = 0, False
    return total + cur


def kanji_number(run: str) -> str:
    """一億二千万 → 1億2000万, 千四百七十三 → 1473, 二〇二四 → 2024."""
    if all(ch in _NUM_DIGIT for ch in run):
        return "".join(str(_NUM_DIGIT[ch]) for ch in run)
    out, rest = "", run
    for unit in _NUM_LARGE:
        if unit in rest:
            head, rest = rest.split(unit, 1)
            v = _small_value(head) if head else 1
            out += f"{v}{unit}"
    if rest:
        out += str(_small_value(rest))
    return out


def _starts_counter(text: str, i: int) -> bool:
    return any(text.startswith(c, i) for c in NUMERAL_COUNTERS)


def convert_numerals(text: str, mode: str = "digits") -> str:
    """Kanji numerals → digits (``mode`` "digits"); "kanji" leaves text as is."""
    if not text or (mode or "digits").lower() != "digits":
        return text
    protected: list[tuple[int, int]] = []
    i = 0
    while i < len(text):
        if i > 0 and text[i - 1] in _NUM_CHARS and text[i] in _NUM_SMALL:  # 三十分: a number, not 十分
            i += 1
            continue
        for w in NUMERAL_IDIOMS:
            if text.startswith(w, i):
                protected.append((i, i + len(w)))
                i += len(w) - 1
                break
        i += 1

    def is_protected(a: int, b: int) -> bool:
        return any(a < pb and pa < b for pa, pb in protected)

    out: list[str] = []
    pos = 0
    for m in _NUM_RUN.finditer(text):
        a, b = m.start(), m.end()
        run = m.group(0)
        if is_protected(a, b) or run[0] in _NUM_LARGE:
            continue  # idiom, or 万 / 億 / 兆 with no coefficient (万年 …)
        dot = next((d for d in "点．." if d in run), "")
        if dot:
            left, right = run.split(dot, 1)
            if any(ch not in _NUM_DIGIT for ch in right) or not is_kanji_number(left):
                continue  # 一点張り etc.: not a decimal
            value = f"{kanji_number(left)}.{kanji_number(right)}"
        else:
            single = len(run) == 1
            prev = text[a - 1] if a else ""
            if single and not (
                _starts_counter(text, b)
                or prev == "第"
                or text.endswith("分の", 0, a)
            ):
                continue
            if not is_kanji_number(run):
                continue  # malformed run (万億, 十十 …): leave the ASR text
            value = kanji_number(run)
        out.append(text[pos:a])
        out.append(value)
        pos = b
    out.append(text[pos:])
    return "".join(out)
