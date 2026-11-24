"""Constrained 正文化 (prototype, docs/SEIBUNKA.md §5).

Accumulated ASR finals go in one at a time; each comes out normalized. The
text may change only by

1. **rules** — fillers / interjections / laughter from a word list (a clause
   that is only one goes; a long filler opening a clause goes), kanji
   numerals -> digits;
2. **LLM-proposed spelling edits** — the model (LFM2.5 instruct GGUF via
   llama-cpp-python) reads a sliding window of the previous normalized
   sentences (context, read only) and the target sentence, and answers
   only with ``元の表記→新しい表記`` lines (or なし). It never writes the
   sentence. Every edit is checked before it is applied:

   * the source occurs in the target sentence;
   * both sides are short (<= 8 chars), non-empty, without punctuation;
   * **the reading is unchanged** (kana reading by pykakasi; long-vowel
     marks ignored): ほんとう→本当 passes, 本当→真実 / 会議→打ち合わせ /
     a deletion / an addition do not.

   So a deletion, paraphrase, reordering or style change cannot get
   through, whatever the model writes. Rejected edits are counted by
   reason.
"""

from __future__ import annotations

import re
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Optional

# non-lexical fillers / exclamations only (うん / ええ / はい / さあ / ねえ / ほら carry meaning)
FILLERS = sorted(("えー えーと えっと えっ え あのー あの あー ああ あっ あ うーん うわっ うわ うお おお おっ "
                  "まあ まぁ そのー わあ わぁ ワオ ほう ほぉ ふふ フフ ウフフ ハハッ フッ チッ げっ お おっと おや あら").split(),
                 key=len, reverse=True)
# grammatical words / common verbs kept in kana (written style keeps them so)
KANA_KEEP = set("""する して した します しない いる いた います ある あった あります ない なかった なく こと もの とき
ため ところ です でした ます ました よう そう これ それ あれ どれ ここ そこ どこ なに なん だれ いつ くる きた いう いって
いった なる なった なって できる できた みる みた みて いく いった いき おく くれ くれる もらう あげる ほう ほど など まで
から ので のに けど けれど けれども でも だけ しか ばかり くらい ぐらい ずつ さん くん ちゃん たち ども かた ごと ちょっと
すごく とても もう まだ また よく いい よい ちゃんと やっぱり やはり たぶん きっと
こんにちは こんばんは おはよう ありがとう よろしく すみません ごめんなさい いただきます うん おのれ""".split())
PUNCT = set("、。？！!?,.・「」『』（）() 　")

SYSTEM = (
    "あなたは日本語の書き起こしの表記統一担当です。【対象文】の表記だけを直します。\n"
    "規則:\n"
    "1. 直してよいのは、読みを変えずに書き方だけを変える置き換えだけです"
    "（例: ほんとう→本当、きょう→今日、かいぎ→会議、ヨロシク→よろしく）。\n"
    "2. 読みが変わる置き換え、語の削除、語の追加、言い換え、語順の変更、文体の変更、要約は禁止です。\n"
    "3. 【文脈】で使われている書き方があれば、それに揃えます。\n"
    "4. 【文脈】は直しません。読むだけです。\n"
    "5. 元の表記は【対象文】に書かれている文字列をそのまま写します。【文脈】の語は書きません。\n"
    "6. 新しい表記は、元の表記とまったく同じ読みでなければなりません。迷ったら直しません。\n"
    "7. 直す箇所が無ければ「なし」とだけ出力します。\n"
    "出力: 1行に1つ「元の表記→新しい表記」。説明は書きません。"
)
FEW_SHOT = [
    ("【文脈】\n来週の会議は本当に大事です。\n【対象文】\nほんとうに、かいぎの準備はできていますか。",
     "ほんとう→本当\nかいぎ→会議"),
    ("【文脈】\n（なし）\n【対象文】\n今日はいい天気ですね。", "なし"),
    ("【文脈】\n会議は3時からです。\n【対象文】\nきょうはさんぽにいきます。", "きょう→今日\nさんぽ→散歩"),
    ("【文脈】\nプロジェクトの進捗を確認します。\n【対象文】\nぷろじぇくとのスケジュールは、来月までです。",
     "ぷろじぇくと→プロジェクト"),
]


def _hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


_KKS = None


def reading(s: str) -> str:
    """Kana reading (hiragana), long vowels folded (ー and an う after an o/u-row kana)."""
    global _KKS
    if _KKS is None:
        import pykakasi

        _KKS = pykakasi.kakasi()
    r = _hira("".join(x["hira"] for x in _KKS.convert(s)))
    out = []
    for c in r:
        if c == "ー":
            continue
        if c == "う" and out and out[-1] in "おこそとのほもよろごぞどぼぽょうくすつぬふむゆるぐずづぶぷゅ":
            continue
        out.append(c)
    return "".join(out)


# a clause of these alone is dropped (docs/COVERAGE.md §12); answers (うん / ええ / はい / さあ)
# and calls (おい / いや / 何) carry meaning and stay
CLAUSE_FILLERS = sorted(set(FILLERS) | set(
    "フフフ フフッ ハハ ハハハ アハハ アハッ エヘヘ えへへ ヘヘ へへへ ちぇっ チェッ ぎえ げえ うえっ よっしゃ やった "
    "ヤッホー ヤッホ イエイ ひゃー きゃー ぎゃー えぇ うー ああっ はあ へえ へー おー わっ よっ ふん フン".split()),
    key=len, reverse=True)
LAUGHTER = "ウフフ フフフ フフッ ハハハ ハハッ アハハ アハッ エヘヘ えへへ へへへ フフ ハハ ヘヘ".split()
LONG_FILLERS = ("えーと", "えっと", "あのー", "そのー", "うーん", "えー", "あー")
CLAUSE = re.compile(r"([^、。？！]*)([、。？！]*)")


def _only_fillers(body: str) -> bool:
    k, hit = 0, False
    while k < len(body):
        if body[k] in "ーっッ〜 ":
            k += 1
            continue
        w = next((f for f in CLAUSE_FILLERS if body.startswith(f, k)), None)
        if w is None:
            return False
        k += len(w)
        hit = True
    return hit


def remove_fillers(text: str) -> str:
    """Clause-level fillers / exclamations / laughter (mirrors C++ RemoveFillers)."""
    for w in LAUGHTER:
        text = text.replace(w, "")
    out = ""
    for m in CLAUSE.finditer(text):
        body, mark = m.group(1).lstrip(" "), m.group(2)
        if not body and not mark:
            continue
        if not body or _only_fillers(body):
            end = mark.lstrip("、")
            if end:
                out = out.rstrip("、")
                if out:
                    out += end
            continue
        head = next((f for f in FILLERS if f in LONG_FILLERS and len(body) > len(f) and body.startswith(f)), None)
        if head:
            body = body[len(head):]
        out += body + mark
    return out


def apply_rules(text: str) -> str:
    """Clause fillers / interjections / laughter, numerals."""
    from .textpost import convert_numerals

    return convert_numerals(remove_fillers(text), "digits")


@dataclass
class EditStats:
    proposed: int = 0
    applied: int = 0
    rejected: Counter = field(default_factory=Counter)


class ConstrainedNormalizer:
    """feed(final) -> normalized final; keeps a window of the previous outputs.

    mode ``prompt``: the model proposes edits (strict prompt), the verifier
    checks them. mode ``scored``: no generation — same-reading kanji
    spellings come from the model's vocabulary and from the window, and the
    model's sentence likelihood (window as prefix) picks: a spelling must win
    by ``margin`` nats (0 when the window already uses it).
    """

    def __init__(self, gguf: Optional[str], window: int = 3, threads: int = 4, use_rules: bool = True,
                 mode: str = "prompt", margin: float = 2.0, max_spans: int = 8,
                 dict_path: Optional[str] = None) -> None:
        self.llm = None
        self.max_spans = max_spans
        self.ambiguity = 1.0  # nats the best spelling must beat the runner-up by
        # strict: a reading with several kanji spellings (ひきょう: 卑怯 / 秘境)
        # is converted only to a spelling the window already uses — the 230M
        # model picked 秘境者 for ひきょう者 with a clear margin
        self.strict_homophones = False
        # split: ambiguous readings are not applied but listed as suggestions
        self.suggest_homophones = False
        self.suggestions: list[tuple[str, str, str]] = []  # (sentence, source, spelling)
        self.mode = mode
        self.margin = margin
        self.readmap: dict[str, set[str]] = {}
        self.dict_path = dict_path
        self.cost: dict[tuple[str, str], int] = {}       # (reading, surface) -> Mozc cost
        self.surface_reading: dict[str, str] = {}
        if gguf:
            from llama_cpp import Llama

            self.llm = Llama(model_path=gguf, n_ctx=2048, n_threads=threads, n_threads_batch=threads, verbose=False,
                             logits_all=(mode == "scored"))
            if mode == "scored":
                self.common_only = False  # True: dictionary words that are one vocabulary token only
                self._build_readmap()
        self.context: deque[str] = deque(maxlen=max(0, window))
        self.window = window
        self.use_rules = use_rules
        self.stats = EditStats()
        self.single_margin: Optional[float] = None
        # word boundaries from the dictionary: a span inside a longer common word
        # (やり|がい, しゃ|しん) or the shorter prefix of a known word (つき|あう) is
        # not converted on its own
        self.word_bounds = False
        self.words: set[str] = set()
        self.applied_edits: list[tuple[str, str, float]] = []  # (from, to, gain) of the scored mode

    def _propose(self, target: str) -> list[tuple[str, str]]:
        ctx = "\n".join(self.context) if self.context else "（なし）"
        msgs = [{"role": "system", "content": SYSTEM}]
        for q, a in FEW_SHOT:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": f"【文脈】\n{ctx}\n【対象文】\n{target}"})
        res = self.llm.create_chat_completion(messages=msgs, temperature=0.0, max_tokens=64)
        edits = []
        for line in (res["choices"][0]["message"]["content"] or "").splitlines():
            line = line.strip().strip("・-* ")
            if "→" in line:
                a, _, b = line.partition("→")
                edits.append((a.strip(), b.strip()))
        return edits

    # ---- scored mode ----
    def _load_tsv(self) -> None:
        """models/seibunka/kana_kanji.tsv (scripts/build_kana_kanji_dict.py, Mozc OSS dictionary)."""
        okuri = re.compile(r"^[一-龯々〆ヶ]+[ぁ-ゖ]*$")
        for line in open(self.dict_path, encoding="utf-8"):
            reading_, _, rest = line.rstrip("\n").partition("\t")
            if reading_ in KANA_KEEP:
                continue
            items = [(x.rsplit(":", 1)[0], int(x.rsplit(":", 1)[1])) for x in rest.split(",") if ":" in x]
            if not items:
                continue
            best_cost = items[0][1]
            if len(reading_) >= 3 and best_cost <= 6000:
                self.words.add(reading_)  # word boundaries (word_bounds)
            for surf, c in items:
                if not okuri.match(surf) or c > best_cost + 2500:
                    continue
                tail = re.sub(r"^[一-龯々〆ヶ]+", "", surf)
                if tail and not reading_.endswith(tail):
                    continue  # okurigana must match the reading's end
                self.readmap.setdefault(reading_, set()).add(surf)
                self.cost[(reading_, surf)] = c
                self.surface_reading.setdefault(surf, reading_)

    def _build_readmap(self) -> None:
        if self.dict_path:
            self._rank = {}
            self._load_tsv()
            return
        """reading -> kanji spellings: the model's vocabulary (2-4 chars) and
        pykakasi's kanji dictionary inverted (kanji words of 2-4 chars).
        Function words keep their kana (style stays as said)."""
        import pickle

        import pykakasi
        from pykakasi.properties import Configurations

        with open(Configurations.dictpath(Configurations.jisyo_kanwa), "rb") as fh:
            table = pickle.load(fh)
        for words in table.values():
            for surf, reads in words.items():
                # common words only: a single token of the model's vocabulary
                # (names and rare words of the dictionary are several tokens)
                if 2 <= len(surf) <= 4 and re.fullmatch(r"[一-龯々]+", surf) and (
                        not self.common_only or len(self.llm.tokenize(surf.encode("utf-8"), add_bos=False)) == 1):
                    for r, _ in reads:
                        if len(r) >= 2 and r not in KANA_KEEP:
                            self.readmap.setdefault(r, set()).add(surf)

        kks = pykakasi.kakasi()
        word = re.compile(r"^[一-龯々]{1,3}[ぁ-ん]{0,2}$")
        self._rank: dict[str, list[str]] = {}
        for t in range(self.llm.n_vocab()):
            try:
                piece = self.llm.detokenize([t]).decode("utf-8")
            except UnicodeDecodeError:
                continue
            piece = piece.strip()
            if 2 <= len(piece) <= 4 and word.match(piece):
                r = "".join(x["hira"] for x in kks.convert(piece))
                if len(r) >= 2 and r not in KANA_KEEP:
                    self.readmap.setdefault(r, set()).add(piece)

    def _candidates(self, reading_: str) -> list[str]:
        """At most 4 spellings for a reading, the ones the model finds most likely alone."""
        if self.dict_path:
            return sorted(self.readmap.get(reading_, ()), key=lambda w: self.cost[(reading_, w)])[:4]
        if reading_ not in self._rank:
            c = sorted(self.readmap.get(reading_, ()), key=lambda w: -self._loglik(w))[:4]
            self._rank[reading_] = c
        return self._rank[reading_]

    def _loglik(self, text: str) -> float:
        import math

        import numpy as np

        toks = self.llm.tokenize(text.encode("utf-8"), add_bos=True)
        self.llm.reset()
        self.llm.eval(toks)
        sc = np.array(self.llm.scores[: len(toks)])
        total = 0.0
        for k in range(1, len(toks)):
            row = sc[k - 1]
            m = row.max()
            total += float(row[toks[k]] - (m + math.log(np.exp(row - m).sum())))
        return total

    def _scored(self, text: str) -> str:
        import pykakasi

        kks = pykakasi.kakasi()
        ctx = "".join(self.context)
        seen: dict[str, set[str]] = {}
        for m in re.finditer(r"[一-龯々]{1,3}[ぁ-ん]{0,2}", ctx):
            w = m.group(0)
            if len(w) >= 2:
                if self.dict_path:
                    for k in range(len(w), 1, -1):  # longest known spelling at this point
                        if w[:k] in self.surface_reading:
                            seen.setdefault(self.surface_reading[w[:k]], set()).add(w[:k])
                            break
                else:
                    seen.setdefault("".join(x["hira"] for x in kks.convert(w)), set()).add(w)
        tried = 0
        i = 0

        def crosses(i0: int, L0: int) -> bool:
            """A common word of 3+ kana that starts before i0 and ends inside / after the span start."""
            j = i0
            while j > 0 and "ぁ" <= text[j - 1] <= "ん":
                j -= 1
            e = i0
            while e < len(text) and "ぁ" <= text[e] <= "ん":
                e += 1
            for a in range(j, i0):
                for b in range(i0 + 1, min(e, a + 10) + 1):
                    if b - a >= 3 and text[a:b] in self.words:
                        return True
            # or one that starts inside the span and runs past its end
            for a in range(i0 + 1, i0 + L0):
                for b in range(i0 + L0 + 1, min(e, a + 10) + 1):
                    if b - a >= 3 and text[a:b] in self.words:
                        return True
            return False

        while i < len(text) and tried < self.max_spans:
            best = None
            known_longer = False
            for L in range(10, 1, -1):
                src = text[i:i + L]
                if len(src) < L or not re.fullmatch(r"[ぁ-ん]+", src):
                    continue
                if self.word_bounds and known_longer:
                    break  # a longer word starts here: not a prefix of it
                if self.word_bounds and src in self.words:
                    known_longer = True
                if src in KANA_KEEP:
                    continue
                if self.word_bounds and crosses(i, L):
                    self.stats.rejected["inside_word"] += 1
                    continue
                if self.strict_homophones and len(self.readmap.get(src, ())) > 1:
                    cands = seen.get(src, set())
                    if not cands:
                        self.stats.rejected["homophone_not_in_context"] += 1
                        continue
                else:
                    cands = set(self._candidates(src)) | seen.get(src, set())
                if not cands:
                    continue
                tried += 1
                base = self._loglik(ctx + text)
                gains = []
                for dst in cands:
                    new = text[:i] + dst + text[i + L:]
                    gain = self._loglik(ctx + new) - base
                    need = 0.0 if dst in seen.get(src, set()) else self.margin
                    if need and self.single_margin is not None and sum("一" <= ch <= "龯" for ch in dst) == 1 \
                            and len(dst) <= 2:
                        need = self.single_margin  # one kanji for a short reading (しろ→白): stricter
                    self.stats.proposed += 1
                    gains.append(gain)
                    if gain >= need and (best is None or gain > best[0]):
                        best = (gain, src, dst, L)
                    elif gain < need:
                        self.stats.rejected["lm_prefers_original"] += 1
                # homophones (ひきょう: 卑怯 / 秘境): the winner must be clear
                if best and len(gains) > 1 and best[2] not in seen.get(src, set()):
                    runner = sorted(gains)[-2]
                    if best[0] - runner < self.ambiguity:
                        self.stats.rejected["ambiguous_homophone"] += 1
                        best = None
                if best:
                    break
            dominant = None
            if best and self.dict_path:
                dominant = min(self.readmap.get(best[1], ()), key=lambda w: self.cost[(best[1], w)], default=None)
            if best and self.dict_path and best[2] != dominant and best[2] not in seen.get(best[1], set()):
                # LFM prefers a less common spelling (ひきょう -> 秘境): the user decides
                self.suggestions.append((text, best[1], best[2]))
                self.stats.rejected["suggested_uncommon_spelling"] += 1
                i += best[3]
            elif best and self.suggest_homophones and len(self.readmap.get(best[1], ())) > 1 \
                    and best[2] not in seen.get(best[1], set()):
                # several spellings share this reading: the user decides
                self.suggestions.append((text, best[1], best[2]))
                self.stats.rejected["suggested_homophone"] += 1
                i += best[3]
            elif best:
                text = text[:i] + best[2] + text[i + best[3]:]
                self.stats.applied += 1
                self.applied_edits.append((best[1], best[2], best[0]))
                i += len(best[2])
            else:
                i += 1
        return text

    def _check(self, text: str, src: str, dst: str) -> Optional[str]:
        """None when the edit may be applied, else the reason."""
        if not src or not dst:
            return "deletion_or_insertion"
        if src == dst:
            return "no_change"
        if len(src) > 8 or len(dst) > 8:
            return "too_long"
        if any(c in PUNCT for c in src + dst):
            return "punctuation"
        if src not in text:
            return "source_not_in_sentence"
        if reading(src) != reading(dst):
            return "reading_changed"
        return None

    def feed(self, final: str) -> str:
        text = apply_rules(final) if self.use_rules else final
        if self.llm is not None and text.strip() and self.mode == "scored":
            text = self._scored(text)
        elif self.llm is not None and text.strip():
            for src, dst in self._propose(text):
                self.stats.proposed += 1
                why = self._check(text, src, dst)
                if why:
                    self.stats.rejected[why] += 1
                    continue
                text = text.replace(src, dst, 1)
                self.stats.applied += 1
        if self.window:
            self.context.append(text)
        return text
