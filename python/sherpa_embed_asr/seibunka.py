"""正文化 rules (the C++ stage's word lists, python side; docs/SEIBUNKA.md).

The C++ engine's 正文化 (src/seibunka.cpp) changes the text only by these
rules and by same-reading kanji spellings it scores with a character n-gram.
This module keeps the rules for the Python harness and the tools:

* fillers / interjections / laughter, per clause (``remove_fillers``, the same
  lists as ``RemoveFillers``, docs/COVERAGE.md §12);
* kanji numerals -> digits (``apply_rules``);
* ``KANA_KEEP``: grammatical words and common verbs kept in kana.

The LLM prototype that once proposed spellings here is retired: an external
LLM reads llm_context (docs/LLM_INTERFACE.md).
"""

from __future__ import annotations

import re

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
                if out and out[-1] not in "、。？！":  # 。まあ。 -> 。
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
