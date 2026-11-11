"""Small text models (docs/PUNCT_NN.md, docs/SEIBUNKA_TINY.md): python <-> native parity.

* BiGRU punctuation (configs/punct_ja_gru.bin) alone and mixed with the
  log-linear model (the default ensemble);
* character n-gram scorer of 正文化 (configs/seibunka_ngram.bin) and the
  kana-spelling list (configs/seibunka_keep.tsv).
"""

from __future__ import annotations

import random
import subprocess
import sys
import unittest
from pathlib import Path

from native_build import binary, subprocess_env

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
LL = REPO / "configs" / "punct_ja_conv.bin"
GRU = REPO / "configs" / "punct_ja_gru.bin"
NGRAM = REPO / "configs" / "seibunka_ngram.bin"
KEEP = REPO / "configs" / "seibunka_keep.tsv"
RANKER = REPO / "configs" / "seibunka_ranker.bin"
TOOL = binary("asr_parity_tool") or REPO / "build" / "asr_parity_tool"

SENTENCES = [
    "今日はいい天気ですねでも明日は雨らしいですよ",
    "えーとそれでは会議を始めますまず最初に先週の議事録を確認しましょうか",
    "そうなんですねお子様は小さいですか",
    "明日の会議は何時からですか",
    "ありがとうございますではまた来週よろしくお願いします",
    "この資料は先方に送ってありますので確認をお願いしますそれと予算の件ですが",
    "あの森の奥に妖精が住んでいるっていう伝説は知っていましたが本当に妖精がいるとは思わなかったです",
    "私はそう思わないけどあなたはどう思う",
]


def _corpus(n: int = 200) -> list[str]:
    """SENTENCES plus random concatenations (deterministic)."""
    rng = random.Random(7)
    out = list(SENTENCES)
    while len(out) < n:
        a, b = rng.sample(SENTENCES, 2)
        out.append(a[: rng.randint(4, len(a))] + b[rng.randint(0, len(b) // 2):])
    return out


def _tool(lines: list[str]) -> list[str]:
    p = subprocess.run([str(TOOL)], input="\n".join(lines) + "\n", capture_output=True, text=True,
                       env=subprocess_env(), timeout=600, check=True)
    return p.stdout.splitlines()


@unittest.skipUnless(LL.is_file() and GRU.is_file(), "punctuation models missing")
class PunctNnTests(unittest.TestCase):
    def test_loads_as_ensemble_with_the_gru_thresholds(self) -> None:
        from sherpa_embed_asr.punct_model import GruPunct, load_punct_model

        m = load_punct_model(LL, GRU)
        self.assertIsInstance(m, GruPunct)
        self.assertIsNotNone(m.base)
        self.assertEqual(m.comma_threshold, m.gru.params["comma_threshold"])
        self.assertIs(type(load_punct_model(LL)).__name__, "LogLinearPunct")   # no nn: unchanged
        self.assertIs(type(load_punct_model(LL, REPO / "missing.bin")).__name__, "LogLinearPunct")
        out = m.punctuate("今日はいい天気ですねでも明日は雨らしいですよ")
        self.assertIn("。", out[:-1])          # an inner sentence end
        self.assertTrue(m.punctuate("明日の会議は何時からですか").endswith("？"))

    def test_log_probs_are_normalized(self) -> None:
        import math

        from sherpa_embed_asr.punct_model import load_punct_model

        m = load_punct_model(LL, GRU)
        s = "それでは会議を始めます"
        for i in range(len(s) - 1):
            self.assertAlmostEqual(sum(math.exp(x) for x in m.inner_logprobs(s, i)), 1.0, places=6)
        self.assertAlmostEqual(sum(math.exp(x) for x in m.end_logprobs(s)), 1.0, places=6)

    @unittest.skipUnless(TOOL.is_file(), "native build required")
    def test_native_matches_python(self) -> None:
        from sherpa_embed_asr.punct_model import load_punct_model

        for spec, py in ((str(GRU), load_punct_model(GRU)), (f"{LL}+{GRU}", load_punct_model(LL, GRU))):
            texts = _corpus()
            got = _tool([f"punct\t{spec}\t0\t{t}\t-" for t in texts])
            want = [py.punctuate(t) for t in texts]
            same = sum(a == b for a, b in zip(got, want))
            # float32 sums in a different order: a decision at a threshold may flip
            self.assertGreaterEqual(same, len(texts) - 2, f"{spec}: {same}/{len(texts)}")


@unittest.skipUnless(NGRAM.is_file(), "n-gram scorer missing")
class SeibunkaNgramTests(unittest.TestCase):
    def setUp(self) -> None:
        from train_char_ngram import CharNgram

        self.m = CharNgram(NGRAM)

    def test_prefers_the_common_spelling_in_context(self) -> None:
        lp = self.m.logprob_text
        self.assertGreater(lp("こんな斬新なアイデアがあるなんて。"), lp("こんなざんしんなアイデアがあるなんて。") + 1.0)
        self.assertGreater(lp("一緒に行きましょう。"), lp("いっしょに行きましょう。"))

    def test_keep_list_holds_customary_kana(self) -> None:
        keep = {tuple(l.split("\t")) for l in KEEP.read_text(encoding="utf-8").splitlines() if "\t" in l}
        for pair in (("ください", "下さい"), ("すごい", "凄い"), ("ただ", "唯"), ("あなた", "貴方")):
            self.assertIn(pair, keep)
        self.assertNotIn(("いっしょ", "一緒"), keep)

    @unittest.skipUnless(TOOL.is_file(), "native build required")
    def test_native_matches_python(self) -> None:
        cases = [("", t) for t in _corpus(60)] + [("前の文です。", "こんな斬新なアイデア"), ("ab", "けがをした。")]
        got = [float(x) for x in _tool([f"ngram\t{NGRAM}\t{p}\t{t}" for p, t in cases])]
        for (p, t), g in zip(cases, got):
            self.assertAlmostEqual(g, self.m.logprob_text(t, p), places=4, msg=t)  # C++ keeps counts in float32


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(RANKER.is_file(), "candidate ranker missing")
class SeibunkaRankerTests(unittest.TestCase):
    CASES = [("こんな", ["ざんしん", "斬新"], "なアイデアがあるなんて。"),
             ("いい加減に", ["しろ", "白", "城"], "よ。"),
             ("この仕事にやり", ["がい", "害", "概"], "を感じている"),
             ("", ["こうしょう", "交渉", "校章", "高尚"], "は来週から始まります"),
             ("前の文です。次の", ["かいぎ", "会議"], "")]

    def test_prefers_the_spelling_in_context(self) -> None:
        from export_seibunka_ranker import RankerNumpy

        r = RankerNumpy(RANKER)
        sc = r.scores("こんな", ["ざんしん", "斬新"], "なアイデアがあるなんて。")
        self.assertGreater(sc[1], sc[0] + 1.0)
        sc = r.scores("", ["こうしょう", "交渉", "校章", "高尚"], "は来週から始まります")
        self.assertEqual(max(range(4), key=lambda i: sc[i]), 1)

    @unittest.skipUnless(TOOL.is_file(), "native build required")
    def test_native_matches_python(self) -> None:
        from export_seibunka_ranker import RankerNumpy

        r = RankerNumpy(RANKER)
        got = _tool([f"rank\t{RANKER}\t{l}\t{'|'.join(c)}\t{rt}" for l, c, rt in self.CASES])
        for (l, c, rt), line in zip(self.CASES, got):
            want = r.scores(l, c, rt)
            for g, w in zip((float(x) for x in line.split(",")), want):
                self.assertAlmostEqual(g, w, places=3, msg=(l, c))
