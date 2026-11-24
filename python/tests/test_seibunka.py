"""Constrained 正文化 prototype: the verifier and the rules (no model needed)."""

from __future__ import annotations

import unittest

try:
    import pykakasi  # noqa: F401

    HAVE_KAKASI = True
except ImportError:  # pragma: no cover
    HAVE_KAKASI = False


@unittest.skipUnless(HAVE_KAKASI, "pykakasi required")
class SeibunkaTests(unittest.TestCase):
    def setUp(self) -> None:
        from sherpa_embed_asr.seibunka import ConstrainedNormalizer

        self.n = ConstrainedNormalizer(None, window=3)

    def test_same_reading_spellings_pass(self) -> None:
        for src, dst in (("ほんとう", "本当"), ("かいぎ", "会議"), ("きょう", "今日"), ("しっけ", "湿気"),
                         ("ヨロシク", "よろしく")):
            self.assertIsNone(self.n._check(f"{src}です", src, dst), (src, dst))

    def test_hallucinations_are_rejected(self) -> None:
        text = "ほんとうにしつこいですね"
        self.assertEqual(self.n._check(text, "しつこい", "失礼"), "reading_changed")      # paraphrase
        self.assertEqual(self.n._check(text, "ほんとう", ""), "deletion_or_insertion")   # deletion
        self.assertEqual(self.n._check(text, "", "とても"), "deletion_or_insertion")     # addition
        self.assertEqual(self.n._check(text, "きょう", "今日"), "source_not_in_sentence")  # from the context
        self.assertEqual(self.n._check(text, "ほんとうにしつこいですね", "本当にしつこいですね"), "too_long")
        self.assertEqual(self.n._check(text, "ですね", "ですね。"), "punctuation")
        self.assertEqual(self.n._check("今日は", "今日", "本日"), "reading_changed")       # synonym

    def test_rules_remove_fillers_and_keep_words(self) -> None:
        from sherpa_embed_asr.seibunka import apply_rules

        self.assertEqual(apply_rules("まあ。あの森に行った。"), "あの森に行った。")       # あの (demonstrative) kept
        self.assertEqual(apply_rules("えっ、本当？"), "本当？")
        self.assertEqual(apply_rules("えーと会議は三時から。"), "会議は3時から。")
        self.assertEqual(apply_rules("会議は、えー、3時から。"), "会議は、3時から。")    # clause level
        self.assertEqual(apply_rules("そうですね、えー。"), "そうですね。")
        self.assertEqual(apply_rules("ハハハ、それはいい。"), "それはいい。")
        self.assertEqual(apply_rules("よっしゃ。勝った。"), "勝った。")
        self.assertEqual(apply_rules("おい、何だ。"), "おい、何だ。")                    # a call: kept
        for t in ("お茶を飲む。", "うん、今月10日。", "さあ、わからない。"):
            self.assertEqual(apply_rules(t), t)

    def test_feed_without_model_applies_rules_and_keeps_context(self) -> None:
        out = self.n.feed("うわ。今日はいい日だ。")
        self.assertEqual(out, "今日はいい日だ。")
        self.assertEqual(list(self.n.context), ["今日はいい日だ。"])


if __name__ == "__main__":
    unittest.main()
