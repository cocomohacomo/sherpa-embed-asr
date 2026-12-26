"""正文化 rules on the Python side (the C++ RemoveFillers lists; no model needed)."""

from __future__ import annotations

import unittest

from sherpa_embed_asr.seibunka import KANA_KEEP, apply_rules


class SeibunkaRuleTests(unittest.TestCase):
    def test_rules_remove_fillers_and_keep_words(self) -> None:
        self.assertEqual(apply_rules("まあ。あの森に行った。"), "あの森に行った。")       # あの (demonstrative) kept
        self.assertEqual(apply_rules("えっ、本当？"), "本当？")
        self.assertEqual(apply_rules("えーと会議は三時から。"), "会議は3時から。")
        self.assertEqual(apply_rules("会議は、えー、3時から。"), "会議は、3時から。")    # clause level
        self.assertEqual(apply_rules("そうですね、えー。"), "そうですね。")
        self.assertEqual(apply_rules("合計になります。まあ。次です。"), "合計になります。次です。")  # no 。。
        self.assertEqual(apply_rules("ハハハ、それはいい。"), "それはいい。")
        self.assertEqual(apply_rules("よっしゃ。勝った。"), "勝った。")
        self.assertEqual(apply_rules("おい、何だ。"), "おい、何だ。")                    # a call: kept
        self.assertEqual(apply_rules("うわ。今日はいい日だ。"), "今日はいい日だ。")
        for t in ("お茶を飲む。", "うん、今月10日。", "さあ、わからない。"):
            self.assertEqual(apply_rules(t), t)

    def test_kana_keep_has_grammatical_words(self) -> None:
        self.assertTrue({"する", "こと", "ため"} <= KANA_KEEP)
        self.assertNotIn("かいぎ", KANA_KEEP)


if __name__ == "__main__":
    unittest.main()
