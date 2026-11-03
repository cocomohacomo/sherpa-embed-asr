"""Phase 18: conversational log-linear punctuation (python ↔ native parity)."""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

from native_build import binary, subprocess_env
from sherpa_embed_asr.punct_model import LogLinearPunct, PunctModel, ll_boundaries, load_punct_model

REPO = Path(__file__).resolve().parents[2]
MODEL = REPO / "configs" / "punct_ja_conv.bin"
TOOL = binary("punct_loglinear_tool") or REPO / "build" / "punct_loglinear_tool"

SENTENCES = [
    "今日は涼しいですね",
    "そうなんですか私もよく行きますよ",
    "明日の会議は何時からですか",
    "えっと資料はもう送りましたっけ",
    "雨が降って何か涼しくなりましたね",
    "それでは議題に入りますまず先週の進捗についてですが",
    "無声子音にこれらの規制を適用することは適切だと思われる",
    "ありがとうございます",
    "はい",
    "",
    "ABCとXYZの比較について説明します",
]


class LabelTests(unittest.TestCase):
    def test_boundaries_four_classes(self) -> None:
        plain, labels = ll_boundaries("はい、そうです。本当？すごい！")
        self.assertEqual(plain, "はいそうです本当すごい")
        self.assertEqual(labels, [0, 1, 0, 0, 0, 2, 0, 3, 0, 0, 2])


@unittest.skipUnless(MODEL.is_file(), "punctuation model missing")
class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.m = load_punct_model(MODEL)

    def test_loader_dispatches_by_magic(self) -> None:
        self.assertIsInstance(self.m, LogLinearPunct)
        cv = REPO / "configs" / "punct_ja_cv.tsv"
        if cv.is_file():
            self.assertIsInstance(load_punct_model(cv), PunctModel)

    def test_conversation_marks(self) -> None:
        self.assertTrue(self.m.punctuate("明日の会議は何時からですか").endswith("？"))
        self.assertTrue(self.m.punctuate("ありがとうございます").endswith("。"))
        out = self.m.punctuate("そうなんですか私もよく行きますよ")
        self.assertIn("？", out[:-1])  # inner question
        self.assertEqual(self.m.punctuate(""), "")

    def test_pause_adds_a_sentence_end(self) -> None:
        text = "それは知りませんでしたでも面白いですね"
        times = [0.15 * i for i in range(len(text))]
        cut = text.index("でも")
        quiet = list(times)
        for i in range(cut, len(quiet)):
            quiet[i] += 0.8  # long pause before でも
        self.assertIn("。でも", self.m.punctuate(text, quiet))

    @unittest.skipUnless(TOOL.is_file(), "native tool not built")
    def test_native_matches_python(self) -> None:
        out = subprocess.run(
            [str(TOOL), "apply", str(MODEL)],
            input="\n".join(SENTENCES) + "\n",
            capture_output=True,
            text=True, encoding="utf-8",
            check=True,
            env=subprocess_env(),
        ).stdout.splitlines()
        self.assertEqual(out, [self.m.punctuate(s) for s in SENTENCES])


if __name__ == "__main__":
    unittest.main()
