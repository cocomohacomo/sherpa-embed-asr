"""Phase 14: pause-aware lexical punctuation model."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sherpa_embed_asr.punct_model import PunctModel, _boundaries, char_start_times

REPO = Path(__file__).resolve().parents[2]
TRAIN = ["今日は、雨です。", "明日は、晴れます。", "私は、学生です。", "彼は、先生です。"] * 5 + [
    "あいうえおかきくけこさしすせそ。",
    "たちつてとなにぬねのはひふへほ。",
    "まみむめもやゆよらりるれろわを。",
] * 20  # realistic: commas are rare


class PunctModelTests(unittest.TestCase):
    def test_boundaries_strip_and_label(self) -> None:
        plain, labels = _boundaries("今日は、雨です。")
        self.assertEqual(plain, "今日は雨です")
        self.assertEqual(labels[2], 1)  # 、 after は
        self.assertEqual(labels[-1], 2)  # 。 at end

    def test_learns_comma_after_topic_marker(self) -> None:
        m = PunctModel.train(TRAIN)
        self.assertEqual(m.punctuate("君は雨です"), "君は、雨です。")

    def test_pause_adds_mark_without_lexical_evidence(self) -> None:
        m = PunctModel.train(TRAIN)
        text = "アイウエオカキク"  # unseen chars: prior + pause decide
        flat = [0.1 * i for i in range(len(text))]
        self.assertNotIn("、", m.punctuate(text, flat))
        paused = flat[:4] + [t + 1.0 for t in flat[4:]]
        # A long pause with no lexical evidence becomes a boundary mark
        # exactly at the pause (sentence break for ~1 s).
        out = m.punctuate(text, paused)
        self.assertIn(out[4], "、。")
        self.assertEqual(out.replace("、", "").replace("。", ""), text)

    def test_save_load_roundtrip(self) -> None:
        m = PunctModel.train(TRAIN)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.tsv"
            m.save(p)
            m2 = PunctModel.load(p)
        self.assertEqual(m.punctuate("君は雨です"), m2.punctuate("君は雨です"))
        self.assertAlmostEqual(m.end_prob("です"), m2.end_prob("です"))

    def test_char_times_follow_tokens(self) -> None:
        self.assertEqual(char_start_times(["気", "象庁", "は"], [0.0, 0.5, 0.9]), [0.0, 0.5, 0.5, 0.9])

    @unittest.skipUnless((REPO / "configs/punct_ja_cv.tsv").is_file(), "model missing")
    def test_shipped_model_basic_behaviour(self) -> None:
        m = PunctModel.load(REPO / "configs/punct_ja_cv.tsv")
        self.assertTrue(m.punctuate("今日は雨が降っています").endswith("。"))
        self.assertTrue(m.punctuate("明日は来ますか").endswith("？"))
        # A piece cut by VAD right after a particle (well-attested
        # non-final context) ends with 、, not 。.
        self.assertTrue(m.punctuate("会議の資料が").endswith("、"))
        # Weakly attested contexts keep the conservative 。.
        self.assertTrue(m.punctuate("会議の資料ですが").endswith("。"))
        self.assertGreater(m.end_prob("ました"), 0.5)
        self.assertLess(m.end_prob("今日は"), 0.1)


if __name__ == "__main__":
    unittest.main()
