"""Speaker pieces / cut-aware punctuation / kanji numerals (finals text)."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr
from sherpa_embed_asr.textpost import convert_numerals, is_kanji_number

REPO = Path(__file__).resolve().parents[2]
PUNCT = REPO / "configs" / "punct_ja_conv.bin"
SR = 16000


class NumeralTests(unittest.TestCase):
    def test_quantities_become_digits(self) -> None:
        cases = {
            "千四百七十三年に建立": "1473年に建立",
            "およそ二十億円": "およそ20億円",
            "およそ百億円": "およそ100億円",
            "十八歳の時": "18歳の時",
            "週に四回": "週に4回",
            "一週間して": "1週間して",
            "一億二千万人": "1億2000万人",
            "二〇二四年三月五日": "2024年3月5日",
            "三点五パーセント": "3.5パーセント",
            "三分の一": "3分の1",
            "第一回": "第1回",
            "三時十五分に二人で": "3時15分に2人で",
            "十万円": "10万円",
        }
        for src, want in cases.items():
            self.assertEqual(convert_numerals(src), want, src)

    def test_idioms_names_and_lone_numerals_stay(self) -> None:
        for s in ("十分注意", "高い一方", "一緒に", "もう一度", "万一の時", "万年筆",
                  "一時的に", "四日市", "八百屋", "一石二鳥", "千葉と九州", "一般的",
                  "統一", "唯一"):
            self.assertEqual(convert_numerals(s), s, s)

    def test_idioms_inside_numbers_and_decimal_points(self) -> None:
        # docs/POSTPROCESS.md: 十分 is the idiom only on its own; 二日酔い / 四半期 stay;
        # a full-width decimal point is a decimal point (一．五 → 1.5, not 15)
        self.assertEqual(convert_numerals("三十分後に十分注意"), "30分後に十分注意")
        self.assertEqual(convert_numerals("二日酔いの第一四半期"), "二日酔いの第一四半期")
        self.assertEqual(convert_numerals("厚さ一．五cm"), "厚さ1.5cm")
        self.assertEqual(convert_numerals("一点張り"), "一点張り")

    def test_malformed_runs_stay(self) -> None:
        for s in ("万億円", "一億万", "十十人"):
            self.assertEqual(convert_numerals(s), s)
        self.assertFalse(is_kanji_number("万億"))
        self.assertTrue(is_kanji_number("九千九百九十九万"))

    def test_kanji_mode_is_identity(self) -> None:
        self.assertEqual(convert_numerals("十八歳", "kanji"), "十八歳")


@unittest.skipUnless(PUNCT.is_file(), "punctuation model missing")
class CutPunctuationTests(unittest.TestCase):
    def setUp(self) -> None:
        from sherpa_embed_asr.punct_model import load_punct_model

        self.pm = load_punct_model(PUNCT)

    def test_mid_word_cut_gets_no_period(self) -> None:
        for frag in ("ありが", "とうござ", "お伺いし", "よう"):
            self.assertFalse(self.pm.punctuate(frag, cut=True).endswith(("。", "？", "、")), frag)
            self.assertTrue(self.pm.punctuate(frag).endswith(("。", "、")), frag)

    def test_complete_sentence_keeps_period_at_cut(self) -> None:
        for s in ("ありがとうございます", "終了しました"):
            self.assertTrue(self.pm.punctuate(s, cut=True).endswith("。"), s)


class _Recognizer:
    """Returns a fixed raw text (no timestamps)."""

    def __init__(self, text: str) -> None:
        self.text = text

    def create_stream(self, *_):  # noqa: ANN002
        r = type("R", (), {"text": self.text, "tokens": [], "timestamps": []})()
        return type("S", (), {"accept_waveform": lambda self, sr, a: None, "result": r})()

    def decode_stream(self, s) -> None:  # noqa: ANN001
        pass


@unittest.skipUnless(PUNCT.is_file(), "punctuation model missing")
class EngineCutTests(unittest.TestCase):
    def _engine(self, text: str) -> tuple[SimulateStreamingAsr, list]:
        cfg = AsrHarnessConfig(enable_diarization=False, emit_partials=False,
                               punct_model_path=str(PUNCT)).resolve(REPO)
        events: list = []
        eng = SimulateStreamingAsr(cfg, on_event=events.append)
        eng._recognizer = _Recognizer(text)
        eng._load_punct_model()
        eng._ring.append(np.full(3 * SR, 0.1, dtype=np.float32))
        return eng, events

    def _final(self, events: list) -> str:
        return [e for e in events if e["type"] == "final"][-1]["text"]

    def test_commit_cut_final_has_no_forced_period(self) -> None:
        eng, ev = self._engine("お伺いし")
        eng._finalize_span(0, 2 * SR, 0, 2 * SR, cut_end=True)
        self.assertEqual(self._final(ev), "お伺いし")

    def test_vad_closed_final_keeps_period_and_digits(self) -> None:
        eng, ev = self._engine("十八歳の時だった")
        eng._finalize_span(0, 2 * SR, 0, 2 * SR)
        self.assertEqual(self._final(ev), "18歳の時だった。")


class DefaultsTests(unittest.TestCase):
    def test_defaults(self) -> None:
        c = AsrHarnessConfig()
        self.assertEqual(c.asr_unit, "segment")
        self.assertEqual(c.numerals, "digits")
        self.assertAlmostEqual(c.punct_cut_end_threshold, -4.0)


if __name__ == "__main__":
    unittest.main()
