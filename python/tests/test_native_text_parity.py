"""C++ text stages == Python (numerals, punctuation incl. cut ends, hotwords).

Runs ``build/asr_parity_tool`` (Unix dev build) on many inputs and compares
line by line with the Python implementation.
"""

from __future__ import annotations

import random
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "build" / "asr_parity_tool"
MODELS = [REPO / "configs" / "punct_ja_conv.bin", REPO / "configs" / "punct_ja_cv.tsv"]
SENTENCES = [
    "ありがとうございます", "ありが", "とうござ", "お伺いし", "それでは会議を始めます今日はよろしくお願いします",
    "えーとですねその件については確認してから折り返しご連絡します", "倒されてしまったようです", "終了しました",
    "明日の天気はどうですか", "今日は晴れのち曇りで夕方から雨が降るでしょう", "はい", "そうですねえっと",
    "予算は不正確でしかも非現実的に思える", "ヤンバルクイナとの出会いは十八歳の時だった",
]


def _run(lines: list[str]) -> list[str]:
    out = subprocess.run([str(TOOL)], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
    return [x.replace("\\n", "\n") for x in out.stdout.split("\n")[: len(lines)]]


@unittest.skipUnless(TOOL.is_file(), "native parity tool not built")
class NativeTextParityTests(unittest.TestCase):
    def test_numerals(self) -> None:
        from sherpa_embed_asr.textpost import NUMERAL_IDIOMS, convert_numerals

        rng = random.Random(0)
        alphabet = "〇一二三四五六七八九十百千万億兆点年人回のは一方分第"
        cases = list(NUMERAL_IDIOMS) + SENTENCES + [
            "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 10))) for _ in range(3000)
        ]
        native = _run([f"numerals\t{c}" for c in cases])
        bad = [(c, convert_numerals(c), n) for c, n in zip(cases, native) if convert_numerals(c) != n]
        self.assertEqual(bad[:5], [])

    def test_punctuation_with_times_and_cut_ends(self) -> None:
        from sherpa_embed_asr.punct_model import load_punct_model

        rng = random.Random(1)
        for model in [m for m in MODELS if m.is_file()]:
            py = load_punct_model(model)
            lines, expect = [], []
            for text in SENTENCES:
                n = len(text)
                timings = [None, [0.12 * i for i in range(n)]]
                for _ in range(3):  # random pauses
                    t, acc = [], 0.0
                    for _i in range(n):
                        t.append(round(acc, 3))
                        acc += 0.1 + (rng.random() * 1.2 if rng.random() < 0.2 else 0.0)
                    timings.append(t)
                for times in timings:
                    for cut in (False, True):
                        lines.append(
                            f"punct\t{model}\t{int(cut)}\t{text}\t"
                            + ("-" if times is None else ",".join(repr(x) for x in times))
                        )
                        expect.append(py.punctuate(text, times, cut=cut))
            got = _run(lines)
            bad = [(line, e, g) for line, e, g in zip(lines, expect, got) if e != g]
            with self.subTest(model=model.name):
                self.assertEqual(bad[:5], [])

    def test_hotwords_with_length_scaled_scores(self) -> None:
        from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr
        from sherpa_embed_asr.textpost import TermDictionary

        with tempfile.TemporaryDirectory() as tmp:
            terms = "用語,読み,別名,重み\n蛇,へび\n大洋,たいよう\n占星学,せんせいがく\n新決議案,,,6\nクバネティス\nkubernetes\n😀絵\n"
            dpath = Path(tmp) / "terms.csv"
            dpath.write_text(terms, encoding="utf-8")
            tokens = Path(tmp) / "tokens.txt"
            chars = sorted(set("蛇大洋占星学新決議案クバネティスKUBERNETES絵"))
            tokens.write_text("".join(f"{c} {i}\n" for i, c in enumerate(chars)), encoding="utf-8")
            for base in (4.0, 1.5, 2.25):
                eng = SimulateStreamingAsr(AsrHarnessConfig(tokens=str(tokens), hotwords_score=base))
                eng._dictionary = TermDictionary.load(dpath)  # noqa: SLF001
                with self.subTest(base=base):
                    self.assertEqual(_run([f"hotwords\t{dpath}\t{tokens}\t{base}"])[0], eng._build_hotwords())  # noqa: SLF001


if __name__ == "__main__":
    unittest.main()
