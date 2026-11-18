"""scripts/prune_kana_kanji.py keeps exactly what the engine reads (docs/DOWNSIZING.md §6).

A synthetic table with every rule of ``KanaKanjiDict::Load`` / ``ParseLine``
(okurigana, cost window, common-word lines without a usable spelling,
repeated readings, a spelling under two readings) is pruned and checked with
``kana_kanji_check`` (built with the unit tests): the engine must load both
tables identically.
"""

from __future__ import annotations

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path

from native_build import binary

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("prune_kana_kanji", REPO / "scripts" / "prune_kana_kanji.py")
prune_kana_kanji = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prune_kana_kanji)

TABLE = [
    "あい\t会い:2002,空い:2521,合い:2679,開い:3184",          # all usable
    "あいかわらず\t相変わらず:3000,相変らず:9000",            # 2nd out of the cost window
    "あきらか\t明らか:2673,朗らか:6456,察か:9005",            # okurigana mismatch + window
    "かみ\tカミ:1000,紙:2000",                                # first not kanji: kept for its cost
    "ぜんぜん\t全然:5000",
    "とても\tトテモ:7000",                                    # rare, no usable spelling: dropped
    "ありがとう\tアリガトウ:4000",                            # a common word without spellings
    "ありがとう\t有難う:4500",                                # repeated reading
    "こうえん\t公園:3000,講演:3100,公演:3200",
    "こうえんかい\t講演会:5000,公演:9000",                    # 公演 also under another reading
    "する\t為る:9000",                                        # KeepKana reading
    "あ\t亜:3000",                                            # one kana
    "おおきい\t大きい:2500,おおきい:2600,大きいい:2700",
]


class PruneKanaKanjiTest(unittest.TestCase):
    def test_rules(self) -> None:
        p = prune_kana_kanji.prune_line
        self.assertEqual(p("あいかわらず\t相変わらず:3000,相変らず:9000"), "あいかわらず\t相変わらず:3000")
        self.assertEqual(p("あきらか\t明らか:2673,明る:4000,察か:9005"), "あきらか\t明らか:2673")  # 明る: okurigana, 察か: window
        self.assertIsNone(p("とても\tトテモ:7000"))  # rare, no usable spelling
        self.assertEqual(p("とても\t迚も:7000"), "とても\t迚も:7000")
        self.assertEqual(p("ありがとう\tアリガトウ:4000"), "ありがとう\tアリガトウ:4000")  # common word
        self.assertEqual(p("かみ\tカミ:1000,紙:2000"), "かみ\tカミ:1000,紙:2000")

    def test_engine_loads_identically(self) -> None:
        tool = binary("kana_kanji_check")
        if tool is None:
            self.skipTest("kana_kanji_check not built")
        with tempfile.TemporaryDirectory() as d:
            full, pruned = Path(d) / "full.tsv", Path(d) / "pruned.tsv"
            full.write_text("\n".join(TABLE) + "\n", encoding="utf-8")
            prune_kana_kanji.prune(full, pruned)
            self.assertLess(pruned.stat().st_size, full.stat().st_size)
            r = subprocess.run([str(tool), str(full), str(pruned)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            # and the check does catch a difference
            pruned.write_text("\n".join(TABLE[1:]) + "\n", encoding="utf-8")
            r = subprocess.run([str(tool), str(full), str(pruned)], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
