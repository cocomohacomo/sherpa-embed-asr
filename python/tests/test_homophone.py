"""Homophone choices and the dynamic masked estimate (docs/HOMOPHONE.md).

Text core alone (``TextCore``): a homophone the 正文化 stage is not sure of is
pending with its options; the user's picks become evidence, the pending
points are estimated again, the ones the evidence backs are decided without
asking, and a context that speaks against the evidence is still asked.
Engine: the choices arrive with the "normalized" event and a pick changes the
final (event + export).
"""

from __future__ import annotations

import unittest
from pathlib import Path

from native_build import has_sherpa, library
from sherpa_embed_asr.install_root import asr_model_dir

REPO = Path(__file__).resolve().parents[2]
TABLE = REPO / "models/seibunka/kana_kanji.tsv"
ASR = asr_model_dir(REPO) / "tokens.txt"


@unittest.skipUnless(library() is not None and TABLE.is_file(), "native library and the kana-kanji table required")
class TextCoreHomophoneTests(unittest.TestCase):
    def setUp(self) -> None:
        from sherpa_embed_asr.textcore import TextCore

        self.core = TextCore(REPO, library=library())
        self.addCleanup(self.core.close)

    def test_compound_is_decided_and_a_homophone_is_asked(self) -> None:
        r = self.core.normalize("もう何度も夫婦げんかして、どうするんだ。")
        self.assertIn("夫婦喧嘩", r["text"])  # the compound decides: nothing to ask
        self.assertEqual(r["choices"], [])
        r = self.core.normalize("あおぐね、うちわで。")
        self.assertEqual(len(r["choices"]), 1)
        c = r["choices"][0]
        self.assertEqual(c["reading"], "うちわ")
        texts = [o["text"] for o in c["options"]]
        self.assertTrue({"内輪", "団扇", "うちわ"} <= set(texts))
        self.assertAlmostEqual(sum(o["p"] for o in c["options"]), 1.0, places=2)
        self.assertIn("/other]", r["marked"])
        self.assertEqual(r["text"][c["at"]: c["at"] + c["len"]], c["current"])

    def test_picks_become_evidence_and_decide_the_rest(self) -> None:
        for t in ("あおぐね、うちわで。", "夏はうちわが欠かせない。", "祭りでうちわを配った。", "うちわを持って踊る。",
                  "これはうちわの話だ。"):
            self.core.normalize(t)
        pending = self.core.pending()
        self.assertEqual(len(pending), 5)
        by: list[str] = []
        for _ in range(2):  # two picks of the same spelling
            ups = self.core.choose(self.core.pending()[0]["id"], "団扇")
            by += [u["by"] for u in ups]
            self.assertEqual(ups[0]["by"], "user")
            self.assertIn("団扇", ups[0]["text"])
        self.assertIn("auto", by)  # the re-estimate decided others
        left = self.core.pending()
        # 「内輪の話」: the context speaks against the evidence — still asked, not changed
        self.assertEqual([p["final"] for p in left], [5])
        self.assertNotIn("団扇", self.core.final(5))
        for fid in (3, 4):
            self.assertIn("団扇", self.core.final(fid))
        # a later final starts from the evidence
        r = self.core.normalize("うちわであおぐと涼しい。")
        self.assertIn("団扇", r["text"])
        self.assertEqual(r["choices"], [])

    def test_other_text_and_errors(self) -> None:
        r = self.core.normalize("あおぐね、うちわで。")
        cid = r["choices"][0]["id"]
        ups = self.core.choose(cid, "ウチワ")  # "other": free text
        self.assertEqual(ups[0]["text"], "あおぐね、ウチワで。")
        with self.assertRaises(RuntimeError):
            self.core.choose(cid, "団扇")  # no longer pending
        self.core.reset()
        self.assertEqual(self.core.pending(), [])

    def test_mask_probs(self) -> None:
        p = self.core.mask_probs("夫婦", ["原価", "喧嘩"], "して")
        self.assertGreater(p[1], 0.99)


@unittest.skipUnless(library() is not None and has_sherpa() and ASR.is_file() and TABLE.is_file(),
                     "native build with sherpa-onnx, the JA models and the kana-kanji table required")
class EngineHomophoneTests(unittest.TestCase):
    def test_choices_arrive_and_a_pick_changes_the_final(self) -> None:
        from sherpa_embed_asr.audio_io import read_wav
        from sherpa_embed_asr.native_engine import NativeStreamingAsr
        from sherpa_embed_asr.pipeline import AsrHarnessConfig

        cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_default.json").resolve(REPO)
        cfg.emit_partials = False
        events: list[dict] = []
        # every decision point is asked (threshold above 1): the test does not depend on what was said
        eng = NativeStreamingAsr(cfg, on_event=events.append, correction=False,
                                 native_options="homophone_confirm_prob=1.01")
        eng.init()
        try:
            for name in ("1.wav", "2.wav", "3.wav", "4.wav", "5.wav"):
                wav = ASR.parent / "test_wavs" / name
                if wav.is_file():
                    pcm, _ = read_wav(wav)
                    eng.push_pcm(pcm)
                    eng.flush()
            norm = [e for e in events if e["type"] == "normalized"]
            self.assertTrue(norm)
            for e in norm:
                self.assertIn("choices", e)
            pending = eng.homophones()
            if not pending:
                self.skipTest("no homophone decision point in the test recordings")
            c = pending[0]
            final = next(e for e in norm if e["id"] == c["final"])
            self.assertEqual(final["text"][c["at"]: c["at"] + c["len"]], c["current"])
            other = next(o["text"] for o in c["options"] if o["text"] != c["current"])
            n0 = len(events)
            self.assertGreaterEqual(eng.choose_homophone(c["id"], other), 1)
            new = [e for e in events[n0:] if e["type"] == "normalized" and e["id"] == c["final"]]
            self.assertEqual(len(new), 1)
            self.assertEqual(new[0]["text"], final["text"][: c["at"]] + other + final["text"][c["at"] + c["len"]:])
            self.assertEqual(new[0]["edits"].get("by"), "user")
            self.assertNotIn(c["id"], [p["id"] for p in eng.homophones()])
            with self.assertRaises(RuntimeError):
                eng.choose_homophone(c["id"], other)
            # the pick is evidence; a new meeting keeps it (homophone_keep_evidence)
            ev = eng.homophone_evidence()
            self.assertIn("\t" + other + "\t", ev)
            eng.reset_diarization()
            self.assertEqual(eng.homophone_evidence(), ev)
            self.assertEqual(eng.homophones(), [])
        finally:
            eng.close()
        # a later engine takes the saved picks back
        eng2 = NativeStreamingAsr(cfg, on_event=lambda e: None, correction=False)
        eng2.init()
        try:
            self.assertEqual(eng2.homophone_evidence(), "")
            self.assertEqual(eng2.add_homophone_evidence(ev + "bad line\n"), ev.count("\n"))
            self.assertEqual(eng2.homophone_evidence(), ev)
        finally:
            eng2.close()


if __name__ == "__main__":
    unittest.main()
