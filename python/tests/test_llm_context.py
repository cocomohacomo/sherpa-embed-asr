"""LLM accuracy interface (docs/LLM_INTERFACE.md)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from sherpa_embed_asr.llm_context import SCHEMA, check_correction, confidence_summary, session_record
from sherpa_embed_asr.textpost import TermDictionary
from sherpa_embed_asr.install_root import asr_model_dir

REPO = Path(__file__).resolve().parents[2]
ASR = asr_model_dir(REPO)
DICT = "用語,読み,別名\nクバネティス,くばねてぃす,kube\n高田馬場,たかだのばば\n"


class GuardTests(unittest.TestCase):
    """check_correction is a consumer-side helper; the engine never calls it."""

    def setUp(self) -> None:
        self.d = TermDictionary.loads(DICT)

    def test_punctuation_guard(self) -> None:
        cur = "今日は晴れです明日は雨"
        self.assertEqual(check_correction(cur, "今日は晴れです。明日は雨。", "punctuation")[0], True)
        ok, why = check_correction(cur, "今日は晴れでした。明日は雨。", "punctuation")
        self.assertFalse(ok)
        self.assertIn("punctuation guard", why)

    def test_terms_guard(self) -> None:
        cur = "来週たかだばばでクバネテスの話"
        self.assertTrue(check_correction(cur, "来週高田馬場でクバネティスの話", "terms", self.d)[0])
        # a non-term change, a deletion, or no dictionary → rejected
        self.assertFalse(check_correction(cur, "来月たかだばばでクバネテスの話", "terms", self.d)[0])
        self.assertFalse(check_correction(cur, "来週たかだばばでの話", "terms", self.d)[0])
        self.assertFalse(check_correction(cur, "来週高田馬場でクバネティスの話", "terms", None)[0])
        # one character that merely occurs inside a term is not a term
        self.assertFalse(check_correction("ネコの話", "ネタの話", "terms", self.d)[0])

    def test_free_and_bad_requests(self) -> None:
        self.assertTrue(check_correction("あ", "い", "free")[0])
        self.assertFalse(check_correction("あ", "い", "rewrite")[0])
        self.assertFalse(check_correction("あ", "あ", "free")[0])
        self.assertFalse(check_correction("あ", "  ", "free")[0])


class RecordTests(unittest.TestCase):
    def test_dictionary_trace_and_session(self) -> None:
        d = TermDictionary.loads(DICT)
        text, edits = d.apply_traced("kubeとクバネテスとたかだのばば")
        self.assertEqual(text, d.apply("kubeとクバネテスとたかだのばば"))
        self.assertEqual([e["kind"] for e in edits], ["alias", "reading", "fuzzy"])
        rec = session_record(language="ja", asr_model="m", dictionary=d)
        self.assertEqual(rec["schema"], SCHEMA)
        self.assertEqual(rec["dictionary"][0], {"term": "クバネティス", "reading": "くばねてぃす", "aliases": ["kube"], "boost": None})
        json.dumps(rec, ensure_ascii=False)

    def test_confidence_ranges_follow_raw_text(self) -> None:
        toks = [("今", 0.0, -0.01), ("日", 0.1, -2.0), ("は", 0.2, -1.5), ("晴", 0.3, -0.02)]
        c = confidence_summary("今日は晴", toks, -1.0)
        self.assertEqual(c["low"], [[1, 3]])
        self.assertAlmostEqual(c["min_logprob"], -2.0)


@unittest.skipUnless((ASR / "tokens.txt").is_file(), "ASR model not fetched")
class EngineTests(unittest.TestCase):
    def _run(self, llm: bool, dictionary: str = ""):  # noqa: ANN202
        import tempfile

        from sherpa_embed_asr.audio_io import read_wav_mono
        from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = ""
        if dictionary:
            path = str(Path(tmp.name) / "terms.csv")
            Path(path).write_text(dictionary, encoding="utf-8")
        cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_default.json")
        cfg.emit_partials = False
        cfg.llm_context = llm
        cfg.dictionary_path = path
        events: list[dict] = []
        eng = SimulateStreamingAsr(cfg.resolve(REPO), on_event=events.append)
        eng.init()
        pcm = read_wav_mono(ASR / "test_wavs/1.wav")
        for i in range(0, pcm.size, 1600):
            eng.push_pcm(pcm[i : i + 1600])
        eng.flush()
        return eng, events

    def test_off_by_default_changes_nothing(self) -> None:
        _, events = self._run(False)
        finals = [e for e in events if e["type"] == "final"]
        self.assertTrue(finals)
        self.assertTrue(all("id" not in e for e in finals))
        self.assertFalse(any(e["type"] in ("llm_session", "llm_context") for e in events))

    def test_records_follow_finals(self) -> None:
        eng, events = self._run(True, "用語,読み\n気象庁,きしょうちょう\n")
        types = [e["type"] for e in events]
        self.assertIn("llm_session", types)
        self.assertEqual(events[types.index("llm_session")]["dictionary"][0]["term"], "気象庁")
        finals = [e for e in events if e["type"] == "final"]
        recs = [e for e in events if e["type"] == "llm_context"]
        self.assertEqual([f["id"] for f in finals], [r["id"] for r in recs])
        r = recs[0]
        self.assertEqual(r["schema"], SCHEMA)
        self.assertEqual(r["text"], finals[0]["text"])
        self.assertTrue(r["tokens"])
        toks = "".join(t["text"] for t in r["tokens"])
        self.assertEqual(toks.replace(" ", ""), r["raw_text"].replace(" ", ""))
        self.assertTrue(all(r["t0"] - 0.01 <= t["t"] <= r["t1"] + 0.01 for t in r["tokens"]))
        self.assertIsNotNone(r["confidence"]["mean_logprob"])
        self.assertIsNone(r["reading"])  # no built-in reader: the host's (test_host_reading_provider)
        # Output only: nothing flows back into the engine.
        self.assertFalse(hasattr(eng, "apply_llm_correction"))
        self.assertFalse(any(e["type"] == "final_revision" for e in events))
        txt = eng.transcript.export("txt")
        for f in finals:
            self.assertIn(f["text"], txt)

    def test_host_reading_provider(self) -> None:
        eng, _ = self._run(True)
        seen: list[str] = []
        eng.set_llm_reading_provider(lambda raw: seen.append(raw) or "よみ")
        eng.on_event = None
        from sherpa_embed_asr.audio_io import read_wav_mono

        captured: list[dict] = []
        eng.on_event = captured.append
        pcm = read_wav_mono(ASR / "test_wavs/1.wav")
        for i in range(0, pcm.size, 1600):
            eng.push_pcm(pcm[i : i + 1600])
        eng.flush()
        recs = [e for e in captured if e["type"] == "llm_context"]
        self.assertTrue(recs and all(r["reading"] == "よみ" for r in recs))
        self.assertEqual(seen, [r["raw_text"] for r in recs])


if __name__ == "__main__":
    unittest.main()


class KanaReadingTests(unittest.TestCase):
    """The product's own reader (no external dictionary) for the error breakdown tool."""

    def test_reads_common_words(self) -> None:
        from sherpa_embed_asr.kana_reading import default_reading_provider

        r = default_reading_provider(Path(__file__).resolve().parents[2])
        if r is None:
            self.skipTest("models/seibunka/kana_kanji.tsv missing")
        self.assertEqual(r("今日は会議でコーヒーを飲んだ"), "きょうはかいぎでこーひーをのんだ")
        self.assertEqual(r("十分注意"), "じゅうぶんちゅうい")
        self.assertEqual(r("ABC"), "ABC")  # unknown characters stay
