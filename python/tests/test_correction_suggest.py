"""Context correction end to end, and the retired in-process LLM paths.

* correction_suggest: re-decode + choice -> ASR_EVENT_CORRECTION, applied or
  suggested; the character n-gram scorer (docs/LIGHT_CORRECTION.md).
* the retired in-process LLM (correction_lm=llm|lfm, polish_level): the
  n-gram runs / nothing is polished, with a warning pointing at llm_context
  (docs/LLM_INTERFACE.md).
"""

from __future__ import annotations

import ctypes
import tempfile
import time
import unittest
from pathlib import Path

from native_build import has_sherpa, library

REPO = Path(__file__).resolve().parents[2]
ASR = REPO / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/tokens.txt"
WAV = REPO / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/test_wavs/1.wav"


@unittest.skipUnless(library() is not None and has_sherpa() and ASR.is_file(),
                     "native build with sherpa-onnx and the JA models required")
class CorrectionSuggestTests(unittest.TestCase):
    def test_choice_correction_events(self) -> None:
        """Default context correction (correction_lm unset): the character n-gram."""
        st = self._correction_events("")
        self.assertEqual(st["correction_scorer"], "ngram")

    def test_choice_correction_events_light(self) -> None:
        """Light context correction (correction_lm=ngram): n-gram + session term graph, re-decode, choice."""
        st = self._correction_events("correction_lm=ngram;")
        self.assertEqual(st["correction_scorer"], "ngram")

    def test_correction_on_the_engines_beam_recognizer(self) -> None:
        """A dictionary makes the engine's recognizer beam search: the re-decode
        runs on it (correction_share_asr, default) instead of a second one;
        the same events come out (docs/DOWNSIZING.md §3)."""
        import json

        with tempfile.TemporaryDirectory() as d:
            terms = Path(d) / "terms.json"
            terms.write_text(json.dumps([{"term": "気象庁"}, {"term": "落雪"}], ensure_ascii=False), encoding="utf-8")
            st = self._correction_events(f"correction_lm=ngram;dictionary={terms};parallel_workers=2;")
            self.assertEqual(st["correction_scorer"], "ngram")
            off = self._correction_events(f"correction_lm=ngram;dictionary={terms};correction_share_asr=0;")
            self.assertEqual(off["correction_scorer"], "ngram")

    def test_retired_llm_scorer_runs_the_ngram_and_warns(self) -> None:
        """correction_lm=lfm (or llm): the n-gram corrects, the init warning names llm_context."""
        st = self._correction_events("correction_lm=lfm;")
        self.assertEqual(st["correction_scorer"], "ngram")
        self.assertIn("correction_llm_retired", self._warnings)

    def _correction_events(self, extra: str) -> dict:
        import json

        import test_refactor_r1 as t
        from sherpa_embed_asr.audio_io import read_wav
        from sherpa_embed_asr.native_engine import _CALLBACK

        finals, corrections = [], []

        def cb(ev, _ud):
            e = ev.contents
            if e.type == 2:
                finals.append(((e.text or b"").decode(), e.t0_unix))
            elif e.type == 11:
                corrections.append({"text": (e.text or b"").decode(), "original": (e.raw_text or b"").decode(),
                                    "applied": e.correction_applied, "prob": e.correction_prob,
                                    "options": (e.correction_options or b"").decode(), "t0": e.t0_unix})

        keep = _CALLBACK(cb)
        lib = t._lib()
        lib.asr_engine_set_callback.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_void_p]
        lib.asr_engine_stats_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
        # every token below -0.001 is "low": the final is certainly examined
        h = t._engine(lib, "parallel_workers=1;emit_partials=0;correction_suggest=1;llm_low_logprob=-0.001;" + extra,
                      False)
        try:
            self.assertEqual(lib.asr_engine_is_ready(h), 1, lib.asr_engine_last_error(h))
            warn = (lib.asr_engine_last_error(h) or b"").decode()
            self._warnings = warn
            if "correction_unavailable" in warn:
                self.skipTest(warn)  # no configs/seibunka_ngram.bin
            lib.asr_engine_set_callback(h, keep, None)
            pcm, _ = read_wav(WAV)
            t._push(lib, h, pcm)
            buf = ctypes.create_string_buffer(2048)
            deadline = time.time() + 120
            while time.time() < deadline:
                lib.asr_engine_stats_json(h, buf, len(buf))
                st = json.loads(buf.value)
                if st["correction_pending"] == 0 and finals:
                    break
                time.sleep(0.1)
            self.assertEqual(st["correction_pending"], 0)
            self.assertTrue(finals, "no final")
            self.assertTrue(corrections, "no correction event")
            self.assertEqual(st["correction_applied"] + st["correction_suggested"], len(corrections))
            texts = {f[0] for f in finals}
            starts = {f[1] for f in finals}
            for c in corrections:
                self.assertIn(c["original"], texts)  # tied to a final (by text and t0_unix)
                self.assertIn(c["t0"], starts)
                self.assertNotEqual(c["text"], c["original"])
                self.assertIn(c["applied"], (0, 1))
                if c["options"]:
                    opts = json.loads(c["options"])
                    self.assertAlmostEqual(sum(o["prob"] for o in opts), 1.0, places=3)
            applied = [c for c in corrections if c["applied"]]
            if applied:  # an applied correction is already in the exports
                out = ctypes.create_string_buffer(1 << 16)
                lib.asr_engine_export.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
                                                             ctypes.c_int32]
                lib.asr_engine_export(h, b"txt", out, len(out))
                self.assertIn(applied[-1]["text"], out.value.decode())
            return st
        finally:
            lib.asr_engine_destroy(h)

    def test_polish_is_retired(self) -> None:
        """polish_level is accepted and ignored: no POLISHED event, a warning, the ABI stays (always off)."""
        import test_refactor_r1 as t
        from sherpa_embed_asr.audio_io import read_wav
        from sherpa_embed_asr.native_engine import _AsrConfig, _CALLBACK

        types = []
        keep = _CALLBACK(lambda ev, _ud: types.append(ev.contents.type))
        lib = t._lib()
        lib.asr_engine_set_callback.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_void_p]
        lib.asr_polish_request.restype = ctypes.c_int
        lib.asr_polish_request.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p]
        self.assertEqual(lib.asr_polish_available(), 0)
        cfg = _AsrConfig()
        lib.asr_config_init_defaults(ctypes.byref(cfg))
        cfg.polish_level = 1  # keba
        h = lib.asr_engine_create_ex(ctypes.byref(cfg), f"root={REPO};parallel_workers=1;emit_partials=0".encode())
        try:
            self.assertIn("polish_retired", (lib.asr_engine_last_error(h) or b"").decode())
            lib.asr_engine_set_callback(h, keep, None)
            pcm, _ = read_wav(WAV)
            t._push(lib, h, pcm)
            self.assertIn(2, types)      # finals
            self.assertNotIn(4, types)   # ASR_EVENT_POLISHED (reserved)
            self.assertEqual(lib.asr_polish_request(h, 1, "テスト".encode()), -1)
        finally:
            lib.asr_engine_destroy(h)


if __name__ == "__main__":
    unittest.main()
