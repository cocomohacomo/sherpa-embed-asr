"""正文化 in the C++ engine (docs/SEIBUNKA.md §6): default on, follows the finals.

The scorer is the character n-gram in configs/ (docs/SEIBUNKA_TINY.md); needs
models/seibunka/kana_kanji.tsv (scripts/fetch_text_assets.py --only seibunka),
skipped otherwise (then 正文化 stays off without a warning). The LFM2.5 scorer
(seibunka_lm= empty) needs a library built with LLAMA_CPP_ROOT and the
vocabulary-pruned model.
"""

from __future__ import annotations

import ctypes
import json
import os
import time
import unittest
from pathlib import Path

from native_build import has_sherpa, library

REPO = Path(__file__).resolve().parents[2]
ASR = REPO / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/tokens.txt"
WAV = REPO / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/test_wavs/1.wav"
LFM = REPO / "models/lfm/LFM2.5-230M-ja-Q8_0.gguf"
TABLE = REPO / "models/seibunka/kana_kanji.tsv"


@unittest.skipUnless(library() is not None and has_sherpa() and ASR.is_file() and os.name == "posix",
                     "native build with sherpa-onnx and the JA models required")
class SeibunkaNativeTests(unittest.TestCase):
    def _run(self, options: str):
        import test_refactor_r1 as t
        from sherpa_embed_asr.audio_io import read_wav
        from sherpa_embed_asr.native_engine import _CALLBACK

        finals, normalized = [], []

        def cb(ev, _ud):
            e = ev.contents
            if e.type == 2:
                finals.append(((e.text or b"").decode(), e.t0_unix))
            elif e.type == 12:
                normalized.append({"text": (e.text or b"").decode(), "raw": (e.raw_text or b"").decode(),
                                   "edits": (e.correction_options or b"").decode(), "t0": e.t0_unix})

        keep = _CALLBACK(cb)
        lib = t._lib()
        lib.asr_engine_set_callback.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_void_p]
        lib.asr_engine_stats_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
        lib.asr_engine_export.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
        h = t._engine(lib, "parallel_workers=1;emit_partials=0;" + options, False)
        try:
            self.assertEqual(lib.asr_engine_is_ready(h), 1, lib.asr_engine_last_error(h))
            lib.asr_engine_set_callback(h, keep, None)
            pcm, _ = read_wav(WAV)
            t._push(lib, h, pcm)
            buf = ctypes.create_string_buffer(2048)
            deadline = time.time() + 120
            st = {}
            while time.time() < deadline:
                lib.asr_engine_stats_json(h, buf, len(buf))
                st = json.loads(buf.value)
                if st["correction_pending"] == 0:
                    break
                time.sleep(0.1)
            out = ctypes.create_string_buffer(1 << 16)
            lib.asr_engine_export(h, b"txt", out, len(out))
            return finals, normalized, st, out.value.decode()
        finally:
            lib.asr_engine_destroy(h)
            del keep

    @unittest.skipUnless(TABLE.is_file(), "kana_kanji.tsv required")
    def test_default_on_follows_every_final(self) -> None:
        finals, normalized, st, txt = self._run("")
        self.assertEqual(st.get("seibunka_scorer"), "ngram")      # no llama.cpp needed
        self.assertTrue(finals)
        self.assertEqual(len(normalized), len(finals))           # one 正文 per final
        self.assertEqual(st["seibunka_normalized"], len(finals))
        self.assertEqual({n["raw"] for n in normalized}, {f[0] for f in finals})
        for n in normalized:
            edits = json.loads(n["edits"])
            self.assertEqual(set(edits), {"applied", "suggestions"})
            for ed in edits["applied"]:                          # every applied edit is in the text
                self.assertIn(ed["to"], n["text"])
                self.assertIn(ed["from"], n["raw"])
        for n in normalized:                                     # exports show the 正文
            if n["text"]:
                self.assertIn(n["text"], txt)

    @unittest.skipUnless(LFM.is_file() and TABLE.is_file(), "LFM2.5 ja model and kana_kanji.tsv required")
    def test_lfm_scorer_still_works(self) -> None:
        finals, normalized, st, _ = self._run("seibunka_lm=")
        if not st.get("seibunka_active"):
            self.skipTest("library built without llama.cpp")
        self.assertEqual(st.get("seibunka_scorer"), "lfm")
        self.assertEqual(len(normalized), len(finals))

    def test_off_emits_nothing(self) -> None:
        finals, normalized, st, _ = self._run("seibunka=0")
        self.assertTrue(finals)
        self.assertEqual(normalized, [])
        self.assertEqual(st.get("seibunka_normalized", 0), 0)


if __name__ == "__main__":
    unittest.main()
