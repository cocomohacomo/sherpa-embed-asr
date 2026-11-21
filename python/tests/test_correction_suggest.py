"""Context correction and polish end to end.

* correction_suggest: re-decode + choice -> ASR_EVENT_CORRECTION, applied or
  suggested; the light scorer (character n-gram, the default,
  docs/LIGHT_CORRECTION.md) and in-process LFM2.5 (correction_lm=lfm,
  docs/LFM_CORRECTION.md; skipped without llama.cpp or the pruned model).
* polish: fake_llama_server.py stands in for llama-server (same CLI and
  HTTP API); echo mode needs no model.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path

from native_build import has_sherpa, library

REPO = Path(__file__).resolve().parents[2]
ASR = REPO / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/tokens.txt"
WAV = REPO / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/test_wavs/1.wav"
LFM = REPO / "models/lfm/LFM2.5-230M-ja-Q8_0.gguf"
LLM = REPO / "models/llm/llm-jp-3-150m-Q8_0.gguf"


def _built_with_llama() -> bool:
    """the native build links llama.cpp (LLAMA_CPP_ROOT given to cmake)"""
    for d in ("build", "build-dist"):
        cache = REPO / d / "CMakeCache.txt"
        if cache.is_file():
            for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("LLAMA_CPP_ROOT:PATH="):
                    return bool(line.split("=", 1)[1].strip())
    return False


@unittest.skipUnless(library() is not None and has_sherpa() and ASR.is_file(),
                     "native build with sherpa-onnx and the JA models required")
class CorrectionSuggestTests(unittest.TestCase):
    def test_choice_correction_events(self) -> None:
        """Default context correction: the LLM (llm-jp-3-150m) when llama.cpp and the model are there,
        else the light one (n-gram) takes over by itself."""
        st = self._correction_events("")
        self.assertEqual(st["correction_scorer"], "llm" if LLM.is_file() and _built_with_llama() else "ngram")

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

    def test_choice_correction_events_lfm(self) -> None:
        """Another GGUF as the LLM (LFM2.5; correction_lm=lfm is the older name of llm)."""
        if not LFM.is_file() or not _built_with_llama():
            self.skipTest("models/lfm/LFM2.5-230M-ja-Q8_0.gguf or llama.cpp missing")
        st = self._correction_events(f"correction_lm=lfm;correction_model={LFM};")
        self.assertEqual(st["correction_scorer"], "llm")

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
            if "correction_unavailable" in warn:
                self.skipTest(warn)  # built without LLAMA_CPP_ROOT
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

    @unittest.skipUnless(os.name == "posix", "POSIX launcher for fake_llama_server.py")
    def test_polish_runs_on_the_shared_worker(self) -> None:
        import test_refactor_r1 as t
        from sherpa_embed_asr.audio_io import read_wav
        from sherpa_embed_asr.native_engine import _AsrConfig, _CALLBACK

        tmp = Path(tempfile.mkdtemp())
        server = tmp / "llama-server"
        text = Path(__file__).with_name("fake_llama_server.py").read_text(encoding="utf-8")
        server.write_text(text.replace("#!/usr/bin/env python3", f"#!{sys.executable}", 1), encoding="utf-8")
        server.chmod(server.stat().st_mode | stat.S_IEXEC)
        model = tmp / "polish.gguf"
        model.write_bytes(b"GGUF")
        env = {"ASR_LLAMA_SERVER": str(server), "ASR_POLISH_GGUF": str(model), "FAKE_LLM_MODE": "echo"}
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        finals, polished = [], []

        def cb(ev, _ud):
            e = ev.contents
            if e.type == 2:
                finals.append((e.text or b"").decode())
            elif e.type == 4:
                polished.append(((e.text or b"").decode(), (e.raw_text or b"").decode()))

        keep = _CALLBACK(cb)
        lib = t._lib()
        lib.asr_engine_set_callback.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_void_p]
        cfg = _AsrConfig()
        lib.asr_config_init_defaults(ctypes.byref(cfg))
        cfg.polish_level = 1  # keba
        h = lib.asr_engine_create_ex(ctypes.byref(cfg), f"root={REPO};parallel_workers=1;emit_partials=0".encode())
        try:
            lib.asr_engine_set_callback(h, keep, None)
            pcm, _ = read_wav(WAV)
            t._push(lib, h, pcm)
            deadline = time.time() + 60
            while len(polished) < len(finals) and time.time() < deadline:
                time.sleep(0.2)
            self.assertTrue(finals)
            self.assertEqual(len(polished), len(finals))
            self.assertEqual({p[1] for p in polished}, set(finals))  # raw_text = the polished input
        finally:
            lib.asr_engine_destroy(h)
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
