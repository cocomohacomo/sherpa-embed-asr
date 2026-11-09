"""Correction suggestions end to end (option correction_suggest, REFACTOR C1).

The engine starts fake_llama_server.py as its llama-server (same CLI and
HTTP API), marks low-confidence characters of a final and emits
ASR_EVENT_CORRECTION from the background worker; the final itself is never
changed. Echo mode needs no model.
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


@unittest.skipUnless(library() is not None and has_sherpa() and ASR.is_file() and os.name == "posix",
                     "native build with sherpa-onnx and the JA models required (POSIX launcher)")
class CorrectionSuggestTests(unittest.TestCase):
    def test_suggestion_event_without_changing_the_final(self) -> None:
        import test_refactor_r1 as t
        from sherpa_embed_asr.audio_io import read_wav
        from sherpa_embed_asr.native_engine import _CALLBACK

        tmp = Path(tempfile.mkdtemp())
        server = tmp / "llama-server"
        shutil.copy(Path(__file__).with_name("fake_llama_server.py"), server)
        text = server.read_text(encoding="utf-8").replace("#!/usr/bin/env python3", f"#!{sys.executable}", 1)
        server.write_text(text, encoding="utf-8")
        server.chmod(server.stat().st_mode | stat.S_IEXEC)
        model = tmp / "dummy.gguf"
        model.write_bytes(b"GGUF")
        env = {"ASR_LLAMA_SERVER": str(server), "ASR_CORRECTION_GGUF": str(model), "FAKE_LLM_MODE": "echo"}
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        finals, suggestions = [], []

        def cb(ev, _ud):
            e = ev.contents
            if e.type == 2:
                finals.append((e.raw_text or b"").decode())
            elif e.type == 11:
                suggestions.append(((e.raw_text or b"").decode(), (e.text or b"").decode(), e.turn_index))

        keep = _CALLBACK(cb)
        lib = t._lib()
        lib.asr_engine_set_callback.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_void_p]
        # every token below -0.001 is "low": the whole final gets marked
        h = t._engine(lib, "parallel_workers=1;emit_partials=0;correction_suggest=1;llm_low_logprob=-0.001", False)
        try:
            self.assertEqual(lib.asr_engine_is_ready(h), 1, lib.asr_engine_last_error(h))
            lib.asr_engine_set_callback(h, keep, None)
            pcm, _ = read_wav(WAV)
            t._push(lib, h, pcm)
            deadline = time.time() + 60
            while not suggestions and time.time() < deadline:
                time.sleep(0.2)
            self.assertTrue(finals, "no final")
            self.assertTrue(suggestions, "no correction event")
            original, suggestion, sid = suggestions[0]
            self.assertIn(original, finals)       # tied to a final, which is unchanged
            self.assertIn("〇", suggestion)        # echo server changed the marked span
            self.assertEqual(len(suggestion), len(original))
            self.assertGreaterEqual(sid, 1)
        finally:
            lib.asr_engine_destroy(h)
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            shutil.rmtree(tmp, ignore_errors=True)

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
