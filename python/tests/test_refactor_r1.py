"""R1 refactor fixes (docs/REFACTOR_PLAN.md) through the C ABI.

* strict, locale-independent numeric options (B11) — ABI shell is enough
* asr_engine_is_ready / asr_event_struct_size (B9)
* mutating calls from inside the event callback are rejected (B8)
* Reset clears the window-embedding cache (B2): after flush, a second
  recording gets exactly the cache hits a fresh engine gets
"""

from __future__ import annotations

import ctypes
import json
import unittest
from pathlib import Path

import numpy as np

from native_build import has_sherpa, library, load_library

REPO = Path(__file__).resolve().parents[2]
ASR = REPO / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/tokens.txt"
EMB = REPO / "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
WAV_A = REPO / "testdata/fixtures/ja_meeting_synth_16k.wav"
WAV_B = REPO / "testdata/fixtures/multi_spk_synth_16k.wav"
HAVE_MODELS = library() is not None and has_sherpa() and ASR.is_file()


def _lib() -> ctypes.CDLL:
    from sherpa_embed_asr.native_engine import _AsrConfig

    lib = load_library()
    lib.asr_options_dump.restype = ctypes.c_int
    lib.asr_options_dump.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
    lib.asr_config_init_defaults.argtypes = [ctypes.POINTER(_AsrConfig)]
    lib.asr_engine_create_ex.restype = ctypes.c_void_p
    lib.asr_engine_create_ex.argtypes = [ctypes.POINTER(_AsrConfig), ctypes.c_char_p]
    lib.asr_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.asr_engine_is_ready.restype = ctypes.c_int
    lib.asr_engine_is_ready.argtypes = [ctypes.c_void_p]
    lib.asr_event_struct_size.restype = ctypes.c_int32
    lib.asr_engine_last_error.restype = ctypes.c_char_p
    lib.asr_engine_last_error.argtypes = [ctypes.c_void_p]
    lib.asr_engine_push_pcm.restype = ctypes.c_int
    lib.asr_engine_push_pcm.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
    lib.asr_engine_flush.argtypes = [ctypes.c_void_p]
    lib.asr_engine_transcript_clear.argtypes = [ctypes.c_void_p]
    lib.asr_engine_transcript_clear.restype = None
    lib.asr_diarization_set_soft_cap.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.asr_diarization_set_soft_cap.restype = None
    lib.asr_engine_stats_json.restype = ctypes.c_int
    lib.asr_engine_stats_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
    return lib


def _engine(lib, options: str, diarization: bool, root: Path = REPO):
    from sherpa_embed_asr.native_engine import _AsrConfig

    cfg = _AsrConfig()
    lib.asr_config_init_defaults(ctypes.byref(cfg))
    cfg.enable_diarization = 1 if diarization else 0
    return lib.asr_engine_create_ex(ctypes.byref(cfg), f"root={root};{options}".encode())


def _push(lib, h, pcm: np.ndarray) -> None:
    pcm = np.ascontiguousarray(pcm, dtype=np.float32)
    for i in range(0, pcm.size, 1600):
        part = pcm[i: i + 1600]
        lib.asr_engine_push_pcm(h, part.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), part.size)
    lib.asr_engine_flush(h)


def _hits(lib, h) -> int:
    buf = ctypes.create_string_buffer(8192)
    lib.asr_engine_stats_json(h, buf, len(buf))
    return int(json.loads(buf.value)["embed_cache_hits"])


@unittest.skipIf(library() is None, "native library not built")
class OptionParseTests(unittest.TestCase):
    def test_bad_numbers_keep_defaults_and_are_reported(self) -> None:
        lib = _lib()
        buf = ctypes.create_string_buffer(65536)
        n = lib.asr_options_dump(None, b"vad_threshold=abc;partial_interval_sec=0,5;parallel_workers=2", buf, len(buf))
        self.assertGreater(n, 0)
        d = json.loads(buf.value)
        self.assertAlmostEqual(float(d["vad_threshold"]), 0.25, places=5)  # not 0 (atof)
        self.assertAlmostEqual(float(d["partial_interval_sec"]), 0.2, places=5)
        self.assertEqual(d["parallel_workers"], "2")
        self.assertIn("vad_threshold=abc(not a number)", d["_unknown"])
        self.assertIn("partial_interval_sec=0,5(not a number)", d["_unknown"])

    def test_event_struct_size_matches_python_mirror(self) -> None:
        from sherpa_embed_asr.native_engine import _AsrEvent

        self.assertEqual(_lib().asr_event_struct_size(), ctypes.sizeof(_AsrEvent))

    def test_not_ready_without_models(self) -> None:
        lib = _lib()
        h = _engine(lib, "", False, root=Path("/nonexistent-root"))
        try:
            self.assertTrue(h)
            self.assertEqual(lib.asr_engine_is_ready(h), 0)
            self.assertTrue(lib.asr_engine_last_error(h))
        finally:
            lib.asr_engine_destroy(h)


@unittest.skipUnless(HAVE_MODELS, "native build with sherpa-onnx and the JA models required")
class EngineTests(unittest.TestCase):
    def test_callback_reentry_is_rejected(self) -> None:
        from sherpa_embed_asr.audio_io import read_wav
        from sherpa_embed_asr.native_engine import _CALLBACK

        lib = _lib()
        h = _engine(lib, "parallel_workers=1;emit_partials=0", False)
        self.assertEqual(lib.asr_engine_is_ready(h), 1)
        seen: list = []
        one = (ctypes.c_float * 1)(0.0)

        def cb(_ev, _ud):
            if not seen:
                # void calls first: their only answer is the last error
                lib.asr_engine_transcript_clear(h)
                seen.append(lib.asr_engine_last_error(h))
                lib.asr_diarization_set_soft_cap(h, 3)
                seen.append((lib.asr_engine_push_pcm(h, one, 1), lib.asr_engine_last_error(h)))

        keep = _CALLBACK(cb)
        lib.asr_engine_set_callback.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_void_p]
        lib.asr_engine_set_callback(h, keep, None)
        try:
            pcm, _sr = read_wav(REPO / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/test_wavs/1.wav")
            _push(lib, h, pcm)
            self.assertTrue(seen, "no event")
            self.assertIn(b"event callback", seen[0])  # transcript_clear rejected too
            rc, err = seen[1]
            self.assertEqual(rc, -1)
            self.assertIn(b"event callback", err)
        finally:
            lib.asr_engine_destroy(h)

    @unittest.skipUnless(EMB.is_file(), "speaker embedding model required")
    def test_reset_clears_embedding_cache(self) -> None:
        from sherpa_embed_asr.audio_io import read_wav

        lib = _lib()
        a, _ = read_wav(WAV_A)
        b, _ = read_wav(WAV_B)
        n = min(a.size, b.size)  # same stream positions for both recordings
        a, b = a[:n], b[:n]
        opts = "parallel_workers=1;emit_partials=0;relabel_on_flush=0"
        fresh = _engine(lib, opts, True)
        reused = _engine(lib, opts, True)
        try:
            _push(lib, fresh, b)
            want = _hits(lib, fresh)
            _push(lib, reused, a)  # flush → Reset: stream clock back at 0
            before = _hits(lib, reused)
            _push(lib, reused, b)
            self.assertEqual(_hits(lib, reused) - before, want,
                             "cache hits from the previous recording leaked into the next")
        finally:
            lib.asr_engine_destroy(fresh)
            lib.asr_engine_destroy(reused)


if __name__ == "__main__":
    unittest.main()
