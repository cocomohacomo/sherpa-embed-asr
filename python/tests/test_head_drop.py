"""The decoder drops the first phrase of a long final (a hole at its start):
``asr_head_gap_sec`` decodes that head alone and puts it in front (CER_TARGET.md §3).

The clip is synthetic speech (scripts/make_synth_fixtures.py): its second final
begins with 「点検のため停止中です。」, which the single decode of the whole final loses,
as first seen in a real meeting."""

from __future__ import annotations

import ctypes
import unittest
from pathlib import Path

from native_build import has_sherpa, library
from test_refactor_r1 import ASR, _engine, _lib

HAVE_MODELS = library() is not None and has_sherpa() and ASR.is_file()
WAV = Path(__file__).parent / "data" / "head_drop_12s.wav"


def _texts(options: str) -> list[str]:
    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.native_engine import _CALLBACK, _AsrEvent

    lib = _lib()
    lib.asr_engine_set_callback.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_void_p]
    pcm, _ = read_wav(WAV)
    h = _engine(lib, "parallel_workers=1;emit_partials=0;seibunka=0;correction_suggest=0;" + options, True)
    out: list[str] = []

    def cb(ev, _ud):
        e = ctypes.cast(ev, ctypes.POINTER(_AsrEvent)).contents
        if e.type == 2:
            out.append((e.text or b"").decode("utf-8"))

    c = _CALLBACK(cb)
    lib.asr_engine_set_callback(h, c, None)
    for i in range(0, pcm.size, 1600):
        chunk = pcm[i: i + 1600].astype("float32")
        lib.asr_engine_push_pcm(h, chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(chunk))
    lib.asr_engine_flush(h)
    lib.asr_engine_destroy(h)
    return out


@unittest.skipUnless(HAVE_MODELS, "needs the built library and the Zipformer model")
class HeadDropTest(unittest.TestCase):
    def test_dropped_head_comes_back(self) -> None:
        self.assertNotIn("点検のため", "".join(_texts("asr_head_gap_sec=0;asr_hole_sec=0")))  # the bug, guard off
        text = "".join(_texts(""))
        self.assertIn("点検のため", text)
        self.assertIn("それ以外の皆さん", text)
        self.assertEqual(text.count("それ以外"), 1)

    def test_hole_restore_alone_keeps_words_whole(self) -> None:
        # head guard off: the hole re-decode finds the same phrase; the stray
        # 「そ」 the decoder left before it belongs to 「それ以外」 after it
        text = "".join(_texts("asr_head_gap_sec=0"))
        self.assertIn("点検のため", text)
        self.assertIn("それ以外の皆さん", text)

    def test_speaker_split_keeps_the_text(self) -> None:
        # asr_speaker_split_sec decodes per speaker piece: the same words come out
        text = "".join(_texts("asr_speaker_split_sec=1.5"))
        self.assertIn("点検のため", text)
        self.assertIn("それ以外の皆さん", text)
        self.assertEqual(text.count("それ以外"), 1)


if __name__ == "__main__":
    unittest.main()
