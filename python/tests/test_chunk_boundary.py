"""Speech that starts in the same pushed chunk in which the VAD closes the
previous segment belongs to the next utterance (docs/CER_TARGET.md §3).

The engine used to start the next utterance at the end of that chunk: with an
early commit taking that point as its start, the speech before it was in no
final (ja_meet_tight meet04: 「本当に」 of 「本当にしつこいですね」 lost with
1 s chunks, and with it the head of the next piece). Needs the synthetic JVNV
meeting set (.cache/eval/ja_meet_tight, scripts/make_ja_meeting_jvnv.py)."""

from __future__ import annotations

import ctypes
import unittest
from pathlib import Path

import numpy as np

from native_build import has_sherpa, library
from test_refactor_r1 import ASR, _engine, _lib

REPO = Path(__file__).resolve().parents[2]
MEET = REPO / ".cache" / "eval" / "ja_meet_tight" / "meet04.wav"
HAVE = library() is not None and has_sherpa() and ASR.is_file() and MEET.is_file()


def _finals(options: str, chunk_sec: float) -> str:
    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.native_engine import _CALLBACK, _AsrEvent

    lib = _lib()
    lib.asr_engine_set_callback.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_void_p]
    x, _ = read_wav(MEET)
    pcm = x[int(60 * 16000): int(90 * 16000)].astype("float32")
    h = _engine(lib, "parallel_workers=1;emit_partials=0;seibunka=0;correction_suggest=0;" + options, True)
    out: list[str] = []

    def cb(ev, _ud):
        e = ctypes.cast(ev, ctypes.POINTER(_AsrEvent)).contents
        if e.type == 2:
            out.append((e.text or b"").decode("utf-8"))

    c = _CALLBACK(cb)
    lib.asr_engine_set_callback(h, c, None)
    step = int(chunk_sec * 16000)
    for i in range(0, pcm.size, step):
        chunk = np.ascontiguousarray(pcm[i: i + step])
        lib.asr_engine_push_pcm(h, chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(chunk))
    lib.asr_engine_flush(h)
    lib.asr_engine_destroy(h)
    return "".join(out)


@unittest.skipUnless(HAVE, "needs the built library, the Zipformer model and .cache/eval/ja_meet_tight")
class ChunkBoundaryTest(unittest.TestCase):
    def test_speech_starting_in_the_closing_chunk_is_kept(self) -> None:
        for chunk in (1.0, 0.5, 0.1):
            with self.subTest(chunk=chunk):
                text = _finals("", chunk)
                for mark in "、。？！":
                    text = text.replace(mark, "")
                self.assertIn("本当にしつこい", text)
                self.assertIn("やめてください", text)
                self.assertIn("文化人類学", text)
