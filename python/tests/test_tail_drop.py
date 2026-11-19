"""The partial showed a phrase the final lost: the decoder drops the last
phrase of a final (no token for its last 1.7 s of speech). The deletion guard
(``asr_redecode_gap_sec``, default 1.2) decodes such a final again
(docs/CER_TARGET.md §3).

The clip is meet03 94.2-100.09 s of the synthetic JVNV meeting set
(scripts/make_ja_meeting_jvnv.py): 「このリゾートホテルのプールは本当に心地よい
水の温度もちょうどいいし」, of which a single decode keeps the first clause only."""

from __future__ import annotations

import ctypes
import unittest
from pathlib import Path

import numpy as np

from native_build import has_sherpa, library
from test_refactor_r1 import ASR, _engine, _lib

REPO = Path(__file__).resolve().parents[2]
MEET = REPO / ".cache" / "eval" / "ja_meet" / "meet03.wav"
HAVE = library() is not None and has_sherpa() and ASR.is_file() and MEET.is_file()


def _texts(options: str) -> list[str]:
    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.native_engine import _CALLBACK, _AsrEvent

    lib = _lib()
    lib.asr_engine_set_callback.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_void_p]
    x, _ = read_wav(MEET)
    seg = x[int(94.2 * 16000): int(100.09 * 16000)].astype("float32")
    pcm = np.concatenate([np.zeros(8000, np.float32), seg, np.zeros(16000, np.float32)])
    h = _engine(lib, "parallel_workers=1;emit_partials=0;seibunka=0;correction_suggest=0;" + options, True)
    out: list[str] = []

    def cb(ev, _ud):
        e = ctypes.cast(ev, ctypes.POINTER(_AsrEvent)).contents
        if e.type == 2:
            out.append((e.text or b"").decode("utf-8"))

    c = _CALLBACK(cb)
    lib.asr_engine_set_callback(h, c, None)
    for i in range(0, pcm.size, 1600):
        chunk = np.ascontiguousarray(pcm[i: i + 1600])
        lib.asr_engine_push_pcm(h, chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(chunk))
    lib.asr_engine_flush(h)
    lib.asr_engine_destroy(h)
    return out


@unittest.skipUnless(HAVE, "needs the built library, the Zipformer model and .cache/eval/ja_meet")
class TailDropTest(unittest.TestCase):
    def test_dropped_tail_comes_back(self) -> None:
        self.assertNotIn("温度", "".join(_texts("asr_redecode_gap_sec=0;asr_hole_sec=0")))  # the bug, guard off
        text = "".join(_texts(""))
        self.assertIn("リゾートホテル", text)
        self.assertIn("水の温度", text)


if __name__ == "__main__":
    unittest.main()
