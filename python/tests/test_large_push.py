"""A push larger than the ring (R-04) must give the same finals as 1 s live
pushes: the engine feeds it in 1 s pieces, so no audio the VAD has not read
and no history a final needs is trimmed. Covers pushes below, at and above
Capacity() and 2 * Capacity(), a huge push on top of held history and one
that starts mid-utterance. Needs .cache/eval/ja_meet_tight (see
test_chunk_boundary)."""

from __future__ import annotations

import ctypes
import re
import unittest

import numpy as np

from test_chunk_boundary import HAVE, MEET
from test_refactor_r1 import _engine, _lib

SR = 16000


def _run(plan: list[int]) -> list[tuple[str, float, float]]:
    """plan: push sizes in samples; the rest of the audio goes in one push."""
    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.native_engine import _CALLBACK, _AsrEvent

    lib = _lib()
    lib.asr_engine_set_callback.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_void_p]
    x, _ = read_wav(MEET)
    pcm = np.ascontiguousarray(x[: 80 * SR].astype("float32"))
    h = _engine(lib, "parallel_workers=1;emit_partials=0;seibunka=0;correction_suggest=0", True)
    out: list[tuple[str, float, float]] = []

    def cb(ev, _ud):
        e = ctypes.cast(ev, ctypes.POINTER(_AsrEvent)).contents
        if e.type == 2:
            out.append(((e.text or b"").decode("utf-8"), round(e.t0_sec, 2), round(e.t1_sec, 2)))

    c = _CALLBACK(cb)
    lib.asr_engine_set_callback(h, c, None)
    at = 0
    for n in plan + [pcm.size]:
        part = np.ascontiguousarray(pcm[at: at + n])
        if part.size:
            lib.asr_engine_push_pcm(h, part.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), part.size)
        at += part.size
    lib.asr_engine_flush(h)
    lib.asr_engine_destroy(h)
    return out


def _text(finals) -> str:
    return re.sub(r"[、。？！\s]", "", "".join(t for t, _, _ in finals))


def _key(finals):
    return [(_text([f]), a, b) for f in finals for a, b in [f[1:]]]


@unittest.skipUnless(HAVE, "needs the built library, the Zipformer model and .cache/eval/ja_meet_tight")
class LargePushTest(unittest.TestCase):
    """The engine feeds a large push in 1 s pieces from the push's own start,
    so it must match 1 s live pushes from that same point exactly (text, cut
    times). Live pushes on another grid differ slightly anyway (0.5 s vs 1 s:
    one character), so the reference always shares the grid."""

    def test_large_pushes_match_live_pushes_on_the_same_grid(self) -> None:
        cases = {
            # whole 80 s (> 2 * Capacity() = 46 s at the defaults)
            "whole": ([], []),
            # about Capacity() and 2 * Capacity() each
            "cap": ([23 * SR, 23 * SR], []),
            "2cap": ([46 * SR], []),
            # one huge push on top of 30 s of held history
            "after_history": ([SR] * 30, [SR] * 30),
            # huge push starting mid-utterance, off the 1 s grid
            "mid_utterance": ([SR] * 12 + [SR // 3], [SR] * 12 + [SR // 3]),
        }
        for name, (plan, head) in cases.items():
            with self.subTest(name):
                live = _run(head + [SR] * 80)
                self.assertEqual(_key(_run(plan)), _key(live))
                self.assertGreater(len(live), 5)


if __name__ == "__main__":
    unittest.main()
