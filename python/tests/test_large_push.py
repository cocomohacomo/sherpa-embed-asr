"""A push larger than the ring (R-04) must give the same finals as 1 s live
pushes: the engine feeds it in 1 s pieces, so no audio the VAD has not read
and no history a final needs is trimmed. Covers pushes below, at and above
Capacity() and 2 * Capacity(), a huge push on top of held history and one
that starts mid-utterance. Needs .cache/eval/ja_meet_tight (see
test_chunk_boundary)."""

from __future__ import annotations

import ctypes
import json
import re
import unittest

import numpy as np

from test_chunk_boundary import HAVE, MEET
from test_refactor_r1 import REPO, _engine, _lib

SR = 16000


def _run(plan: list[int], reset_after: int = 0, max_speech: float = 0.0) -> tuple[list[tuple[str, float, float]], dict]:
    """plan: push sizes in samples; the rest of the audio goes in one push.
    reset_after: reset the engine after that many samples (then restart at 0).
    Returns the finals (full text, unrounded times) and stats_json."""
    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.native_engine import _CALLBACK, _AsrEvent

    lib = _lib()
    lib.asr_engine_set_callback.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_void_p]
    x, _ = read_wav(MEET)
    pcm = np.ascontiguousarray(x[: 80 * SR].astype("float32"))
    opts = "parallel_workers=1;emit_partials=0;seibunka=0;correction_suggest=0"
    if max_speech:  # another ring capacity (longest utterance + pads + 2 s)
        from sherpa_embed_asr.native_engine import _AsrConfig

        cfg = _AsrConfig()
        lib.asr_config_init_defaults(ctypes.byref(cfg))
        cfg.enable_diarization = 1
        cfg.max_speech_sec = max_speech
        h = lib.asr_engine_create_ex(ctypes.byref(cfg), f"root={REPO};{opts}".encode())
    else:
        h = _engine(lib, opts, True)
    out: list[tuple[str, float, float]] = []

    def cb(ev, _ud):
        e = ctypes.cast(ev, ctypes.POINTER(_AsrEvent)).contents
        if e.type == 2:
            out.append(((e.text or b"").decode("utf-8"), e.t0_sec, e.t1_sec))

    c = _CALLBACK(cb)
    lib.asr_engine_set_callback(h, c, None)
    def push(part: np.ndarray) -> None:
        part = np.ascontiguousarray(part)
        rc = lib.asr_engine_push_pcm(h, part.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), part.size)
        assert rc == 0, f"push_pcm({part.size}) = {rc}"

    if reset_after:
        push(pcm[:reset_after])
        assert lib.asr_engine_reset(h) == 0
        out.clear()
    at = 0
    for n in plan + [pcm.size]:
        part = pcm[at: at + n]
        if part.size:
            push(part)
        at += part.size
    assert at == pcm.size
    assert lib.asr_engine_flush(h) == 0
    buf = ctypes.create_string_buffer(8192)
    assert 0 < lib.asr_engine_stats_json(h, buf, len(buf)) < len(buf)
    stats = json.loads(buf.value.decode())
    lib.asr_engine_destroy(h)
    return out, stats


def _text(finals) -> str:
    return re.sub(r"[、。？！\s]", "", "".join(t for t, _, _ in finals))


@unittest.skipUnless(HAVE, "needs the built library, the Zipformer model and .cache/eval/ja_meet_tight")
class LargePushTest(unittest.TestCase):
    """The engine feeds a large push in 1 s pieces from the push's own start,
    so it must match 1 s live pushes from that same point exactly (text, cut
    times). Live pushes on another grid differ slightly anyway (0.5 s vs 1 s:
    one character), so the reference always shares the grid."""

    def _check(self, got, live, stats) -> None:
        # full text with punctuation, unrounded cut times, every cut
        self.assertEqual(got, live)
        self.assertEqual(_text(got), _text(live))  # also normalised
        self.assertGreater(len(live), 5)
        # R-06: speech still open at the end is closed by flush up to the end
        self.assertAlmostEqual(live[-1][2], 80.0, delta=0.05)
        self.assertEqual(stats.get("vad_zero_padded"), 0)
        self.assertAlmostEqual(stats["audio_sec"], 80.0, delta=1.0)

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
                live, _ = _run(head + [SR] * 80)
                got, stats = _run(plan)
                self._check(got, live, stats)

    def test_other_ring_capacities(self) -> None:
        for max_speech in (5.0, 60.0):
            with self.subTest(max_speech=max_speech):
                live, _ = _run([SR] * 80, max_speech=max_speech)
                got, stats = _run([], max_speech=max_speech)
                self._check(got, live, stats)

    def test_huge_push_after_reset(self) -> None:
        # 20 s pushed then reset: the ring and VAD restart, the whole file in
        # one push then gives the same text as 1 s live pushes after reset
        live, _ = _run([SR] * 80, reset_after=20 * SR)
        got, stats = _run([], reset_after=20 * SR)
        # after a reset times continue on the wall clock (stream_offset_sec)
        self.assertEqual([t for t, _, _ in got], [t for t, _, _ in live])
        self.assertGreater(len(live), 5)
        self.assertEqual(stats.get("vad_zero_padded"), 0)
        off_g = got[0][1] - live[0][1]
        for (_, a0, b0), (_, a1, b1) in zip(got, live):
            self.assertAlmostEqual(a0 - a1, off_g, places=6)
            self.assertAlmostEqual(b0 - b1, off_g, places=6)

if __name__ == "__main__":
    unittest.main()
