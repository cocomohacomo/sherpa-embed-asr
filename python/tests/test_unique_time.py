"""Unique timestamps across reset / flush (docs/REFACTOR_REPORT.md, A3).

Two recordings through one engine with a flush between them (speakers kept):
event t0_unix / t1_unix never go back or overlap, the transcript continues on
the session axis instead of restarting at 0 (so do the event times, the
library default continuous_time=1, test_continuous_time.py), and label_speaker
on the second recording does not touch pieces of the first.
"""

from __future__ import annotations

import ctypes
import json
import time
import unittest
from pathlib import Path

from native_build import has_sherpa, library
from sherpa_embed_asr.install_root import asr_model_dir

REPO = Path(__file__).resolve().parents[2]
ASR = asr_model_dir(REPO) / "tokens.txt"
EMB = REPO / "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
WAV_A = REPO / "testdata/fixtures/ja_meeting_synth_16k.wav"
WAV_B = REPO / "testdata/fixtures/multi_spk_synth_16k.wav"


@unittest.skipUnless(library() is not None and has_sherpa() and ASR.is_file() and EMB.is_file(),
                     "native build with sherpa-onnx, the JA models and the speaker model required")
class UniqueTimeTests(unittest.TestCase):
    def test_streams_do_not_overlap(self) -> None:
        import test_refactor_r1 as t
        from sherpa_embed_asr.audio_io import read_wav
        from sherpa_embed_asr.native_engine import _CALLBACK

        lib = t._lib()
        lib.asr_engine_export.restype = ctypes.c_int
        lib.asr_engine_export.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
        lib.asr_engine_label_speaker.restype = ctypes.c_int
        lib.asr_engine_label_speaker.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double,
                                                 ctypes.c_char_p, ctypes.c_char_p]
        finals: list[tuple[int, float, float, float, float]] = []
        relabels: list[tuple[float, float]] = []
        stream = [0]

        def cb(ev, _ud):
            e = ev.contents
            if e.type == 2:
                finals.append((stream[0], e.t0_sec, e.t1_sec, e.t0_unix, e.t1_unix))
            elif e.type == 9:
                relabels.append((e.t0_unix, e.t1_unix))

        keep = _CALLBACK(cb)
        lib.asr_engine_set_callback.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_void_p]
        h = t._engine(lib, "parallel_workers=1;emit_partials=0;relabel_on_flush=0", True)
        lib.asr_engine_set_callback(h, keep, None)
        try:
            before = time.time()
            a, _ = read_wav(WAV_A)
            t._push(lib, h, a)  # flush → reset; speakers kept
            stream[0] = 1
            b, _ = read_wav(WAV_B)
            t._push(lib, h, b)
            fa = [f for f in finals if f[0] == 0]
            fb = [f for f in finals if f[0] == 1]
            self.assertTrue(fa and fb, "no finals")
            # event times go on across the flush (continuous_time, B13): B on
            # the session axis right after A (streaming a file runs ahead of
            # the wall clock, so A's end decides); unique time does not go back:
            # B starts at least A's length after A's first sample
            self.assertGreaterEqual(fb[0][1], a.size / 16000 - 1e-3)
            self.assertLessEqual(fb[-1][2], (a.size + b.size) / 16000 + 1.0)
            for f in finals:  # t0_unix = epoch + event time, one epoch for both
                self.assertAlmostEqual(f[3] - f[1], fa[0][3] - fa[0][1], places=3)
            self.assertGreaterEqual(fb[0][3] - (fa[0][3] - fa[0][1]), a.size / 16000 - 1e-3)
            self.assertGreater(fa[0][3], before - 60)  # anchored to the system clock
            for prev, cur in zip(finals, finals[1:]):
                self.assertGreaterEqual(cur[3] + 1e-6, prev[3], "t0_unix went back")
            self.assertGreaterEqual(fb[0][3], fa[-1][4] - 1.0, "second recording overlaps the first")
            # transcript: session time keeps increasing
            buf = ctypes.create_string_buffer(1 << 20)
            lib.asr_engine_export(h, b"json", buf, len(buf))
            segs = json.loads(buf.value)["segments"]
            starts = [s["start"] for s in segs]
            self.assertEqual(starts, sorted(starts))
            self.assertGreaterEqual(segs[len(fa)]["start"], segs[len(fa) - 1]["end"] - 1.0)
            # label the first final of the second recording (its event times)
            relabels.clear()
            n = lib.asr_engine_label_speaker(h, fb[0][1], fb[0][2], b"spk_9", None)
            if n > 0:
                lo, hi = fb[0][3] - 1.0, fb[-1][4] + 1.0
                for r0, _r1 in relabels:
                    self.assertTrue(lo <= r0 <= hi, "label_speaker touched the first recording")
        finally:
            lib.asr_engine_destroy(h)


if __name__ == "__main__":
    unittest.main()
