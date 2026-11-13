"""REFACTOR B13: one time axis across reset / flush (``continuous_time``, docs/ENGINE.md).

With the library default (continuous_time=1) the second stream after a flush
goes on where the first one ended: event times, char times and the host's
times in the editing APIs are session times, so a final of an earlier stream
can still be named. reset_diarization (a new meeting) starts the next stream
at 0 again; t0_unix keeps increasing either way. continuous_time=0 keeps every
stream from 0 (the Python engine, NativeStreamingAsr's default).
"""

from __future__ import annotations

import ctypes
import json
import unittest

from native_build import has_sherpa, library
from test_refactor_r1 import ASR, _engine, _lib

HAVE_MODELS = library() is not None and has_sherpa() and ASR.is_file()
WAV = ASR.parent / "test_wavs" / "1.wav"


def _run(options: str, plan: list[str]) -> tuple[list[list[dict]], list[float], object, object]:
    """plan: 'push' (the wav + flush) | 'reset_diarization'. Finals per push,
    stream_offset_sec after each push, the library and the open engine."""
    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.native_engine import _CALLBACK, _AsrEvent

    lib = _lib()
    lib.asr_engine_set_callback.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_void_p]
    lib.asr_engine_reset_diarization.argtypes = [ctypes.c_void_p]
    pcm, _ = read_wav(WAV)
    h = _engine(lib, "parallel_workers=1;emit_partials=0;seibunka=0;correction_suggest=0;" + options, True)
    finals: list[list[dict]] = []
    offsets: list[float] = []

    def cb(ev, _ud):
        e = ctypes.cast(ev, ctypes.POINTER(_AsrEvent)).contents
        if e.type == 2:
            finals[-1].append({"t0": e.t0_sec, "t1": e.t1_sec, "s0": e.speech_t0_sec, "u0": e.t0_unix,
                               "c0": e.char_times[0] if e.char_count > 0 else None})

    keep = _CALLBACK(cb)
    lib.asr_engine_set_callback(h, keep, None)
    for step in plan:
        if step == "reset_diarization":
            lib.asr_engine_reset_diarization(h)
            continue
        finals.append([])
        import numpy as np

        x = np.ascontiguousarray(pcm, dtype=np.float32)
        for i in range(0, x.size, 1600):
            part = x[i: i + 1600]
            lib.asr_engine_push_pcm(h, part.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), part.size)
        buf = ctypes.create_string_buffer(8192)
        lib.asr_engine_stats_json(h, buf, len(buf))
        offsets.append(float(json.loads(buf.value)["stream_offset_sec"]))
        lib.asr_engine_flush(h)
    _run.keep = keep  # the callback must outlive the engine calls
    return finals, offsets, lib, h


@unittest.skipUnless(HAVE_MODELS, "native build with sherpa-onnx and the JA models required")
class ContinuousTimeTests(unittest.TestCase):
    def test_streams_share_one_axis_and_a_new_meeting_starts_at_zero(self) -> None:
        finals, offsets, lib, h = _run("", ["push", "push", "reset_diarization", "push"])
        try:
            a, b, c = finals
            self.assertTrue(a and b and c)
            dur = offsets[1] - offsets[0]
            self.assertGreater(dur, 1.0)  # the second stream starts after the first one
            self.assertAlmostEqual(offsets[2], 0.0, places=6)  # reset_diarization: back to 0
            for x, y in zip(a, b):  # the same audio, one stream later
                self.assertAlmostEqual(y["t0"] - x["t0"], dur, places=3)
                self.assertAlmostEqual(y["s0"] - x["s0"], dur, places=3)
                if x["c0"] is not None:
                    self.assertAlmostEqual(y["c0"] - x["c0"], dur, places=3)
            for x, z in zip(a, c):
                self.assertAlmostEqual(z["t0"], x["t0"], places=3)
            # t0_unix: the epoch + session time, increasing across the new meeting
            self.assertAlmostEqual(b[0]["u0"] - b[0]["t0"], a[0]["u0"] - a[0]["t0"], places=3)
            self.assertGreater(c[0]["u0"], b[-1]["u0"])
        finally:
            lib.asr_engine_destroy(h)

    def test_host_times_of_an_earlier_stream_still_name_its_final(self) -> None:
        for continuous, first_stream_named in ((1, True), (0, False)):
            with self.subTest(continuous_time=continuous):
                finals, _, lib, h = _run(f"continuous_time={continuous}", ["push", "push"])
                lib.asr_engine_edit_final.restype = ctypes.c_int
                lib.asr_engine_edit_final.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double,
                                                      ctypes.c_char_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32]
                lib.asr_engine_export.restype = ctypes.c_int
                lib.asr_engine_export.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
                try:
                    x = finals[0][0]
                    rc = lib.asr_engine_edit_final(h, x["s0"] + 0.01, x["s0"] + 0.02, "最初の確定".encode(), 0, None, 0)
                    self.assertEqual(rc, 0, lib.asr_engine_last_error(h))
                    buf = ctypes.create_string_buffer(1 << 20)
                    lib.asr_engine_export(h, b"json", buf, len(buf))
                    segs = json.loads(buf.value)["segments"]
                    edited = [k for k, s in enumerate(segs) if s["text"] == "最初の確定"]
                    # continuous: the first stream's final; per-stream times name the second stream's
                    self.assertEqual(edited, [0] if first_stream_named else [len(finals[0])])
                    if continuous:  # export and events on one axis
                        self.assertAlmostEqual(segs[len(finals[0])]["start"], finals[1][0]["s0"], places=2)
                finally:
                    lib.asr_engine_destroy(h)

    def test_off_restarts_every_stream_at_zero(self) -> None:
        finals, offsets, lib, h = _run("continuous_time=0", ["push", "push"])
        try:
            a, b = finals
            self.assertGreater(offsets[1], 1.0)  # still a session axis inside (t0_unix)
            for x, y in zip(a, b):
                self.assertAlmostEqual(y["t0"], x["t0"], places=3)
            self.assertGreater(b[0]["u0"], a[-1]["u0"])
        finally:
            lib.asr_engine_destroy(h)


if __name__ == "__main__":
    unittest.main()
