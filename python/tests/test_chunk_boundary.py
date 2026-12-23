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


class SplitSegmentBoundaryTest(unittest.TestCase):
    def test_punctuation_stays_with_previous_character_and_tokens_follow_time(self) -> None:
        from types import SimpleNamespace

        from sherpa_embed_asr.pipeline.jobs import _JobPiece, _UtteranceJob
        from sherpa_embed_asr.pipeline.stages import JobStagesMixin

        class Harness(JobStagesMixin):
            def __init__(self) -> None:
                self.config = SimpleNamespace(sample_rate=16000, asr_split_shift_sec=0.0)

            def _run_asr_detail(self, _audio):  # noqa: ANN001, ANN202
                raise AssertionError("timestamped split must not re-decode pieces")

        job = _UtteranceJob(
            seq=1, audio=np.zeros(32000, dtype=np.float32), audio_t0=0.0, c0=0, c1=32000
        )
        job.pieces = [
            _JobPiece(0, 16000, 0, 16000, "spk_0", (), 2),
            _JobPiece(16000, 32000, 16000, 32000, "spk_1", (), 2),
        ]
        Harness()._split_segment(
            job,
            "あ、い。う",
            1.0,
            [0.90, 1.00, 1.10],
            tokens=[("a", 0.90, -0.1), ("i", 1.00, -0.2)],
        )

        self.assertEqual([p.text for p in job.pieces], ["あ、", "い。う"])
        self.assertEqual(job.pieces[0].times, [float(np.float32(0.90))])
        self.assertEqual(job.pieces[1].times, [0.0, float(np.float32(0.10))])
        self.assertEqual(job.pieces[0].tokens, [("a", 0.90, -0.1)])
        self.assertEqual(job.pieces[1].tokens, [("i", 0.0, -0.2)])
        self.assertEqual([p.wall for p in job.pieces], [0.5, 0.5])


    def test_missing_and_short_character_times_fall_back_to_last_piece(self) -> None:
        from types import SimpleNamespace

        from sherpa_embed_asr.pipeline.jobs import _JobPiece, _UtteranceJob
        from sherpa_embed_asr.pipeline.stages import JobStagesMixin

        class Harness(JobStagesMixin):
            def __init__(self) -> None:
                self.config = SimpleNamespace(sample_rate=16000, asr_split_shift_sec=0.0)

            def _run_asr_detail(self, _audio):  # noqa: ANN001, ANN202
                raise AssertionError("timestamp list fallback must not re-decode pieces")

        def make_job() -> _UtteranceJob:
            job = _UtteranceJob(seq=1, audio=np.zeros(32000, dtype=np.float32),
                                audio_t0=0.0, c0=0, c1=32000)
            job.pieces = [
                _JobPiece(0, 16000, 0, 16000, "spk_0", (), 2),
                _JobPiece(16000, 32000, 16000, 32000, "spk_1", (), 2),
            ]
            return job

        harness = Harness()
        missing = make_job()
        harness._split_segment(missing, "あいう", 2.0, [])
        self.assertEqual([p.text for p in missing.pieces], ["", "あいう"])
        self.assertEqual(missing.pieces[1].times, [1.0, 1.0, 1.0])

        short = make_job()
        harness._split_segment(short, "あいう", 2.0, [0.25])
        self.assertEqual([p.text for p in short.pieces], ["あ", "いう"])
        self.assertEqual(short.pieces[0].times, [float(np.float32(0.25))])
        self.assertEqual(short.pieces[1].times, [1.0, 1.0])

    @unittest.skip("spec not implemented: leading punctuation before the first timed char")
    def test_punctuation_only_prefix_and_ideographic_whitespace(self) -> None:
        from types import SimpleNamespace

        from sherpa_embed_asr.pipeline.jobs import _JobPiece, _UtteranceJob
        from sherpa_embed_asr.pipeline.stages import JobStagesMixin

        class Harness(JobStagesMixin):
            def __init__(self) -> None:
                self.config = SimpleNamespace(sample_rate=16000, asr_split_shift_sec=0.0)

            def _run_asr_detail(self, _audio):  # noqa: ANN001, ANN202
                raise AssertionError("timestamped split must not re-decode pieces")

        def run(text: str, times: list[float]):
            job = _UtteranceJob(seq=1, audio=np.zeros(32000, dtype=np.float32),
                                audio_t0=0.0, c0=0, c1=32000)
            job.pieces = [
                _JobPiece(0, 16000, 0, 16000, "spk_0", (), 2),
                _JobPiece(16000, 32000, 16000, 32000, "spk_1", (), 2),
            ]
            Harness()._split_segment(job, text, 1.0, times)
            return [p.text for p in job.pieces]

        self.assertEqual(run("、あ", [1.0]), ["", "あ"])
        self.assertEqual(run("　あ　い　", [0.25, 1.25]), ["あ", "い"])

    def test_shift_exact_boundary_moves_character_to_next_piece(self) -> None:
        from types import SimpleNamespace

        from sherpa_embed_asr.pipeline.jobs import _JobPiece, _UtteranceJob
        from sherpa_embed_asr.pipeline.stages import JobStagesMixin

        class Harness(JobStagesMixin):
            def __init__(self) -> None:
                self.config = SimpleNamespace(sample_rate=16000, asr_split_shift_sec=0.125)

            def _run_asr_detail(self, _audio):  # noqa: ANN001, ANN202
                raise AssertionError("timestamped split must not re-decode pieces")

        job = _UtteranceJob(seq=1, audio=np.zeros(32000, dtype=np.float32),
                            audio_t0=0.0, c0=0, c1=32000)
        job.pieces = [
            _JobPiece(0, 16000, 0, 16000, "spk_0", (), 2),
            _JobPiece(16000, 32000, 16000, 32000, "spk_1", (), 2),
        ]
        Harness()._split_segment(job, "あい", 1.0, [0.8749, 0.875])
        self.assertEqual([p.text for p in job.pieces], ["あ", "い"])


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
