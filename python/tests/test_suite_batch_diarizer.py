"""Tests for optional suite batch diarizer wiring (no suite models)."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from sherpa_embed_asr.suite_batch_diarizer import (
    SuiteBatchResult,
    resolve_suite_root,
)


class SuiteBatchDiarizerTests(unittest.TestCase):
    """Resolve / summary helpers without importing suite ONNX."""

    def test_resolve_missing_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            resolve_suite_root(Path("D:/no/such/suite/root"))

    def test_resolve_env(self) -> None:
        fake = Path(__file__).resolve().parents[2]
        with mock.patch.dict(
            "os.environ",
            {"WHISPER_DIARIZATION_SUITE_ROOT": str(fake)},
        ):
            got = resolve_suite_root(None)
        self.assertEqual(got, fake.resolve())

    def test_result_rtf(self) -> None:
        res = SuiteBatchResult(
            turns=[(0.0, 1.0, "A"), (1.0, 2.0, "B")],
            elapsed_sec=5.0,
            audio_sec=100.0,
            slice_seconds=0.0,
            suite_root="x",
            similarity_threshold=0.2,
        )
        self.assertAlmostEqual(res.rtf, 0.05)
        d = res.to_dict()
        self.assertEqual(d["n_turns"], 2)
        self.assertEqual(d["hypothesis_speakers"], 2)
        self.assertEqual(d["backend"], "suite_pyannote_streaming")


if __name__ == "__main__":
    unittest.main()
