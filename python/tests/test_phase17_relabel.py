"""Phase 17: session re-labeling and segment-level ASR text split."""

from __future__ import annotations

import unittest

import numpy as np

from sherpa_embed_asr.diarization import DiarizationConfig, OnlineSpeakerClusterer
from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr, _JobPiece, _UtteranceJob


def _voice(rng: np.random.Generator, base: np.ndarray) -> np.ndarray:
    v = base + 0.05 * rng.standard_normal(base.size)
    return (v / np.linalg.norm(v)).astype(np.float32)


class RelabelTests(unittest.TestCase):
    def _bases(self, cos: float, dim: int = 64) -> tuple[np.ndarray, np.ndarray]:
        a = np.zeros(dim)
        a[0] = 1.0
        b = np.zeros(dim)
        b[0], b[1] = cos, np.sqrt(1 - cos * cos)
        return a, b

    def test_splits_voices_merged_online(self) -> None:
        rng = np.random.default_rng(0)
        a, b = self._bases(0.45)
        d = OnlineSpeakerClusterer(DiarizationConfig())
        t = 0.0
        for k in range(20):  # alternating voices, all labelled spk_0 live
            d._record(_voice(rng, a if k % 2 == 0 else b), t, t + 3.0, "spk_0")  # noqa: SLF001
            t += 3.5
        d._next_id = 1  # noqa: SLF001 — spk_0 already handed out
        segs = d.relabel()
        new = [s[3] for s in segs]
        self.assertEqual(set(new[0::2]), {"spk_0"})  # majority keeps its id
        self.assertEqual(set(new[1::2]), {"spk_1"})  # hidden voice gets a new id
        self.assertTrue(all(s[2] == "spk_0" for s in segs))

    def test_small_cluster_keeps_live_label_and_short_pieces_follow(self) -> None:
        rng = np.random.default_rng(1)
        a, b = self._bases(0.3)
        d = OnlineSpeakerClusterer(DiarizationConfig())
        for k in range(10):
            d._record(_voice(rng, a), 4.0 * k, 4.0 * k + 3.0, "spk_0")  # noqa: SLF001
        d._record(_voice(rng, b), 50.0, 53.0, "spk_0")  # 3 s < relabel_min_cluster_sec  # noqa: SLF001
        d._record(_voice(rng, b), 60.0, 60.5, "spk_0")  # short: follows spk_0  # noqa: SLF001
        segs = d.relabel()
        self.assertEqual({s[3] for s in segs}, {"spk_0"})

    def test_reset_clears_history(self) -> None:
        d = OnlineSpeakerClusterer(DiarizationConfig())
        d._record(np.ones(8, np.float32), 0.0, 2.0, "spk_0")  # noqa: SLF001
        d.reset()
        self.assertEqual(d.relabel(), [])


class SegmentSplitTests(unittest.TestCase):
    def test_characters_go_to_the_piece_containing_their_start(self) -> None:
        eng = SimulateStreamingAsr(AsrHarnessConfig())
        sr = 16000
        job = _UtteranceJob(1, np.zeros(4 * sr, np.float32), 10.0, 0, 4 * sr)
        job.pieces = [
            _JobPiece(0, 2 * sr, 0, 2 * sr, "spk_0", (), 2),
            _JobPiece(2 * sr, 4 * sr, 2 * sr, 4 * sr, "spk_1", (), 2),
        ]
        eng._split_segment(job, "こんにちは、はい", 0.4, [0.1, 0.4, 0.7, 1.0, 1.3, 2.2, 2.5])  # noqa: SLF001
        self.assertEqual(job.pieces[0].text, "こんにちは、")
        self.assertEqual(job.pieces[1].text, "はい")
        self.assertAlmostEqual(job.pieces[1].times[0], 0.2, places=5)  # relative to the piece
        self.assertAlmostEqual(job.pieces[0].wall + job.pieces[1].wall, 0.4)


if __name__ == "__main__":
    unittest.main()
