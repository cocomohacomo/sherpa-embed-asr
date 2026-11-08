"""Phase 21 P4: skip segmentation-3.0 when Plan has no change cut."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from sherpa_embed_asr.diarization import DiarizationConfig, OnlineSpeakerClusterer


class SegSkipNoChangeTests(unittest.TestCase):
    def test_single_span_skips_segmenter_frames(self) -> None:
        c = OnlineSpeakerClusterer(
            DiarizationConfig(
                seg_overlap=True,
                seg_aizuchi=True,
                seg_skip_no_change=True,
                change_detection=False,  # Plan → one span
            )
        )
        frames = mock.Mock(return_value=np.zeros(10, dtype=np.int32))
        c._segmenter = mock.Mock(frames=frames)
        c._embedder = lambda audio, sr: np.ones(8, dtype=np.float32)
        pcm = np.zeros(16000 * 2, dtype=np.float32)
        c.analyze(pcm, sample_rate=16000)
        frames.assert_not_called()

    def test_kill_switch_runs_segmenter(self) -> None:
        c = OnlineSpeakerClusterer(
            DiarizationConfig(
                seg_overlap=True,
                seg_aizuchi=True,
                seg_skip_no_change=False,
                change_detection=False,
            )
        )
        frames = mock.Mock(return_value=np.zeros(10, dtype=np.int32))
        c._segmenter = mock.Mock(frames=frames)
        c._embedder = lambda audio, sr: np.ones(8, dtype=np.float32)
        pcm = np.zeros(16000 * 2, dtype=np.float32)
        c.analyze(pcm, sample_rate=16000)
        frames.assert_called_once()

    def test_features_off_never_calls_segmenter(self) -> None:
        c = OnlineSpeakerClusterer(
            DiarizationConfig(
                seg_overlap=False,
                seg_aizuchi=False,
                seg_skip_no_change=False,
                change_detection=False,
            )
        )
        frames = mock.Mock(return_value=np.zeros(10, dtype=np.int32))
        c._segmenter = mock.Mock(frames=frames)
        c._embedder = lambda audio, sr: np.ones(8, dtype=np.float32)
        pcm = np.zeros(16000 * 2, dtype=np.float32)
        c.analyze(pcm, sample_rate=16000)
        frames.assert_not_called()


if __name__ == "__main__":
    unittest.main()
