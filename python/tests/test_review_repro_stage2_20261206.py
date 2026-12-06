"""Stage-2 characterization tests for streaming resampling and transcript updates.

These tests document current behavior only. They do not modify production code.
"""
from __future__ import annotations

import unittest

import numpy as np

from sherpa_embed_asr.audio_io import Resampler
from sherpa_embed_asr.transcript import TranscriptStore


class ResamplerBoundaryReproductionTests(unittest.TestCase):
    def test_irregular_chunk_partition_is_sample_identical(self) -> None:
        rng = np.random.default_rng(20261206)
        pcm = rng.normal(0.0, 0.2, 4800).astype(np.float32)

        whole = Resampler(48000)
        expected = np.concatenate((whole(pcm), whole.flush()))

        chunked = Resampler(48000)
        sizes = (1, 2, 17, 100, 333, 4347)
        pieces = [
            chunked(pcm[offset:offset + size])
            for offset, size in zip(np.cumsum((0,) + sizes[:-1]), sizes)
        ]
        pieces.append(chunked.flush())
        actual = np.concatenate(pieces)

        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.size, 1600)
        np.testing.assert_array_equal(actual, expected)

    def test_linear_phase_filter_group_delay_is_compensated_and_flushed(self) -> None:
        pcm = np.zeros(4800, dtype=np.float32)
        pcm[0] = 1.0

        resampler = Resampler(48000)
        output = np.concatenate((resampler(pcm), resampler.flush()))

        # The FIR's 27 input-sample group delay is removed from the output
        # timeline; the impulse peak is aligned to sample zero.
        self.assertEqual(output.size, 1600)
        self.assertEqual(int(np.argmax(np.abs(output))), 0)
        self.assertEqual(resampler.flush().size, 0)


class TranscriptUpdateReproductionTests(unittest.TestCase):
    @unittest.skip("stale characterization: normalized text is now kept separate from text (test_phase19_transcript)")
    def test_normalized_event_replaces_existing_final_text(self) -> None:
        store = TranscriptStore()
        store.add_event({
            "type": "final", "speech_t0": 1.0, "speech_t1": 2.0,
            "text": "raw text", "spk_id": "spk_0",
        })
        store.add_event({
            "type": "normalized", "t0_unix": 1.0, "t1_unix": 2.0,
            "text": "normalized text",
        })
        self.assertIn('"text":"normalized text"', store.to_json())
        self.assertNotIn('"text":"raw text"', store.to_json())

    def test_unapplied_correction_does_not_replace_final_text(self) -> None:
        store = TranscriptStore()
        store.add_event({
            "type": "final", "speech_t0": 1.0, "speech_t1": 2.0,
            "text": "raw text",
        })
        store.add_event({
            "type": "correction", "t0_unix": 1.0, "t1_unix": 2.0,
            "text": "suggested text", "applied": False,
        })
        self.assertIn('"text":"raw text"', store.to_json())


if __name__ == "__main__":
    unittest.main()
