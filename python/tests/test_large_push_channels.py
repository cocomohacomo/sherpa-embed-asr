"""push_pcm_channels with one huge push must give the same finals as 1 s
live pushes (the multichannel side of test_large_push). Needs
.cache/eval/ja_meet_tight (see test_chunk_boundary)."""

from __future__ import annotations

import json
import unittest

import numpy as np

from test_chunk_boundary import HAVE, MEET
from test_multichannel import _engine

SR = 16000


def _run(x: np.ndarray, options: str, step: int, config: str = "configs/asr_default.json") -> tuple[list, dict]:
    events: list = []
    eng = _engine(events, options + ";parallel_workers=1", config)
    try:
        for i in range(0, x.shape[0], step):
            eng.push_pcm_channels(np.ascontiguousarray(x[i: i + step]))
        eng.flush()
        stats = json.loads(eng._read_text(eng._lib.asr_engine_stats_json))
    finally:
        eng.close()
    finals = [(e["text"], e.get("speaker"), e["t0"], e["t1"]) for e in events if e["type"] == "final" and e.get("text")]
    return finals, stats


@unittest.skipUnless(HAVE, "needs the built library, the Zipformer model and .cache/eval/ja_meet_tight")
class LargePushChannelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from sherpa_embed_asr.audio_io import read_wav

        x, _ = read_wav(MEET)
        # two microphones, different talk on each (80 s)
        cls.x = np.stack([x[: 80 * SR], 0.7 * x[31 * SR: 111 * SR]], axis=1).astype("float32")

    def test_one_huge_push_matches_live(self) -> None:
        diar = "configs/asr_diarization.json"
        for mode, config in (("separate", None), ("mix", None), ("auto", None), ("array", diar)):
            with self.subTest(mode):
                cfg = config or "configs/asr_default.json"
                live, _ = _run(self.x, f"input_mode={mode}", SR, cfg)
                got, stats = _run(self.x, f"input_mode={mode}", self.x.shape[0], cfg)
                self.assertGreater(len(live), 5)
                self.assertEqual(got, live)
                self.assertEqual(int(stats.get("vad_zero_padded", -1)), 0)


if __name__ == "__main__":
    unittest.main()
