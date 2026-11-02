"""ASR lead padding: zeros before each segment, char times shifted back."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr

SR = 16000


class _Recognizer:
    """Records the input; tokens start 0.1 s after the (padded) input start."""

    def __init__(self) -> None:
        self.inputs: list[np.ndarray] = []

    class _S:
        def __init__(self, owner: "_Recognizer") -> None:
            self.owner = owner
            self.result = type("R", (), {"text": "", "tokens": [], "timestamps": []})()

        def accept_waveform(self, sr: int, a: np.ndarray) -> None:
            self.owner.inputs.append(np.asarray(a))
            lead = int(np.argmax(np.abs(a) > 0)) / sr  # first non-zero sample
            self.result.text = "あい"
            self.result.tokens = ["あ", "い"]
            self.result.timestamps = [lead + 0.1, lead + 0.5]

    def create_stream(self, *_):  # noqa: ANN002
        return self._S(self)

    def decode_stream(self, s) -> None:  # noqa: ANN001
        pass


def _engine(pad: float) -> tuple[SimulateStreamingAsr, _Recognizer]:
    cfg = AsrHarnessConfig(enable_diarization=False, punctuation="off", emit_partials=False, asr_lead_pad_sec=pad)
    eng = SimulateStreamingAsr(cfg, on_event=lambda ev: None)
    rec = _Recognizer()
    eng._recognizer = rec
    return eng, rec


class LeadPadTests(unittest.TestCase):
    def test_default_is_on(self) -> None:
        self.assertAlmostEqual(AsrHarnessConfig().asr_lead_pad_sec, 0.3)

    def test_zeros_prepended_and_times_restored(self) -> None:
        eng, rec = _engine(0.3)
        audio = np.full(SR, 0.1, dtype=np.float32)
        text, _wall, times = eng._run_asr_full(audio)
        self.assertEqual(text, "あい")
        fed = rec.inputs[-1]
        self.assertEqual(fed.size, audio.size + int(0.3 * SR))
        self.assertFalse(np.any(fed[: int(0.3 * SR)]))
        np.testing.assert_allclose(fed[int(0.3 * SR) :], audio)
        # Times are on the caller's clock (pad removed).
        self.assertEqual(len(times), 2)
        self.assertAlmostEqual(times[0], 0.1, places=4)
        self.assertAlmostEqual(times[1], 0.5, places=4)

    def test_zero_disables(self) -> None:
        eng, rec = _engine(0.0)
        audio = np.full(SR, 0.1, dtype=np.float32)
        _t, _w, times = eng._run_asr_full(audio)
        self.assertEqual(rec.inputs[-1].size, audio.size)
        self.assertAlmostEqual(times[0], 0.1, places=4)

    def test_from_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "c.json"
            p.write_text(json.dumps({"asr_lead_pad_sec": 0.0}), encoding="utf-8")
            self.assertEqual(AsrHarnessConfig.from_json(p).asr_lead_pad_sec, 0.0)
            p.write_text("{}", encoding="utf-8")
            self.assertAlmostEqual(AsrHarnessConfig.from_json(p).asr_lead_pad_sec, 0.3)


if __name__ == "__main__":
    unittest.main()
