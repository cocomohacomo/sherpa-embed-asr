"""Speech under music the VAD leaves out is found by the second look (docs/BGM.md)."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer
from sherpa_embed_asr.install_root import asr_model_dir
        from native_build import binary, has_sherpa

REPO = Path(__file__).resolve().parents[2]
SR = 16000
TOOL = binary("asr_events_jsonl")
FIXTURE = REPO / "testdata" / "fixtures" / "ja_meeting_synth_16k.wav"


def music(n: int) -> np.ndarray:
    """Chords, a melody and a beat (synthetic), RMS 1."""
    rng = np.random.default_rng(3)
    t = np.arange(n) / SR
    x = np.zeros(n)
    chords = ((220.0, 261.6, 329.6), (174.6, 220.0, 261.6), (196.0, 246.9, 293.7), (164.8, 196.0, 246.9))
    scale = (440.0, 493.9, 523.3, 587.3, 659.3, 784.0)
    for i in range(int(n / SR / 0.5) + 1):
        a, b = int(i * 0.5 * SR), min(n, int((i + 1) * 0.5 * SR))
        s = t[a:b] - i * 0.5
        notes = [(f, 0.5) for f in chords[i // 4 % 4]] + [(scale[int(rng.integers(6))], 1.0)]
        for f, g in notes:
            for h in range(1, 6):
                x[a:b] += g / h * np.sin(2 * np.pi * f * h * s) * np.exp(-3 * s)
        x[a:b] += rng.standard_normal(b - a) * np.exp(-60 * s)
    return (x / np.sqrt(np.mean(x ** 2))).astype(np.float32)


@unittest.skipUnless(TOOL and has_sherpa() and (asr_model_dir(REPO) / "tokens.txt").is_file(), "native tool or model not present")
class MusicRescueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with wave.open(str(FIXTURE)) as w:
            cls.speech = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        cls.ref = "".join(t["text"] for t in json.loads(
            FIXTURE.with_suffix(".reference.json").read_text(encoding="utf-8"))["turns"])
        cls.music = music(cls.speech.size)

    def text(self, x: np.ndarray, options: str = "") -> str:
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d) / "x.wav"
            with wave.open(str(wav), "wb") as w:
                w.setparams((1, 2, SR, 0, "NONE", ""))
                w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
            p = subprocess.run([str(TOOL), str(wav), "--diarization", "--options",
                                f"root={REPO};config={REPO / 'configs/asr_diarization.json'};seibunka=0;{options}"],
                               capture_output=True, text=True, encoding="utf-8", check=True)
        ev = [json.loads(x) for x in p.stdout.splitlines() if x.startswith("{")]
        return "".join(e["text"] for e in ev if e["type"] == "final")

    def mixed(self, snr_db: float) -> np.ndarray:
        level = float(np.sqrt(np.mean(self.speech ** 2)))
        x = self.speech + self.music * level * 10 ** (-snr_db / 20)
        return x * min(1.0, 0.95 / float(np.abs(x).max()))

    def test_speech_under_loud_music_is_found(self) -> None:
        x = self.mixed(-15)
        n = len(normalize_for_cer(self.ref))
        off = character_error_ops(self.ref, self.text(x, "vad_rescue_threshold=0"))
        on = character_error_ops(self.ref, self.text(x))
        self.assertGreater(off.delete, 0.3 * n)  # the case: most of it was never decoded
        self.assertLess(on.delete, 0.6 * off.delete)

    def test_music_alone_adds_no_text(self) -> None:
        self.assertEqual(self.text(self.music * 0.06), self.text(self.music * 0.06, "vad_rescue_threshold=0"))

    def test_clean_speech_is_unchanged(self) -> None:
        self.assertEqual(self.text(self.speech), self.text(self.speech, "vad_rescue_threshold=0"))


if __name__ == "__main__":
    unittest.main()
