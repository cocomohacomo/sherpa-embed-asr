"""Forced VAD cut at max_speech_sec (sherpa-onnx 2.x does not split long speech).

Without it the VAD buffer outgrew its capacity on ~10 % of ReazonSpeech
segments (up to 47 s at SNR 10) and grew without bound in endless
speech-like noise. With early commits the cut does not end the utterance
(same finals as without the cut); without them it is a hard split.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr
from sherpa_embed_asr.install_root import asr_model_dir

REPO = Path(__file__).resolve().parents[2]
SR = 16000
ASR_DIR = asr_model_dir(REPO)


class _EndlessVad:
    """Speech that never pauses; counts forced cuts."""

    def __init__(self) -> None:
        self.flushes = 0

    def accept_waveform(self, a) -> None:  # noqa: ANN001
        pass

    def is_speech_detected(self) -> bool:
        return True

    def empty(self) -> bool:
        return True

    def flush(self) -> None:
        self.flushes += 1

    def reset(self) -> None:
        pass


class _Recognizer:
    class _S:
        def __init__(self) -> None:
            self.result = type("R", (), {"text": "", "tokens": [], "timestamps": []})()

        def accept_waveform(self, sr: int, a: np.ndarray) -> None:
            pass

    def create_stream(self, *_):  # noqa: ANN002
        return self._S()

    def decode_stream(self, s) -> None:  # noqa: ANN001
        pass


class LimitTests(unittest.TestCase):
    def _flushes(self, max_speech: float, seconds: float) -> int:
        cfg = AsrHarnessConfig(emit_partials=False, max_speech_sec=max_speech, turn_commit=False)
        eng = SimulateStreamingAsr(cfg, on_event=lambda ev: None)
        eng._recognizer = _Recognizer()
        vad = eng._vad = _EndlessVad()
        audio = np.full(int(seconds * SR), 0.01, dtype=np.float32)
        for i in range(0, audio.size, 1600):
            eng.push_pcm(audio[i : i + 1600])
        return vad.flushes

    def test_cut_every_max_speech_sec(self) -> None:
        self.assertEqual(self._flushes(2.0, 7.0), 3)  # at ~2, 4, 6 s
        self.assertEqual(self._flushes(20.0, 7.0), 0)

    def test_zero_disables(self) -> None:
        self.assertEqual(self._flushes(0.0, 7.0), 0)


def _long_wav(path: Path) -> None:
    from sherpa_embed_asr.audio_io import read_wav_mono

    a = np.concatenate([read_wav_mono(p) for p in sorted((ASR_DIR / "test_wavs").glob("*.wav"))])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes())


@unittest.skipUnless(
    (ASR_DIR / "tokens.txt").is_file() and importlib.util.find_spec("sherpa_onnx") is not None,
    "ASR model not fetched",
)
class RealVadTests(unittest.TestCase):
    """50 s of the model's test recordings, cut every 4 s."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.wav = Path(cls.tmp.name) / "long.wav"
        _long_wav(cls.wav)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _python(self, overrides: dict) -> list[tuple]:
        from test_native_abi import _rows_python

        return [r for r in _rows_python(self.wav, overrides=overrides) if r[0] == "final"]

    def test_cut_does_not_change_finals_with_early_commit(self) -> None:
        self.assertEqual(self._python({"max_speech_sec": 4.0}), self._python({}))

    def test_hard_split_without_early_commit(self) -> None:
        cut = self._python({"max_speech_sec": 4.0, "early_commit_sec": 0.0})
        whole = self._python({"early_commit_sec": 0.0})
        self.assertGreater(len(cut), len(whole))
        self.assertTrue(all(r[2] - r[1] <= 4.0 + 0.8 for r in cut))  # core + pads

    def test_native_matches_python(self) -> None:
        from native_build import binary, has_sherpa, subprocess_env
        from test_native_abi import EMB, SEG

        tool = binary("asr_events_jsonl")
        if tool is None or not has_sherpa():
            self.skipTest("native ASR build missing")
        for over in ({"max_speech_sec": 4.0}, {"max_speech_sec": 4.0, "early_commit_sec": 0.0}):
            with self.subTest(**over):
                cfg = json.loads((REPO / "configs/asr_diarization.json").read_text(encoding="utf-8"))
                cfg.update(over)
                path = Path(self.tmp.name) / "cfg.json"
                path.write_text(json.dumps(cfg), encoding="utf-8")
                # Same worker setting as _rows_python (parallel_workers=1): with the ASR pool
                # the recognizer runs on 1 ORT thread, which can flip a near-tie decode.
                opts = (f"config={path};root={REPO};embedding_model={EMB};segmentation_model={SEG};"
                        "emit_partials=0;parallel_workers=1;audio_conditioning=0;punct_tidy=0;"
                        "asr_cut_lead_sec=0;asr_hole_sec=0;vad_rescue_db=0;asr_native_decode=0")  # C++-only stages
                out = subprocess.run(
                    [str(tool), str(self.wav), "--diarization", "--options", opts],
                    capture_output=True, text=True, encoding="utf-8", env=subprocess_env(), check=True, cwd=REPO,
                ).stdout
                native = []
                for line in out.splitlines():
                    ev = json.loads(line)
                    if ev["type"] == "final":
                        native.append(("final", round(ev["speech_t0"], 2), round(ev["speech_t1"], 2), ev["text"], ev["spk_id"]))
                self.assertEqual(native, self._python(over))


if __name__ == "__main__":
    unittest.main()
