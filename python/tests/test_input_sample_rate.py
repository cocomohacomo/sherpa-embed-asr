"""Audio pushed at another rate than 16 kHz (option input_sample_rate /
AsrConfig.sample_rate): converted inside the engine, one channel or several."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

from native_build import has_sherpa, library

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
FIXTURE = REPO / "testdata/fixtures/ja_meeting_synth_16k.wav"


def _to(x: np.ndarray, rate: int) -> np.ndarray:
    """16 kHz -> rate, band-limited (the whole signal's spectrum), silence kept at both ends."""
    n = x.size // 160 * 160
    m = n * rate // 16000
    spec = np.fft.rfft(x[:n])
    out = np.zeros(m // 2 + 1, complex)
    k = min(spec.size, out.size)
    out[:k] = spec[:k]
    return (np.fft.irfft(out, m) * (m / n)).astype(np.float32)


@unittest.skipUnless(library() is not None and has_sherpa() and FIXTURE.is_file(), "native build with models required")
class InputSampleRateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from sherpa_embed_asr.audio_io import read_wav

        cls.x = read_wav(FIXTURE)[0][: 25 * 16000]

    def _engine(self, options: str = "", config_rate: int = 16000):
        from sherpa_embed_asr.native_engine import NativeStreamingAsr
        from sherpa_embed_asr.pipeline import AsrHarnessConfig

        cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_default.json").resolve(REPO)
        cfg.emit_partials = False
        cfg.sample_rate = config_rate
        self.events: list = []
        eng = NativeStreamingAsr(cfg, on_event=self.events.append, seibunka=False, correction=False, native_options=options)
        eng.init()
        self.addCleanup(eng.close)
        return eng

    def _run(self, eng, x: np.ndarray, step: int) -> list[tuple]:
        self.events.clear()
        for i in range(0, x.shape[0], step):
            (eng.push_pcm if x.ndim == 1 else eng.push_pcm_channels)(x[i: i + step])
        eng.flush()
        return [(e["text"], e["speech_t0"], e["speech_t1"]) for e in self.events if e["type"] == "final" and e.get("text")]

    @staticmethod
    def _text(finals: list[tuple]) -> str:
        from sherpa_embed_asr.cer import normalize_for_cer

        return normalize_for_cer("".join(f[0] for f in finals))

    def test_same_text_and_times_as_16k(self) -> None:
        from sherpa_embed_asr.cer import character_error_ops

        eng = self._engine()
        ref = self._run(eng, self.x, 1600)
        self.assertGreaterEqual(len(ref), 3)
        text = self._text(ref)
        for rate in (48000, 44100, 32000):
            eng.set_input_sample_rate(rate)
            y = _to(self.x, rate)
            got = self._run(eng, y, rate // 10)
            self.assertEqual(eng.input_status()["sample_rate"], rate)
            ops = character_error_ops(text, self._text(got))
            self.assertLessEqual(ops.sub + ops.ins + ops.delete, len(text) // 50, (rate, got))
            self.assertLess(abs(got[0][1] - ref[0][1]), 0.1)
            self.assertLess(abs(got[-1][2] - ref[-1][2]), 0.1)
            # any push size: the same text (a start can move by a push, as at 16 kHz)
            self.assertEqual([f[0] for f in self._run(eng, y, 4801)], [f[0] for f in got])
        eng.set_input_sample_rate(0)  # the config's: 16 kHz, the same bits as before
        self.assertEqual(self._run(eng, self.x, 1600), ref)

    def test_config_sample_rate_and_channels(self) -> None:
        """AsrConfig.sample_rate alone (a C / C# host), and two channels at 48 kHz."""
        y = _to(self.x, 48000)
        eng = self._engine(config_rate=48000)
        one = self._run(eng, y, 4800)
        self.assertGreaterEqual(len(one), 3)
        two = self._run(eng, np.stack([y, y], axis=1), 4800)
        self.assertEqual(eng.input_status()["channels"], 2)
        self.assertEqual(self._text(two), self._text(one))

    def test_file_tool_and_config_file(self) -> None:
        """asr_events_jsonl on a 48 kHz WAV: the rate a host sets comes before
        the 16000 of its config= file (it was silently the file's)."""
        import json
        import subprocess
        import tempfile
        import wave

        from native_build import binary, subprocess_env

        exe = binary("asr_events_jsonl")
        if exe is None:
            self.skipTest("asr_events_jsonl not built")
        text = []
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "config.json"
            base = json.loads((REPO / "configs/asr_default.json").read_text(encoding="utf-8"))
            config.write_text(json.dumps({**base, "sample_rate": 16000}), encoding="utf-8")
            for rate, x in ((16000, self.x), (48000, _to(self.x, 48000))):
                path = Path(d) / f"{rate}.wav"
                with wave.open(str(path), "wb") as w:
                    w.setparams((1, 2, rate, 0, "NONE", ""))
                    w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
                p = subprocess.run([str(exe), str(path), "--options", f"root={REPO};config={config};emit_partials=0"],
                                   capture_output=True, text=True, encoding="utf-8", check=True, env=subprocess_env())
                ev = [json.loads(s) for s in p.stdout.splitlines() if s.startswith("{")]
                text.append([e["text"] for e in ev if e["type"] == "final"])
        self.assertGreaterEqual(len(text[0]), 3)
        self.assertEqual(len(text[0]), len(text[1]), text)

    def test_bad_samples_and_rules(self) -> None:
        from sherpa_embed_asr.errors import SherpaEmbedAsrError

        eng = self._engine("input_sample_rate=48000")
        y = _to(self.x, 48000)
        y[30000] = np.nan  # one sample: not spread by the filter
        self.assertTrue(self._run(eng, y, 4800))
        eng.push_pcm(y[:4800])
        with self.assertRaises((SherpaEmbedAsrError, RuntimeError, ValueError)):
            eng.set_input_sample_rate(44100)  # in the middle of a stream
        with self.assertRaises((SherpaEmbedAsrError, RuntimeError, ValueError)):
            eng.push_pcm_channels(np.zeros((480, 2), np.float32))  # the filters hold one channel
        eng.reset()
        for bad in (999, 768001, -1):
            with self.assertRaises((SherpaEmbedAsrError, RuntimeError, ValueError)):
                eng.set_input_sample_rate(bad)
        eng.set_input_sample_rate(44100)

    def test_init_refuses_a_bad_rate(self) -> None:
        for kw in ({"options": "input_sample_rate=10"}, {"config_rate": 5}):
            with self.assertRaises(Exception):
                self._engine(**kw)

    def test_transcriber_with_a_config_rate(self) -> None:
        """Transcriber converts by itself: a config with sample_rate 48000 must not convert twice."""
        from sherpa_embed_asr.api import Transcriber

        with Transcriber(options={"sample_rate": 48000}) as asr:
            self.assertEqual(asr.engine.config.sample_rate, 48000)
            self.assertEqual(asr.engine.input_status()["sample_rate"], 16000)
            self.assertGreater(len(asr.transcribe(self.x[: 8 * 16000], 16000).text), 5)


if __name__ == "__main__":
    unittest.main()
