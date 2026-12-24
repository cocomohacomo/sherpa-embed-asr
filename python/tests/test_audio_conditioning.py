"""Input conditioning (docs/AUDIO_CONDITIONING.md): behaviour, python <-> C++ parity, engine wiring."""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from native_build import binary, has_sherpa, library, subprocess_env

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
from sherpa_embed_asr.install_root import asr_model_dir  # noqa: E402
TOOL = binary("asr_parity_tool") or REPO / "build" / "asr_parity_tool"
WAV = asr_model_dir(REPO) / "test_wavs/1.wav"
SR = 16000


def _speech(seconds: float = 12.0, level_dbfs: float = -27.0, seed: int = 0) -> np.ndarray:
    """Speech-like bursts (harmonic tones, 1 s on / 0.5 s off) at an active level."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    f0 = 140 + 30 * np.sin(2 * np.pi * 0.7 * t)
    ph = 2 * np.pi * np.cumsum(f0) / SR
    x = sum(np.sin(k * ph) / k for k in range(1, 12))
    on = (t % 1.5) < 1.0
    x = x * on + 1e-4 * rng.standard_normal(t.size)
    act = np.sqrt(np.mean(x[on] ** 2))
    return (x * 10 ** (level_dbfs / 20) / act).astype(np.float32)


def _hum(n: int, f0: float, dbfs: float) -> np.ndarray:
    t = np.arange(n) / SR
    h = sum(a * np.sin(2 * np.pi * f0 * k * t) for k, a in zip((1, 2, 3), (1.0, 0.5, 0.3)))
    return (h / np.sqrt(np.mean(h ** 2)) * 10 ** (dbfs / 20)).astype(np.float32)


class ReferenceTests(unittest.TestCase):
    def test_clean_speech_is_not_raised(self) -> None:
        from sherpa_embed_asr.audio_conditioning import AudioConditioner

        c = AudioConditioner()
        c.process(_speech(level_dbfs=-27))
        self.assertEqual(c.gain_db, 0.0)
        self.assertFalse(c.gain_on)

    def test_quiet_speech_is_raised_toward_the_target(self) -> None:
        from sherpa_embed_asr.audio_conditioning import AudioConditioner

        c = AudioConditioner()
        c.process(_speech(seconds=30, level_dbfs=-45))
        self.assertTrue(c.gain_on)
        self.assertGreater(c.gain_db, 12.0)
        self.assertLessEqual(c.gain_db, 20.0)

    def test_dc_and_rumble_are_removed(self) -> None:
        from sherpa_embed_asr.audio_conditioning import ConditioningParams, condition

        x = _speech() + 0.1
        y = condition(x, ConditioningParams(gain=False))
        self.assertLess(abs(float(np.mean(y[SR:]))), 1e-3)

    def test_hum_is_measured_not_filtered_by_default(self) -> None:
        from sherpa_embed_asr.audio_conditioning import AudioConditioner

        x = _speech()
        x = x + _hum(x.size, 60.0, -40.0)
        c = AudioConditioner()
        c.process(x)
        self.assertEqual(c.hum_hz, 60.0)
        self.assertEqual(c.notches, [])

    def test_streaming_matches_one_shot(self) -> None:
        from sherpa_embed_asr.audio_conditioning import AudioConditioner, condition

        x = _speech(seconds=20, level_dbfs=-45)
        one = condition(x)
        c = AudioConditioner()
        parts, i, rng = [], 0, np.random.default_rng(1)
        while i < x.size:
            n = int(rng.integers(1, 700))
            parts.append(c.process(x[i: i + n]))
            i += n
        np.testing.assert_allclose(np.concatenate(parts), one, atol=1e-6)


@unittest.skipUnless(TOOL.is_file(), "native build required (asr_parity_tool)")
class NativeParityTests(unittest.TestCase):
    def _native(self, x: np.ndarray, hpf: float, gain: bool, notch: bool, chunk: int = 1600):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "in.f32", Path(d) / "out.f32"
            x.astype(np.float32).tofile(src)
            line = f"cond\t{src}\t{dst}\t{hpf}\t{int(gain)}\t{int(notch)}\t{chunk}\n"
            p = subprocess.run([str(TOOL)], input=line, capture_output=True, text=True, env=subprocess_env(),
                               timeout=120, check=True)
            return np.fromfile(dst, dtype=np.float32), [float(v) for v in p.stdout.strip().split(",")]

    def test_native_matches_python(self) -> None:
        from sherpa_embed_asr.audio_conditioning import AudioConditioner, ConditioningParams

        cases = [
            (_speech(seconds=30, level_dbfs=-45), 60.0, True, False),
            (_speech() + _hum(_speech().size, 50.0, -40.0), 60.0, True, True),
            (np.clip(_speech(level_dbfs=-8) * 4, -1, 1), 80.0, True, False),
        ]
        for x, hpf, gain, notch in cases:
            c = AudioConditioner(ConditioningParams(hpf_hz=hpf, gain=gain, notch=notch))
            want = c.process(x)
            got, st = self._native(x, hpf, gain, notch, chunk=333)
            np.testing.assert_allclose(got, want, atol=2e-5)
            self.assertAlmostEqual(st[0], c.gain_db, places=4)
            self.assertAlmostEqual(st[1], c.speech_db, places=3)
            self.assertEqual(st[3], c.hum_hz)
            self.assertEqual(int(st[4]), c.clipped)

    def test_native_speed(self) -> None:
        """RTF of the conditioning alone (target < 0.01 on the target machine; ~0.0005 here)."""
        x = _speech(seconds=120, level_dbfs=-45)
        t0 = time.perf_counter()
        self._native(x, 60.0, True, True)
        wall = time.perf_counter() - t0  # includes process start and file I/O
        self.assertLess(wall / 120.0, 0.01)


@unittest.skipUnless(library() is not None and has_sherpa() and WAV.is_file(), "native build with models required")
class EngineTests(unittest.TestCase):
    def _stats(self, options: str, pcm: np.ndarray) -> dict:
        import test_refactor_r1 as t

        lib = t._lib()
        lib.asr_engine_stats_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
        h = t._engine(lib, "parallel_workers=1;emit_partials=0;seibunka=0;correction_suggest=0;" + options, False)
        try:
            self.assertEqual(lib.asr_engine_is_ready(h), 1, lib.asr_engine_last_error(h))
            t._push(lib, h, pcm)
            buf = ctypes.create_string_buffer(4096)
            lib.asr_engine_stats_json(h, buf, len(buf))
            return json.loads(buf.value)
        finally:
            lib.asr_engine_destroy(h)

    def test_default_on_and_reports_levels(self) -> None:
        from sherpa_embed_asr.audio_io import read_wav

        pcm, _ = read_wav(WAV)
        st = self._stats("", pcm)
        self.assertEqual(st["audio_conditioning"], 1)
        self.assertTrue(-40 < st["audio_speech_dbfs"] < -15, st["audio_speech_dbfs"])
        self.assertEqual(st["audio_gain_db"], 0.0)  # normal level: untouched
        off = self._stats("audio_conditioning=0", pcm)
        self.assertEqual(off["audio_conditioning"], 0)

    def test_quiet_input_gets_gain(self) -> None:
        from sherpa_embed_asr.audio_io import read_wav

        pcm, _ = read_wav(WAV)
        quiet = np.concatenate([pcm * 0.03] * 3).astype(np.float32)  # about -30 dB
        st = self._stats("", quiet)
        self.assertGreater(st["audio_gain_db"], 5.0)


if __name__ == "__main__":
    unittest.main()
