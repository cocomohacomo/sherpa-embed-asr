"""The C++ transducer (src/transducer.hpp) against sherpa-onnx's recognizer on the same model.

apps/asr_native_check.cpp decodes a recording piece by piece with both and fails when more than
5 % of the characters differ (rounding flips a near-tie now and then: the int8 encoder does that
between two CPUs as well), or when threads that share one loaded model get other results.
"""

from __future__ import annotations

import re
import subprocess
import unittest

from native_build import REPO, binary, has_sherpa, subprocess_env
from sherpa_embed_asr.install_root import ASR_MODEL_FILES, asr_model_dir

MODEL = asr_model_dir(REPO)
WAV = REPO / "testdata/fixtures/ja_meeting_synth_16k.wav"
CHECK = binary("asr_native_check")
READY = CHECK is not None and has_sherpa() and (MODEL / ASR_MODEL_FILES[1]).is_file()


@unittest.skipUnless(READY, "asr_native_check not built or model missing")
class NativeDecoderTests(unittest.TestCase):
    def _check(self, *args: str) -> str:
        p = subprocess.run(
            [str(CHECK), str(MODEL), str(WAV), "--sec", "6", "--threads", "2",
             "--decoder", str(MODEL / ASR_MODEL_FILES[1]), *args],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=subprocess_env(), timeout=600,
        )
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr[-2000:])
        self.assertGreater(int(re.search(r"characters: (\d+)", p.stdout).group(1)), 80)
        return p.stdout

    def test_beam_search_and_shared_model(self) -> None:
        self.assertIn("3 threads on one model: 0 other results", self._check("--parallel", "3"))

    def test_beam_search_with_hotwords(self) -> None:
        self._check("--hotwords", "新 し い 機 能 :3\n会 議 :8/試 験 計 画 :2/人 工 :6")

    def test_greedy_with_blank_penalty(self) -> None:
        self._check("--greedy", "--blank", "0.3")


if __name__ == "__main__":
    unittest.main()
