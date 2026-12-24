"""C++ ASR pool (parallel_workers > 1, docs/ASR_PATH_PLAN.md §5).

The pool decodes queued utterances ahead while one worker labels and emits
them in stream order, so the events must be exactly those of the serial
path (parallel_workers=1), with and without diarization.
"""

from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

from native_build import binary, has_sherpa, subprocess_env
from sherpa_embed_asr.install_root import asr_model_dir

REPO = Path(__file__).resolve().parents[2]
BIN = binary("asr_events_jsonl")
ASR = asr_model_dir(REPO) / "tokens.txt"
EMB = REPO / "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
WAV = REPO / "testdata/fixtures/ja_meeting_synth_16k.wav"


def _events(options: str, diarization: bool) -> list[str]:
    cmd = [str(BIN), str(WAV), "--options", options]
    if diarization:
        cmd.insert(2, "--diarization")
    out = subprocess.run(cmd, cwd=REPO, env=subprocess_env(), capture_output=True, text=True,
                         encoding="utf-8", timeout=600, check=True)
    # llm_context (schema /2) carries the final's wall-clock time: differs between runs
    lines = [re.sub(r'\\*"t[01]_unix\\*":[-0-9.e+]+,?', "", line) for line in out.stdout.splitlines() if line.strip()]
    # corrections come from the text worker, asynchronously to the ASR path under
    # test: their place in the stream depends on timing, so they are compared as a set
    asyncs = [x for x in lines if '"type":"correction"' in x or '\\"kind\\":\\"correction\\"' in x]
    return [x for x in lines if x not in asyncs] + sorted(asyncs)


@unittest.skipUnless(BIN is not None and has_sherpa() and ASR.is_file(),
                     "native build with sherpa-onnx and the JA models required")
class AsrPoolTests(unittest.TestCase):
    def _same(self, base: str, diarization: bool) -> None:
        # 正文化 events come from the text worker, asynchronously to the ASR
        # path under test: their place in the stream depends on timing.
        # The same ORT threads per decode on both sides: another
        # count rounds the floats differently (a confidence at a threshold can flip)
        base += ";seibunka=0;asr_pool_threads=2"
        serial = _events(base + ";parallel_workers=1", diarization)
        self.assertTrue(any('"type":"final"' in e for e in serial), "no final at all")
        for workers in (2, 4):
            with self.subTest(workers=workers):
                self.assertEqual(_events(base + f";parallel_workers={workers}", diarization), serial)

    def test_pool_matches_serial_without_diarization(self) -> None:
        self._same("emit_partials=0;llm_context=1", False)

    @unittest.skipUnless(EMB.is_file(), "speaker embedding model required")
    def test_pool_matches_serial_with_diarization(self) -> None:
        self._same("config=configs/asr_diarization_der.json;emit_partials=0", True)

    @unittest.skipUnless(EMB.is_file(), "speaker embedding model required")
    def test_pool_matches_serial_piece_mode(self) -> None:
        self._same("config=configs/asr_diarization_der.json;emit_partials=0;asr_unit=piece", True)


if __name__ == "__main__":
    unittest.main()
