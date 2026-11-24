"""llm_context completeness through the C++ engine (docs/LLM_INTERFACE.md).

With llm_context=1 every FINAL is followed by its llm_context record, and every
later change of a final (NORMALIZED, CORRECTION, a speaker change) reaches the
host as an llm_update of that final's id — none missing, none for an unknown
id — whatever the finalization mode (serial / worker, text in the final or
after it).
"""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

from native_build import binary, has_sherpa, subprocess_env

REPO = Path(__file__).resolve().parents[2]
BIN = binary("asr_events_jsonl")
ASR = REPO / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/tokens.txt"
WAV = REPO / "testdata/fixtures/multi_spk_synth_16k.wav"


def _run(options: str) -> list[dict]:
    out = subprocess.run([str(BIN), str(WAV), "--options", options], cwd=REPO, env=subprocess_env(),
                         capture_output=True, text=True, encoding="utf-8", timeout=600, check=True)
    return [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]


@unittest.skipUnless(BIN and has_sherpa() and ASR.is_file(), "native engine and models required")
class LlmContextEventTests(unittest.TestCase):
    def _check(self, options: str) -> None:
        ev = _run("emit_partials=0;llm_context=1;correction_suggest=1;" + options)
        finals = [e for e in ev if e["type"] == "final"]
        self.assertTrue(finals)
        recs = [(i, json.loads(e["text"])) for i, e in enumerate(ev) if e["type"] == "llm_context"]
        ctx = [(i, r) for i, r in recs if r["type"] == "llm_context"]
        upd = [r for _, r in recs if r["type"] == "llm_update"]
        # one record per final, right after it, same text, ids 1..N
        self.assertEqual(len(ctx), len(finals))
        self.assertEqual([r["id"] for _, r in ctx], list(range(1, len(finals) + 1)))
        for (i, r), f in zip(ctx, finals):
            self.assertEqual(r["text"], f["text"])
            self.assertEqual(ev[i - 1]["type"], "final")
        ids = {r["id"] for _, r in ctx}
        self.assertEqual([u for u in upd if u["id"] not in ids], [])
        # every later change of a final as an update of its id
        kinds = [u["kind"] for u in upd]
        self.assertEqual(kinds.count("normalized"), sum(e["type"] == "normalized" for e in ev))
        self.assertEqual(kinds.count("correction"), sum(e["type"] == "correction" for e in ev))
        for u in upd:
            if u["kind"] == "normalized":
                self.assertIsInstance(u["edits"], dict)  # {"applied": [...], "suggestions": [...]}
            if u["kind"] == "correction":
                self.assertIsInstance(u["prob"], float)

    def test_every_change_of_a_final_reaches_the_llm(self) -> None:
        for options in ("", "parallel_workers=0;final_postprocess=0"):
            with self.subTest(options=options):
                self._check(options)


if __name__ == "__main__":
    unittest.main()
