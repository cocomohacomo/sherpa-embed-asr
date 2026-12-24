"""Unit tests for suite compare helpers (no live suite / models)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from sherpa_embed_asr.compare_suite import (
    discover_suite_launcher,
    maybe_attach_cer,
    normalize_suite_result,
    run_suite_baseline,
    write_table,
)


class NormalizeSuiteResultTests(unittest.TestCase):
    def test_transcript_result_shape(self) -> None:
        data = {
            "text": "こんにちは",
            "rtf": 0.78,
            "meets_realtime_budget": True,
            "audio_seconds": 10.0,
            "processing_seconds": 7.8,
            "warnings": [],
            "segments": [{"start": 0, "end": 1, "text": "こんにちは"}],
            "turns": [],
        }
        row = normalize_suite_result(
            data,
            wav=Path("a.wav"),
            preset="windows_uhd",
            asr_device="GPU",
        )
        self.assertEqual(row["backend"], "whisper-diarization-suite")
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["rtf"], 0.78)
        self.assertTrue(row["passes_rtf_gate"])
        self.assertEqual(row["segment_count"], 1)

    def test_rtf_gate_fail(self) -> None:
        row = normalize_suite_result(
            {"rtf": 1.5, "audio_seconds": 1, "processing_seconds": 1.5},
            wav=Path("a.wav"),
            preset=None,
            asr_device="CPU",
        )
        self.assertFalse(row["passes_rtf_gate"])


class CerAttachTests(unittest.TestCase):
    def test_attach_cer(self) -> None:
        row = maybe_attach_cer({"text": "こんにちは世界"}, "こんにちは、世界！")
        self.assertEqual(row["cer"], 0.0)
        self.assertTrue(row["passes_cer_gate"])


class DiscoverAndStubTests(unittest.TestCase):
    def test_missing_suite_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nope"
            row = run_suite_baseline(Path("x.wav"), missing)
            self.assertEqual(row["status"], "unavailable")

    def test_discover_cli_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli = (
                root
                / "src"
                / "whisper_diarization_suite"
                / "cli.py"
            )
            cli.parent.mkdir(parents=True)
            cli.write_text("# stub\n", encoding="utf-8")
            # An installed suite (`wds` on PATH) wins by design; test the layout.
            with mock.patch("shutil.which", return_value=None):
                launcher = discover_suite_launcher(root)
            self.assertIsNotNone(launcher)
            assert launcher is not None
            self.assertIn("whisper_diarization_suite.cli", " ".join(launcher))

    def test_write_table_json_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rows = [{"a": 1, "b": [2, 3]}]
            jp = Path(tmp) / "out.json"
            cp = Path(tmp) / "out.csv"
            write_table(rows, jp)
            write_table(rows, cp)
            self.assertEqual(json.loads(jp.read_text(encoding="utf-8")), rows)
            self.assertIn("a", cp.read_text(encoding="utf-8"))


class HostInfoTests(unittest.TestCase):
    def test_collect(self) -> None:
        from sherpa_embed_asr.host_info import collect_host_info

        info = collect_host_info()
        self.assertIn("platform", info)
        self.assertIn("onnxruntime_providers", info)
        self.assertEqual(info["gates"]["rtf_max"], 1.2)


class SuiteRootTests(unittest.TestCase):
    def test_unset_root_is_reported_not_the_current_folder(self) -> None:
        from sherpa_embed_asr import compare_suite as cs

        env = {k: v for k, v in os.environ.items() if k != "WHISPER_DIARIZATION_SUITE_ROOT"}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(cs, "run_zipformer", return_value={"backend": "x"}), \
                mock.patch.object(cs, "run_suite_baseline") as suite:
            out = Path(tmp) / "c.json"
            self.assertEqual(cs.main(["a.wav", "--out", str(out)]), 0)
            rows = json.loads(out.read_text(encoding="utf-8"))
        suite.assert_not_called()
        self.assertIn("--suite-root", rows[1]["reason"])


if __name__ == "__main__":
    unittest.main()
