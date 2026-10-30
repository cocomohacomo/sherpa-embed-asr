"""Unit tests for LFM3 polish helpers (no GGUF required)."""

from __future__ import annotations

import unittest
from pathlib import Path

from asr_sherpa_lfm.polish import (
    PolishConfig,
    _clean_output,
    _parse_cli_stdout,
    build_polish_worker,
    find_llama_cli,
    find_llama_server,
)
from asr_sherpa_lfm.pipeline import AsrHarnessConfig


class PolishConfigTests(unittest.TestCase):
    def test_from_default_json(self) -> None:
        root = Path(__file__).resolve().parents[2]
        cfg = AsrHarnessConfig.from_json(root / "configs" / "asr_default.json")
        self.assertEqual(cfg.polish.family, "lfm3")
        self.assertEqual(cfg.polish.runtime, "gguf")
        resolved = cfg.resolve(root)
        self.assertTrue(resolved.polish.gguf_path.endswith(".gguf"))

    def test_clean_output(self) -> None:
        self.assertEqual(_clean_output("こんにちは。", fallback="x"), "こんにちは。")
        self.assertEqual(_clean_output("", fallback="元"), "元")
        self.assertEqual(
            _clean_output("</think>今日はいい天気です。", fallback="x"),
            "今日はいい天気です。",
        )

    def test_parse_cli_stdout(self) -> None:
        raw = (
            "Loading model...\n"
            "> きょうは いい てんき です\n"
            "</think>きょうはいいてんきです。\n"
            "[ Prompt: 1 t/s | Generation: 1 t/s ]\n"
            "Exiting...\n"
        )
        self.assertEqual(
            _parse_cli_stdout(raw, "きょうは いい てんき です", "元"),
            "きょうはいいてんきです。",
        )

    def test_unavailable_without_gguf(self) -> None:
        cfg = PolishConfig(gguf_path="models/polish/__missing__.gguf")
        self.assertIsNone(build_polish_worker(cfg, root=Path(".")))

    def test_find_llama_under_tools(self) -> None:
        root = Path(__file__).resolve().parents[2]
        server = root / "tools" / "llama.cpp" / "llama-server.exe"
        cli = root / "tools" / "llama.cpp" / "llama-cli.exe"
        if server.is_file():
            self.assertEqual(find_llama_server(root), server.resolve())
        if cli.is_file():
            self.assertEqual(find_llama_cli(root), cli.resolve())


if __name__ == "__main__":
    unittest.main()
