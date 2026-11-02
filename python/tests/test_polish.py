"""Unit tests for LLM polish helpers (no GGUF required)."""

from __future__ import annotations

import unittest
from pathlib import Path

from sherpa_embed_asr.polish import (
    STAGE_FILLER,
    STAGE_KEBA,
    STAGE_NORMALIZE,
    STAGE_SUMMARIZE,
    PolishConfig,
    _clean_output,
    _parse_cli_stdout,
    build_polish_worker,
    find_llama_cli,
    find_llama_server,
    normalize_stage,
    polish_wants_worker,
    resolve_stages,
)
from sherpa_embed_asr.pipeline import AsrHarnessConfig


class PolishConfigTests(unittest.TestCase):
    def test_from_default_json(self) -> None:
        root = Path(__file__).resolve().parents[2]
        cfg = AsrHarnessConfig.from_json(root / "configs" / "asr_default.json")
        self.assertEqual(cfg.polish.family, "llm")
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

    def test_resolve_stages_presets(self) -> None:
        self.assertEqual(resolve_stages("off"), [])
        self.assertEqual(resolve_stages("keba"), [STAGE_KEBA])
        self.assertEqual(resolve_stages("a"), [STAGE_KEBA])
        self.assertEqual(resolve_stages("b"), [STAGE_FILLER])
        self.assertEqual(resolve_stages("c"), [STAGE_NORMALIZE])
        self.assertEqual(
            resolve_stages("clean"),
            [STAGE_KEBA, STAGE_FILLER],
        )
        self.assertEqual(
            resolve_stages("formal"),
            [STAGE_KEBA, STAGE_FILLER, STAGE_NORMALIZE],
        )
        self.assertEqual(resolve_stages("summarize"), [])
        self.assertEqual(
            resolve_stages("off", ["keba", "normalize"]),
            [STAGE_KEBA, STAGE_NORMALIZE],
        )

    def test_normalize_stage_aliases(self) -> None:
        self.assertEqual(normalize_stage("seibun"), STAGE_NORMALIZE)
        self.assertEqual(normalize_stage("summary"), STAGE_SUMMARIZE)

    def test_polish_wants_worker(self) -> None:
        off = PolishConfig()
        self.assertFalse(polish_wants_worker("off", off))
        self.assertTrue(polish_wants_worker("formal", off))
        sum_cfg = PolishConfig(summarize_on_flush=True)
        self.assertTrue(polish_wants_worker("off", sum_cfg))


if __name__ == "__main__":
    unittest.main()
