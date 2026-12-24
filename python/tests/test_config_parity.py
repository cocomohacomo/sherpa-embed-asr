"""One settings schema for Python and C++ (config_schema.json).

The C++ engine reads ``configs/*.json`` through the schema embedded at build
time; ``asr_options_dump`` reports what it ends up with. Every config file,
and the built-in defaults, must agree field by field with
``AsrHarnessConfig``. Defaults exist only in the schema: Python, C++ and the
components start from it, and config files list only overrides.
"""

from __future__ import annotations

import ctypes
import dataclasses
import json
import subprocess
import sys
import typing
import unittest
from pathlib import Path

from native_build import library, load_library
from sherpa_embed_asr.config_schema import MISSING, coerce, entries, lookup, native_name, schema_defaults, table
from sherpa_embed_asr.diarization import DiarizationConfig
from sherpa_embed_asr.events import TurnOptions
from sherpa_embed_asr.pipeline import AsrHarnessConfig

REPO = Path(__file__).resolve().parents[2]
LIB = library() or REPO / "build" / "libsherpa_embed_asr.so"
CONFIGS = sorted((REPO / "configs").glob("asr_*.json"))
_CODE = {".py", ".sh", ".ps1", ".cmd", ".bat", ".yml", ".yaml", ".json", ".toml", ".c", ".h", ".cpp", ".hpp", ".cc", ".cs", ".inc"}
MODEL_FILES = ("encoder", "decoder", "joiner", "tokens")
# Python-only knobs (no C++ counterpart); adding a field forces a choice.
PYTHON_ONLY = {
    # Kana reading of llm_context: the host's job (MeCab / UniDic).
    "llm_context_reading",
    # Phase 20 Python-eval only (native ignores; not a C++ port queue).
    "diarization_frame_refine",
    "diarization_pause_split_sec",
    "diarization_seg_change_split",
    "diarization_seg_change_min_sec",
    "diarization_embedder",
}
EVAL_ONLY = {
    "diarization_frame_refine",
    "diarization_pause_split_sec",
    "diarization_seg_change_split",
    "diarization_seg_change_min_sec",
    "diarization_embedder",
}


def _norm(v):  # noqa: ANN001, ANN202
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "none"
    if isinstance(v, (int, float)):
        return float(v)
    return str(v)


def _same(py, native: str) -> bool:  # noqa: ANN001
    a = _norm(py)
    if isinstance(a, float):
        try:
            return abs(a - float(native)) < 1e-5
        except ValueError:
            return False
    return a == native


class SchemaTests(unittest.TestCase):
    def test_every_python_field_is_in_the_schema(self) -> None:
        keys = {e["key"] for e in entries()}
        fields = {f.name for f in dataclasses.fields(AsrHarnessConfig) if f.init}
        self.assertEqual(fields - keys, set())

    def test_python_only_fields_are_declared(self) -> None:
        only = {e["key"] for e in entries() if e.get("python", True) and not e.get("native") and not e.get("struct")}
        self.assertEqual(only, PYTHON_ONLY)

    def test_eval_only_fields_are_declared(self) -> None:
        marked = {e["key"] for e in entries() if e.get("eval")}
        self.assertEqual(marked, EVAL_ONLY)
        self.assertTrue(EVAL_ONLY <= PYTHON_ONLY)

    def test_canonical_names_map_to_native(self) -> None:
        self.assertEqual(native_name("vad_min_silence_duration"), "vad_min_silence")
        self.assertEqual(native_name("diarization_similarity"), "similarity_threshold")
        self.assertEqual(native_name("hotwords_score"), "hotwords_score")

    def test_from_dict_types_and_paths(self) -> None:
        c = AsrHarnessConfig.from_dict(
            {"vad": {"threshold": "0.4"}, "diarization": {"enabled": True, "soft_cap": 8},
             "short_text_min_logprob": None, "turn_commit": "false"}
        )
        self.assertEqual((c.vad_threshold, c.enable_diarization, c.diarization_soft_cap), (0.4, True, 8))
        self.assertIsNone(c.short_text_min_logprob)
        self.assertFalse(c.turn_commit)
        with self.assertRaises(ValueError):
            AsrHarnessConfig.from_dict({"max_active_paths": "many"})


class DefaultsTests(unittest.TestCase):
    """config_schema.json is the only place a default is written."""

    def test_every_entry_has_a_default(self) -> None:
        for e in entries():
            with self.subTest(key=e["key"]):
                self.assertIn("default", e)
                self.assertNotRegex(str(e["default"]), r"[;\n]")  # C++ option text

    def test_python_defaults_are_the_schema(self) -> None:
        cfg = AsrHarnessConfig()
        hints = typing.get_type_hints(AsrHarnessConfig)
        for e in entries():
            if e.get("python", True):
                want = coerce(e["default"], hints[e["key"]], e["key"])
                got = getattr(cfg, e["key"])
                self.assertEqual((e["key"], got, type(got)), (e["key"], want, type(want)))

    def test_speech_model_is_named_once(self) -> None:
        """Code, scripts and workflows read the default model's name from the
        schema; only documents may repeat it."""
        d = {e["key"]: e["default"] for e in entries()}
        folder = d["model_dir"].rsplit("/", 1)[-1]
        names = [folder, *(d[k] for k in ("encoder", "decoder", "joiner"))]
        from sherpa_embed_asr.install_root import REQUIRED_FILES, asr_model_dir

        self.assertEqual(asr_model_dir("x"), Path("x") / d["model_dir"])
        for k in MODEL_FILES:
            self.assertIn(f"{d['model_dir']}/{d[k]}", REQUIRED_FILES)
        script = REPO / "scripts" / "default_model.py"
        if not script.is_file():
            self.skipTest("package layout, no scripts")
        for what, want in (("dir", [d["model_dir"]]), ("name", [folder]), ("files", [d[k] for k in MODEL_FILES])):
            out = subprocess.run([sys.executable, str(script), what], capture_output=True, text=True, check=True)
            self.assertEqual(out.stdout.split(), want)
        hits = []
        for top in (".github", "apps", "benchmark", "colab", "configs", "csharp", "examples", "include", "python", "scripts",
                    "src", "tests"):
            for p in (REPO / top).rglob("*"):
                if p.suffix.lower() not in _CODE or not p.is_file() or p.name == "config_schema.json":
                    continue
                text = p.read_text(encoding="utf-8", errors="replace")
                hits += [f"{p.relative_to(REPO)}: {n}" for n in names if n in text]
        self.assertEqual(hits, [])

    def test_components_start_at_the_product_default(self) -> None:
        cfg = AsrHarnessConfig()
        bare = DiarizationConfig(
            enabled=True, embedding_model=cfg.embedding_model, segmentation_model=cfg.segmentation_model
        )
        self.assertEqual(cfg.diarization_config(), bare)
        self.assertEqual(cfg.turn_options(), TurnOptions())
        self.assertEqual(TurnOptions().max_gap_seconds, 3.0)  # native-only key, read by Python too

    def test_literal_default_on_a_schema_field_is_rejected(self) -> None:
        class Bad:
            vad_threshold: float = 0.5

        with self.assertRaises(TypeError):
            schema_defaults(Bad)

    def test_config_files_state_only_overrides(self) -> None:
        hints = typing.get_type_hints(AsrHarnessConfig)
        for path in CONFIGS:
            data = json.loads(path.read_text(encoding="utf-8"))
            for e in entries():
                present = [p for p in e["json"] if lookup(data, [p]) is not MISSING]
                with self.subTest(config=path.name, key=e["key"]):
                    self.assertLessEqual(len(present), 1, f"unread duplicate path {present[1:]}")
                    if present:
                        hint = hints.get(e["key"], float)
                        value = coerce(lookup(data, present), hint, e["key"])
                        self.assertNotEqual(value, coerce(e["default"], hint, e["key"]), "restates the default")

    def test_settings_table_is_current(self) -> None:
        doc = (REPO / "docs" / "CONFIG.md").read_text(encoding="utf-8")
        self.assertIn(table(), doc, "regenerate: python -m sherpa_embed_asr.config_schema")


@unittest.skipUnless(LIB.is_file(), "native library not built")
class NativeParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        lib = load_library()
        lib.asr_options_dump.restype = ctypes.c_int
        lib.asr_options_dump.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
        cls.lib = lib

    def dump(self, options: str) -> dict:
        buf = ctypes.create_string_buffer(1 << 16)
        n = self.lib.asr_options_dump(None, options.encode(), buf, len(buf))
        self.assertGreaterEqual(n, 0, buf.value.decode())
        return json.loads(buf.value.decode())

    def diffs(self, cfg: AsrHarnessConfig, native: dict, *, skip_model_files: bool = False) -> list:
        out = []
        for e in entries():
            if not e.get("python", True):
                continue
            key = e["key"]
            value = getattr(cfg, key)
            if e.get("struct"):
                if key in MODEL_FILES:
                    if skip_model_files:
                        continue
                    if "/" not in value:
                        value = f"{cfg.model_dir}/{value}"
                got = native[f"struct:{e['struct']}"]
                if key in MODEL_FILES and got == "":
                    # Unset: the engine joins the schema's file name with model_dir.
                    got = f"{native['struct:model_dir']}/{e['default']}"
            elif e.get("native"):
                got = native[e["native"]]
            else:
                continue
            if not _same(value, got):
                out.append((key, value, got))
        return out

    def test_retired_llm_options_are_accepted_and_not_dumped(self) -> None:
        """Options of the retired in-process LLM / polish: old configs and settings
        packs still name them — accepted (not unknown), no field, not dumped."""
        retired = ("polish_residency=resident;polish_idle_unload_sec=5;correction_lm_surprisal=9;"
                   "correction_candidates=2;correction_comma_delta=-1;correction_repack=0")
        native = self.dump(retired)
        self.assertEqual(native["_unknown"], "")
        for k in ("polish_residency", "correction_repack", "correction_candidates"):
            self.assertNotIn(k, native)

    def test_every_native_option_is_in_the_schema(self) -> None:
        natives = {e.get("native") for e in entries()}
        dumped = {k for k in self.dump("") if not k.startswith(("struct:", "_"))}
        self.assertEqual(dumped - natives, set())

    def test_config_files_read_identically(self) -> None:
        self.assertTrue(CONFIGS)
        for path in CONFIGS:
            with self.subTest(config=path.name):
                native = self.dump(f"config={path};root={REPO}")
                self.assertEqual(native["_unknown"], "")
                self.assertEqual(self.diffs(AsrHarnessConfig.from_json(path), native), [])

    def test_built_in_defaults_agree(self) -> None:
        # C++ builds model file paths from model_dir at engine creation.
        self.assertEqual(self.diffs(AsrHarnessConfig(), self.dump(f"root={REPO}"), skip_model_files=True), [])

    def test_native_only_defaults_are_the_schema(self) -> None:
        native = self.dump(f"root={REPO}")
        for e in entries():
            if not e.get("python", True):
                with self.subTest(key=e["key"]):
                    self.assertTrue(_same(e["default"], native[e["native"]]), (e["default"], native[e["native"]]))

    def test_options_override_the_file_and_accept_both_names(self) -> None:
        path = REPO / "configs" / "asr_diarization.json"
        native = self.dump(f"config={path};root={REPO};vad_min_silence_duration=0.7;similarity_threshold=0.5")
        self.assertAlmostEqual(float(native["vad_min_silence"]), 0.7, places=5)
        self.assertAlmostEqual(float(native["similarity_threshold"]), 0.5, places=5)
        self.assertEqual(native["struct:enable_diarization"], "true")

    def test_non_ascii_config_path(self) -> None:
        # UTF-8 path with non-ASCII folders (Windows: was opened in the ANSI code page).
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "設定 フォルダ" / "asr.json"
            path.parent.mkdir()
            path.write_text(json.dumps({"vad": {"threshold": 0.42}}), encoding="utf-8")
            native = self.dump(f"config={path};root={REPO}")
            self.assertAlmostEqual(float(native["vad_threshold"]), 0.42, places=5)

    def test_missing_config_is_an_error(self) -> None:
        buf = ctypes.create_string_buffer(4096)
        n = self.lib.asr_options_dump(None, f"config=nope.json;root={REPO}".encode(), buf, len(buf))
        self.assertEqual(n, -1)
        self.assertIn("nope.json", buf.value.decode())


if __name__ == "__main__":
    unittest.main()


class GeneratedOptionTableTests(unittest.TestCase):
    """src/option_fields.inc must match config_schema.json (REFACTOR D1)."""

    def test_option_fields_inc_is_current(self) -> None:
        import subprocess
        import sys

        repo = Path(__file__).resolve().parents[2]
        res = subprocess.run([sys.executable, str(repo / "scripts" / "gen_option_table.py"), "--check"],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)

