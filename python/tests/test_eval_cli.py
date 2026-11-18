"""Unified eval CLI, shared config loading and WAV I/O (no models needed)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from sherpa_embed_asr import audio_io, eval as eval_cli
from sherpa_embed_asr.eval_common import apply_overrides, load_harness_config, parse_value
from sherpa_embed_asr.meeting_eval import cp_errors, summarize
from sherpa_embed_asr.pipeline import AsrHarnessConfig


class EvalDispatchTests(unittest.TestCase):
    def test_every_command_resolves_to_a_main(self) -> None:
        for name in list(eval_cli.COMMANDS) + list(eval_cli.ALIASES):
            with self.subTest(command=name):
                self.assertTrue(callable(eval_cli.resolve(name)))

    def test_usage_and_unknown_command(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(eval_cli.main(["--help"]), 0)
        self.assertIn("compare-suite", out.getvalue())
        with redirect_stderr(io.StringIO()):
            self.assertEqual(eval_cli.main(["nope"]), 2)

    def test_cer_text_only_through_the_dispatcher(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ref, hyp = Path(tmp, "ref.txt"), Path(tmp, "hyp.txt")
            ref.write_text("こんにちは、世界！", encoding="utf-8")
            hyp.write_text("こんにちは世界", encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                rc = eval_cli.main(["cer", "--ref", str(ref), "--hyp", str(hyp)])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["cer"], 0.0)


class ConfigOverrideTests(unittest.TestCase):
    def test_values_are_coerced_to_the_field_type(self) -> None:
        cfg = AsrHarnessConfig()
        apply_overrides(
            cfg,
            [
                "early_commit_sec=6",
                "turn_commit=0",
                "punctuation=rule",
                "short_text_min_logprob=off",
                "parallel_workers=2",
            ],
        )
        self.assertEqual(cfg.early_commit_sec, 6.0)
        self.assertIsInstance(cfg.early_commit_sec, float)
        self.assertIs(cfg.turn_commit, False)
        self.assertEqual(cfg.punctuation, "rule")
        self.assertIsNone(cfg.short_text_min_logprob)
        self.assertEqual(cfg.parallel_workers, 2)

    def test_unknown_or_malformed_overrides_fail(self) -> None:
        for bad in ("no_such_field=1", "early_commit_sec", "polish=x", "resolve=1", "early_commit_sec=abc"):
            with self.subTest(item=bad), self.assertRaises(ValueError):
                apply_overrides(AsrHarnessConfig(), [bad])

    def test_named_but_missing_config_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_harness_config(Path("configs/typo.json"), Path(tmp))
            # Default config missing (bare folder): dataclass defaults.
            cfg = load_harness_config(None, Path(tmp), resolve=False, emit_partials=False)
            self.assertFalse(cfg.emit_partials)

    def test_config_relative_to_root_with_fixed_fields_and_sets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            (root / "configs/x.json").write_text(json.dumps({"vad": {"threshold": 0.4}}), encoding="utf-8")
            cfg = load_harness_config(
                Path("configs/x.json"),
                root,
                provider="cpu",
                overrides=["emit_partials=true"],
                emit_partials=False,
            )
        self.assertTrue(cfg.emit_partials)  # --set wins over fixed fields
        self.assertTrue(Path(cfg.vad_model_path).is_absolute())

    def test_parse_value(self) -> None:
        self.assertEqual(parse_value("3"), 3)
        self.assertEqual(parse_value("0.5"), 0.5)
        self.assertIs(parse_value("TRUE"), True)
        self.assertIsNone(parse_value("null"))
        self.assertEqual(parse_value("piece"), "piece")


class AudioIoTests(unittest.TestCase):
    def test_roundtrip_stereo_downmix_and_resample(self) -> None:
        import wave

        with tempfile.TemporaryDirectory() as tmp:
            mono = Path(tmp, "m.wav")
            tone = (0.5 * np.sin(np.arange(8000) * 2 * np.pi * 440 / 8000)).astype(np.float32)
            audio_io.write_wav(mono, tone, 8000)
            pcm, sr = audio_io.read_wav(mono)
            self.assertEqual(sr, 8000)
            self.assertLess(float(np.max(np.abs(pcm - tone))), 1e-3)
            up = audio_io.read_wav_mono(mono, 16000)
            self.assertAlmostEqual(up.size, 16000, delta=2)

            stereo = Path(tmp, "s.wav")
            ints = (np.stack([tone, -tone], axis=1) * 32767).astype("<i2")
            with wave.open(str(stereo), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(8000)
                wf.writeframes(ints.tobytes())
            pcm, _ = audio_io.read_wav(stereo)
            self.assertEqual(pcm.size, tone.size)
            self.assertLess(float(np.max(np.abs(pcm))), 1e-3)

    def test_8_24_32_bit_pcm_are_read(self) -> None:
        import wave

        want = np.array([0.0, 0.5, -0.5, -1.0], dtype=np.float32)
        frames = {
            1: (np.array([128, 192, 64, 0], np.uint8)).tobytes(),
            3: b"".join(int(v * (1 << 23)).to_bytes(3, "little", signed=True) for v in want),
            4: (want.astype(np.float64) * (1 << 31)).astype("<i4").tobytes(),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for width, data in frames.items():
                p = Path(tmp, f"w{width}.wav")
                with wave.open(str(p), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(width)
                    wf.setframerate(16000)
                    wf.writeframes(data)
                pcm, sr = audio_io.read_wav(p)
                self.assertEqual(sr, 16000)
                np.testing.assert_allclose(pcm, want, atol=1e-6, err_msg=f"{width * 8}-bit")
            bad = Path(tmp, "bad.wav")
            bad.write_bytes(b"not a wav")
            with self.assertRaises(ValueError):
                audio_io.read_audio(bad)


class MeetingEvalTests(unittest.TestCase):
    def test_cp_errors_picks_the_best_mapping(self) -> None:
        ref = {"A": "あいう", "B": "かきく"}
        hyp = {"spk1": "かきく", "spk0": "あいう", "spk2": "さ"}
        # spk2 is unmatched: its character counts as an insertion.
        self.assertEqual(cp_errors(ref, hyp), 1)
        self.assertEqual(cp_errors({}, {}), 0)

    def test_summarize_without_reference_text_does_not_divide_by_zero(self) -> None:
        row = dict(ref_chars=0, err=0, cp_err=None, der=None, der_rel=None, cp_err_rel=None,
                   der_tail=None, lat=[], turn_commits=0, finals=0)
        out = summarize({"m": row})
        self.assertIsNone(out["cer"])


if __name__ == "__main__":
    unittest.main()
