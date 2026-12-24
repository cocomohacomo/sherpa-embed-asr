"""Phase 19: transcript export, char timestamps, live re-clustering."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from native_build import binary, subprocess_env
from sherpa_embed_asr.diarization import DiarizationConfig, OnlineSpeakerClusterer
from sherpa_embed_asr.transcript import TranscriptStore
from sherpa_embed_asr.install_root import asr_model_dir

REPO = Path(__file__).resolve().parents[2]


def _final(t0, t1, spk, text, chars=()):  # noqa: ANN001, ANN202
    return {"type": "final", "speech_t0": t0, "speech_t1": t1, "spk_id": spk, "text": text,
            "chars": [{"c": c, "t": t} for c, t in chars]}


class ExportFormatTests(unittest.TestCase):
    def setUp(self) -> None:
        self.t = TranscriptStore()
        for ev in (
            _final(0.5, 2.0, "spk_0", "こんにちは。", [("こ", 0.5), ("ん", 0.62)]),
            _final(2.2, 3.5004, "spk_0", "今日は、"),
            _final(3.6, 3661.25, "spk_1", 'はい"よろしく'),
            _final(5.0, 5.1, "spk_1", "  "),  # empty → ignored
        ):
            self.t.add_event(ev)
        # live spk_0 at 2.2–3.5 was really a second voice
        self.t.add_event({"type": "speaker_relabel", "final": True, "segments": [
            {"t0": 0.5, "t1": 2.0, "from": "spk_0", "to": "spk_0"},
            {"t0": 2.2, "t1": 3.5, "from": "spk_0", "to": "spk_2"},
            {"t0": 3.6, "t1": 3661.0, "from": "spk_1", "to": "spk_1"},
        ]})

    def test_corrected_speakers(self) -> None:
        self.assertEqual([self.t.speaker_of(s) for s in self.t.segments], ["spk_0", "spk_2", "spk_1"])
        self.assertEqual(self.t.speakers(), ["spk_0", "spk_2", "spk_1"])

    def test_srt_vtt_txt(self) -> None:
        self.assertEqual(
            self.t.to_srt(),
            "1\n00:00:00,500 --> 00:00:02,000\n[spk_0] こんにちは。\n\n"
            "2\n00:00:02,200 --> 00:00:03,500\n[spk_2] 今日は、\n\n"
            '3\n00:00:03,600 --> 01:01:01,250\n[spk_1] はい"よろしく\n\n',
        )
        self.assertTrue(self.t.to_vtt().startswith("WEBVTT\n\n00:00:00.500 --> 00:00:02.000\n<v spk_0>こんにちは。"))
        self.assertEqual(
            self.t.to_text(),
            '[00:00:00] spk_0: こんにちは。\n[00:00:02] spk_2: 今日は、\n[00:00:03] spk_1: はい"よろしく\n',
        )

    def test_json_is_valid_and_has_chars(self) -> None:
        d = json.loads(self.t.to_json())
        self.assertEqual(d["speakers"], ["spk_0", "spk_2", "spk_1"])
        self.assertEqual(d["segments"][0]["chars"], [{"c": "こ", "t": 0.5}, {"c": "ん", "t": 0.62}])
        self.assertEqual(d["segments"][1]["speaker_live"], "spk_0")
        self.assertEqual(d["segments"][1]["speaker"], "spk_2")
        with self.assertRaises(ValueError):
            self.t.export("docx")

    def test_without_diarization(self) -> None:
        t = TranscriptStore()
        t.add_event({"type": "final", "speech_t0": 1.0, "speech_t1": 2.0, "text": "テスト。"})
        self.assertEqual(t.to_srt(), "1\n00:00:01,000 --> 00:00:02,000\nテスト。\n\n")
        self.assertEqual(t.to_text(), "[00:00:01] テスト。\n")


class NormalizedTranscriptTests(unittest.TestCase):
    def test_model_free_native_parity_golden_fixture(self) -> None:
        # This exact fixture and byte strings are mirrored by
        # TestTranscriptAndBookBytes in tests/cpp/unit_tests.cpp.
        t = TranscriptStore()
        t.add_event(_final(1.0, 2.5, "spk_1", "こんにちは", [("こ", 1.1), ("ん", 1.2)]))
        t.add_event(_final(2.6, 3.0, "spk_1", "えー"))
        t.segments[0].backchannel = True
        t.add_event({"type": "normalized", "speech_t0": 1.0, "speech_t1": 2.5, "text": "今日は"})
        t.add_event({"type": "normalized", "speech_t0": 2.6, "speech_t1": 3.0, "text": ""})
        t.add_event({"type": "speaker_relabel", "segments": [
            {"t0": 1.0, "t1": 2.5, "from": "spk_1", "to": "spk_2"}
        ]})

        expected_json = (
            '{"version":1,"speakers":["spk_2","spk_1"],"segments":[\n'
            '{"start":1.000,"end":2.500,"speaker":"spk_2","speaker_live":"spk_1",'
            '"text":"こんにちは","normalized":"今日は","overlapped":false,"backchannel":true,'
            '"chars":[{"c":"こ","t":1.100},{"c":"ん","t":1.200}]},\n'
            '{"start":2.600,"end":3.000,"speaker":"spk_1","speaker_live":"spk_1",'
            '"text":"えー","normalized":"","overlapped":false,"backchannel":false,"chars":[]}\n]}\n'
        )
        self.assertEqual(t.to_json(), expected_json)
        self.assertEqual(t.to_srt(), "1\n00:00:01,000 --> 00:00:02,500\n[spk_2] 今日は\n\n")
        self.assertEqual(t.to_vtt(), "WEBVTT\n\n00:00:01.000 --> 00:00:02.500\n<v spk_2>今日は\n\n")
        self.assertEqual(t.to_text(), "[00:00:01] spk_2: 今日は\n")

    @unittest.skip("spec not implemented: SRT without the speaker tag for one speaker (VTT/text keep it)")
    def test_normalized_text_is_separate_and_empty_body_is_hidden(self) -> None:
        t = TranscriptStore()
        t.add_event(_final(0.0, 0.8, "spk_0", "えーと、"))
        t.add_event(_final(1.0, 2.0, "spk_0", "今日は晴れです。"))
        t.add_event({
            "type": "normalized", "speech_t0": 0.0, "speech_t1": 0.8, "text": ""
        })
        t.add_event({
            "type": "normalized", "speech_t0": 1.0, "speech_t1": 2.0, "text": "今日は晴天です。"
        })

        rows = json.loads(t.to_json())["segments"]
        self.assertEqual(rows[0]["text"], "えーと、")
        self.assertEqual(rows[0]["normalized"], "")
        self.assertEqual(rows[1]["text"], "今日は晴れです。")
        self.assertEqual(rows[1]["normalized"], "今日は晴天です。")
        self.assertEqual(t.to_srt(), "1\n00:00:01,000 --> 00:00:02,000\n今日は晴天です。\n\n")
        self.assertEqual(t.to_text(), "[00:00:01] spk_0: 今日は晴天です。\n")
        self.assertEqual(t.to_vtt(), "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n<v spk_0>今日は晴天です。\n\n")

    def test_cue_text_is_one_escaped_line(self) -> None:
        t = TranscriptStore()
        t.add_event(_final(0.0, 1.0, "", "R&D <甲>\n\n乙"))
        self.assertEqual(t.to_srt(), "1\n00:00:00,000 --> 00:00:01,000\nR&D <甲> 乙\n\n")
        self.assertEqual(t.to_vtt(), "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nR&amp;D &lt;甲&gt; 乙\n\n")

    def test_applied_correction_updates_original_without_erasing_normalized(self) -> None:
        t = TranscriptStore()
        t.add_event(_final(2.0, 3.0, "spk_1", "旧表記"))
        t.add_event({"type": "normalized", "t0": 2.0, "t1": 3.0, "text": "正規表記"})
        t.add_event({"type": "correction", "applied": True, "t0": 2.0, "t1": 3.0, "text": "訂正後"})
        row = json.loads(t.to_json())["segments"][0]
        self.assertEqual(row["text"], "訂正後")
        self.assertEqual(row["normalized"], "正規表記")
        self.assertEqual(t.to_text(), "[00:00:02] spk_1: 正規表記\n")


    def test_late_events_only_mutate_their_target_segment(self) -> None:
        t = TranscriptStore()
        t.add_event(_final(0.0, 1.0, "spk_0", "raw0", [("r", 0.1)]))
        t.add_event(_final(2.0, 3.0, "spk_1", "raw1"))

        t.add_event({"type": "normalized", "t0": 0.0, "t1": 1.0, "text": "normalized0"})
        t.add_event({"type": "correction", "applied": False, "t0": 0.0, "t1": 1.0,
                     "text": "ignored"})
        t.add_event({"type": "correction", "applied": True, "t0": 0.0, "t1": 1.0,
                     "text": "corrected0"})
        t.add_event({"type": "normalized", "t0": 8.0, "t1": 9.0, "text": "orphan"})
        t.add_event(_final(4.0, 5.0, "spk_2", "later"))
        t.add_event({"type": "speaker_relabel", "segments": [
            {"t0": 0.0, "t1": 1.0, "from": "spk_0", "to": "spk_A"}
        ]})

        rows = json.loads(t.to_json())["segments"]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["text"], "corrected0")
        self.assertEqual(rows[0]["normalized"], "normalized0")
        self.assertEqual(rows[0]["speaker"], "spk_A")
        self.assertEqual(rows[0]["speaker_live"], "spk_0")
        self.assertEqual(rows[0]["chars"], [{"c": "r", "t": 0.1}])
        self.assertEqual(rows[1]["text"], "raw1")
        self.assertIsNone(rows[1].get("normalized"))
        self.assertEqual(rows[1]["speaker"], "spk_1")
        self.assertEqual(rows[2]["text"], "later")


class LiveRelabelTests(unittest.TestCase):
    def test_prototypes_follow_the_correction(self) -> None:
        rng = np.random.default_rng(0)
        a = np.zeros(64)
        a[0] = 1.0
        b = np.zeros(64)
        b[0], b[1] = 0.45, np.sqrt(1 - 0.45**2)

        def voice(base):  # noqa: ANN001, ANN202
            v = base + 0.05 * rng.standard_normal(64)
            return (v / np.linalg.norm(v)).astype(np.float32)

        d = OnlineSpeakerClusterer(DiarizationConfig(live_relabel_sec=30.0))
        d._new_speaker(voice(a), 0.0)  # noqa: SLF001 — spk_0 exists live
        t = 0.0
        for k in range(12):  # both voices labelled spk_0 live
            d._record(voice(a if k % 2 == 0 else b), t, t + 3.0, "spk_0")  # noqa: SLF001
            t += 3.5
        self.assertIsNone(d.maybe_live_relabel(10.0))  # too early
        segs = d.maybe_live_relabel(t)
        self.assertIsNotNone(segs)
        self.assertEqual({s[3] for s in segs[1::2]}, {"spk_1"})
        ids = sorted(p.spk_id for p in d._prototypes)  # noqa: SLF001
        self.assertEqual(ids, ["spk_0", "spk_1"])
        # a new piece of the hidden voice now matches its own prototype
        sims = d._similarities(voice(b))  # noqa: SLF001
        self.assertEqual(d._prototypes[int(np.argmax(sims))].spk_id, "spk_1")  # noqa: SLF001
        # the final relabel keeps "from" = what was emitted live
        self.assertTrue(all(s[2] == "spk_0" for s in d.relabel()))


BIN = binary("asr_events_jsonl") or REPO / "build" / "asr_events_jsonl"
EMB = REPO / "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
ASR = asr_model_dir(REPO) / "tokens.txt"


def _native_asr() -> bool:
    from test_native_abi import NATIVE_ASR

    return NATIVE_ASR


@unittest.skipUnless(_native_asr() and EMB.is_file() and ASR.is_file(), "native ASR build or models missing")
class NativeExportParityTests(unittest.TestCase):
    def test_python_and_native_exports_are_identical(self) -> None:
        import importlib.util

        from sherpa_embed_asr.der_eval import _read_wav_f32
        from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr

        from test_native_abi import SEG, write_two_voice_wav

        del importlib
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "two.wav"
            write_two_voice_wav(wav, gap_sec=0.2)
            env = subprocess_env()
            opts = (
                f"embedding_model={EMB};segmentation_model={SEG};emit_partials=0;"
                f"punct_model={REPO / 'configs/punct_ja_conv.bin'};live_relabel_sec=5;seibunka=0;correction_suggest=0;audio_conditioning=0;asr_native_decode=0"
            )
            subprocess.run(
                [str(BIN), str(wav), "--diarization", "--options", opts, "--model-dir", str(ASR.parent),
                 "--vad", str(REPO / "models/silero_vad.int8.onnx"), "--export-dir", tmp],
                capture_output=True, text=True, encoding="utf-8", env=env, check=True, cwd=REPO,
            )
            cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_diarization.json")
            cfg.emit_partials = False
            cfg.parallel_workers = 1
            cfg.embedding_model = str(EMB)
            cfg.diarization_live_relabel_sec = 5.0
            eng = SimulateStreamingAsr(cfg.resolve(REPO))
            finals: list[dict] = []
            eng.on_event = lambda ev: finals.append(ev) if ev["type"] == "final" else None
            eng.init()
            pcm, _ = _read_wav_f32(wav)
            for i in range(0, pcm.size, 1600):
                eng.push_pcm(pcm[i : i + 1600])
            eng.flush()
            self.assertTrue(finals and finals[0]["chars"])
            ts = [c["t"] for c in finals[0]["chars"]]
            self.assertEqual(ts, sorted(ts))
            self.assertTrue(finals[0]["speech_t0"] - 1.0 <= ts[0] <= finals[0]["speech_t1"])
            for fmt in ("json", "srt", "vtt", "txt"):
                with self.subTest(fmt=fmt):
                    native = (Path(tmp) / f"transcript.{fmt}").read_text(encoding="utf-8")
                    self.assertEqual(native, eng.transcript.export(fmt))
            self.assertGreaterEqual(len(json.loads(eng.transcript.to_json())["speakers"]), 2)


if __name__ == "__main__":
    unittest.main()
