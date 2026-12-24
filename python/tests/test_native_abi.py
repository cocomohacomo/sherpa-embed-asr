"""Native C ABI ↔ Python reference equivalence (Phase 14).

Runs ``build/asr_events_jsonl`` and the Python engine on the same WAV with
the same settings and requires identical final / speaker / overlap / turn
events. Skipped when the native build or the models are not present.

Build first::

    SHERPA_ONNX_ROOT=<sherpa-onnx with include/ + lib/> cmake -S . -B build
    cmake --build build --parallel
"""

from __future__ import annotations

import json
import re
import os
import subprocess
import unittest
from pathlib import Path

from native_build import binary, has_sherpa, library, load_library, sherpa_wheel_lib, subprocess_env

REPO = Path(__file__).resolve().parents[2]
BIN = binary("asr_events_jsonl") or REPO / "build" / "asr_events_jsonl"
EMB = REPO / "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
SEG = REPO / "models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
ASR = REPO / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/tokens.txt"
WAVS = [
    REPO / "testdata/fixtures/ja_synth_5s.wav",
    REPO / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/test_wavs/1.wav",
    REPO / "testdata/fixtures/multi_spk_synth_16k.wav",
]


def _native_has_sherpa() -> bool:
    """The build was configured with the sherpa-onnx C API (not the ABI shell)."""
    return has_sherpa()


NATIVE_ASR = BIN.is_file() and _native_has_sherpa()


def _sherpa_lib() -> str:
    return sherpa_wheel_lib()


DICT_ENTRIES = [
    {"term": "句読点", "aliases": ["くとうてん"]},
    {"term": "クバネティス", "aliases": []},
    {"term": "Kubernetes", "reading": "くーべるねてす"},
    {"term": "YouTube", "aliases": ["ユーチューブ"]},
    {"term": "ガーデニング", "aliases": []},
    {"term": "ガーデンニング", "aliases": []},
    {"term": "高田馬場", "reading": "たかだのばば"},
]


def _write_dict(tmpdir: str) -> str:
    path = os.path.join(tmpdir, "terms.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(DICT_ENTRIES, fh, ensure_ascii=False)
    return path


def _rows_native(wav: Path, extra: str = "") -> list[tuple]:
    env = subprocess_env()
    # Same settings file as the Python side (shared schema, docs/CONFIG.md).
    opts = (
        f"config={REPO / 'configs/asr_diarization.json'};root={REPO};"
        # the Python engine has no input conditioning (C++ only, docs/AUDIO_CONDITIONING.md)
        # nor the longer lead of a piece after a commit cut (asr_cut_lead_sec, docs/CER_TARGET.md §3)
        f"embedding_model={EMB};segmentation_model={SEG};emit_partials=0;audio_conditioning=0;punct_tidy=0;"
        # nor the deletion guard (asr_redecode_gap_sec: with beam-search finals it restores a dropped
        # phrase in the noisy session, "およそ100億円と…", which the Python engine keeps dropped)
        "asr_cut_lead_sec=0;asr_hole_sec=0;vad_rescue_db=0;asr_redecode_gap_sec=0;"
        # and one recognizer for both: the C++ decoder's rounding flips near-ties (test_native_decoder.py compares it)
        "asr_native_decode=0;" + extra
    )
    out = subprocess.run(
        [str(BIN), str(wav), "--diarization", "--options", opts,
         "--model-dir", str(ASR.parent), "--vad", str(REPO / "models/silero_vad.int8.onnx")],
        capture_output=True, text=True, encoding="utf-8", env=env, check=True, cwd=REPO,
    ).stdout
    rows = []
    for line in out.splitlines():
        ev = json.loads(line)
        t = ev["type"]
        if t == "final":
            rows.append((t, round(ev["speech_t0"], 2), round(ev["speech_t1"], 2), ev["text"], ev["spk_id"]))
        elif t in ("speaker", "overlap"):
            rows.append((t, round(ev["t0"], 2), round(ev["t1"], 2), "", ev["spk_id"] or ""))
        elif t == "turn":
            rows.append((t, round(ev["t0"], 2), round(ev["t1"], 2), ev["text"], ev["spk_id"]))
        elif t == "relabel":
            rows.append((t, round(ev["t0"], 2), round(ev["t1"], 2), ev["other_spk_id"], ev["spk_id"]))
    return rows


def _rows_python(wav: Path, dictionary: str = "", overrides: dict | None = None) -> list[tuple]:
    from sherpa_embed_asr.der_eval import _read_wav_f32
    from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr

    cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_diarization.json")
    cfg.emit_partials = False
    cfg.parallel_workers = 1
    cfg.embedding_model = str(EMB)
    cfg.dictionary_path = dictionary
    for k, v in (overrides or {}).items():
        setattr(cfg, k, v)
    events: list[dict] = []
    eng = SimulateStreamingAsr(cfg.resolve(REPO), on_event=events.append)
    eng.init()
    pcm, _ = _read_wav_f32(wav)
    for i in range(0, pcm.size, 1600):
        eng.push_pcm(pcm[i : i + 1600])
    eng.flush()
    eng.close()
    rows = []
    for ev in events:
        t = ev["type"]
        if t == "final":
            rows.append((t, round(ev["speech_t0"], 2), round(ev["speech_t1"], 2), ev["text"], ev.get("spk_id")))
        elif t in ("speaker", "overlap"):
            rows.append((t, round(ev["t0"], 2), round(ev["t1"], 2), "", ev.get("spk_id") or ""))
        elif t == "turn":
            rows.append((t, round(ev["t0"], 2), round(ev["t1"], 2), ev["kind"], ev.get("spk_id")))
        elif t == "speaker_relabel":
            for x in ev["segments"]:
                rows.append(("relabel", round(x["t0"], 2), round(x["t1"], 2), x["from"], x["to"]))
    return rows


@unittest.skipUnless(
    NATIVE_ASR and EMB.is_file() and SEG.is_file() and ASR.is_file(),
    "native build or models missing",
)
class NativeEquivalenceTests(unittest.TestCase):
    def test_native_events_equal_python(self) -> None:
        for wav in WAVS:
            with self.subTest(wav=wav.name):
                self.assertEqual(_rows_native(wav), _rows_python(wav))

    def test_session_centred_relabel_equals_python(self) -> None:
        """Full engine path with relabel_center: same corrected ids in C++.

        These voices separate either way; the case where centring changes
        the result is test_native_text_parity.SessionCentredRelabelTests.
        """
        import tempfile
        import wave

        import numpy as np

        from sherpa_embed_asr.der_eval import _read_wav_f32

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "five_voices.wav"
            parts = []
            for k in (1, 2, 3, 4, 5, 2, 4):
                parts += [_read_wav_f32(ASR.parent / f"test_wavs/{k}.wav")[0], np.zeros(9600, np.float32)]
            pcm = (np.clip(np.concatenate(parts), -1, 1) * 32767).astype("<i2")
            with wave.open(str(wav), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(pcm.tobytes())
            over = {"diarization_relabel_center": True, "diarization_relabel_center_threshold": 0.2}
            py = _rows_python(wav, overrides=over)
            self.assertTrue(any(r[0] == "relabel" for r in py))
            self.assertEqual(_rows_native(wav, ";relabel_center=1;relabel_center_threshold=0.2"), py)

    def test_native_dictionary_hotwords_equal_python(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = _write_dict(tmp)
            wav = WAVS[1]
            self.assertEqual(_rows_native(wav, f";dictionary={path}"), _rows_python(wav, path))


def write_two_voice_wav(path: Path, gap_sec: float = 0.2) -> None:
    """Two ReazonSpeech test voices, ``gap_sec`` apart (< VAD min_silence)."""
    import wave

    import numpy as np

    from sherpa_embed_asr.der_eval import _read_wav_f32

    def trim(a):  # noqa: ANN001, ANN202
        e = np.convolve(a**2, np.ones(160) / 160, "same")
        i = np.where(e > 1e-4)[0]
        return a[i[0] : i[-1]]

    clips = [trim(_read_wav_f32(ASR.parent / f"test_wavs/{k}.wav")[0]) for k in (2, 3)]
    gap = np.zeros(int(gap_sec * 16000), np.float32)
    pcm = np.concatenate([gap, clips[0], gap, clips[1], gap, clips[0], np.zeros(16000, np.float32)])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())


def write_noisy_session_wav(path: Path, snr_db: float = 10.0) -> None:
    """ReazonSpeech test clips back to back (0.25 s gaps), twice, in brown
    noise: exercises noise-adaptive early commit, cut punctuation, the short
    low-confidence filter and numerals on real audio."""
    import wave

    import numpy as np

    from sherpa_embed_asr.der_eval import _read_wav_f32

    clips = [_read_wav_f32(ASR.parent / f"test_wavs/{k}.wav")[0] for k in (1, 2, 3, 4, 5)]
    gap = np.zeros(4000, np.float32)
    pcm = np.concatenate([np.concatenate([c, gap]) for c in clips * 2])
    rng = np.random.default_rng(0)
    white = rng.standard_normal(pcm.size)
    brown = np.empty_like(white)
    acc = 0.0
    for i, w in enumerate(white):  # y[n] = 0.97 y[n-1] + x[n]
        acc = 0.97 * acc + w
        brown[i] = acc
    brown /= np.sqrt(np.mean(brown**2))
    level = np.sqrt(np.mean(pcm[np.abs(pcm) > 0.01] ** 2))
    pcm = pcm + brown * level / (10 ** (snr_db / 20))
    pcm /= max(1.0, float(np.abs(pcm).max()))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())


@unittest.skipUnless(
    NATIVE_ASR and EMB.is_file() and SEG.is_file() and (ASR.parent / "test_wavs/5.wav").is_file(),
    "native build or models missing",
)
class NoisySessionParityTests(unittest.TestCase):
    def test_noisy_session_native_equals_python(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "noisy.wav"
            write_noisy_session_wav(wav)
            native, python = _rows_native(wav), _rows_python(wav)
            finals = [r for r in python if r[0] == "final"]
            self.assertGreater(len(finals), 10)
            self.assertTrue(any(any(ch.isdigit() for ch in r[3]) for r in finals))  # numerals ran
            self.assertEqual(native, python)


@unittest.skipUnless(
    NATIVE_ASR and EMB.is_file() and SEG.is_file() and (ASR.parent / "test_wavs/3.wav").is_file(),
    "native build or models missing",
)
class TurnCommitTests(unittest.TestCase):
    def test_turn_commit_finalizes_head_early_and_native_matches(self) -> None:
        import tempfile

        from sherpa_embed_asr.der_eval import _read_wav_f32
        from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "two_voices.wav"
            write_two_voice_wav(wav)
            cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_diarization.json")
            cfg.emit_partials = False
            cfg.parallel_workers = 1
            cfg.embedding_model = str(EMB)
            eng = SimulateStreamingAsr(cfg.resolve(REPO))
            emitted: list[tuple[float, float]] = []
            eng.on_event = lambda ev: emitted.append((eng._ring.end / 16000, ev["speech_t1"])) if ev["type"] == "final" else None
            eng.init()
            pcm, _ = _read_wav_f32(wav)
            for i in range(0, pcm.size, 1600):
                eng.push_pcm(pcm[i : i + 1600])
            eng.flush()
            self.assertGreaterEqual(eng._turn_commits, 1)
            # First voice (ends ~4 s) is final ~2 s later, not at segment end.
            self.assertLess(emitted[0][0] - emitted[0][1], 2.6)
            self.assertEqual(_rows_native(wav), _rows_python(wav))


@unittest.skipUnless(
    NATIVE_ASR and EMB.is_file() and SEG.is_file() and (ASR.parent / "test_wavs/3.wav").is_file(),
    "native build or models missing",
)
class SegmentDecodeTests(unittest.TestCase):
    def test_segment_decode_splits_pieces_and_native_matches(self) -> None:
        """Voices 0.05 s apart: one VAD segment, several speaker pieces."""
        import tempfile

        from sherpa_embed_asr.der_eval import _read_wav_f32
        from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "two_voices_tight.wav"
            write_two_voice_wav(wav, gap_sec=0.05)
            texts = {}
            for unit in ("segment", "piece"):
                cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_diarization.json")
                cfg.emit_partials = False
                cfg.parallel_workers = 1
                cfg.embedding_model = str(EMB)
                cfg.asr_unit = unit
                # The noise-adaptive early commit already cuts at the 0.05 s
                # gap; the fixed 35 dB test keeps one segment with two voices.
                cfg.early_commit_quiet_rel = 0.0
                # Voices 0.05 s apart have no pause: pieces inside one
                # segment need the quietest-frame cut placement.
                cfg.diarization_change_detection = True
                cfg.diarization_change_cut = "quietest"
                eng = SimulateStreamingAsr(cfg.resolve(REPO))
                finals: list[dict] = []
                eng.on_event = lambda ev, f=finals: f.append(ev) if ev["type"] == "final" else None
                eng.init()
                multi = []
                orig = eng._label_job
                eng._label_job = lambda job, o=orig, m=multi: (o(job), m.append(len(job.pieces)))[0]
                pcm, _ = _read_wav_f32(wav)
                for i in range(0, pcm.size, 1600):
                    eng.push_pcm(pcm[i : i + 1600])
                eng.flush()
                self.assertGreater(max(multi), 1)
                self.assertGreaterEqual(len({f["spk_id"] for f in finals}), 2)
                texts[unit] = "".join(f["raw_text"] for f in finals)
            self.assertTrue(texts["segment"])
            fixed = {"early_commit_quiet_rel": 0.0, "diarization_change_detection": True, "diarization_change_cut": "quietest"}
            self.assertEqual(
                _rows_native(wav, ";early_commit_quiet_rel=0;change_detection=1;change_cut=quietest"),
                _rows_python(wav, overrides=fixed),
            )

    def test_pause_snapped_change_cuts_match_native(self) -> None:
        """change_cut=pause_only (docs/DIAR_CHANGE_SPLIT.md): same cuts in C++.

        Turn / early commits off so both voices share one VAD segment and the
        change split is what separates them (cut inside the 0.15 s pause).
        """
        import tempfile

        from sherpa_embed_asr.der_eval import _read_wav_f32
        from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "two_voices_gap.wav"
            write_two_voice_wav(wav, gap_sec=0.15)
            fixed = {
                "turn_commit": False,
                "early_commit_sec": 0.0,
                "diarization_change_detection": True,
                "diarization_change_cut": "pause_only",
                "diarization_change_snap_pause_sec": 0.1,
                "diarization_change_snap_db": 20.0,
            }
            cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_diarization.json")
            cfg.emit_partials = False
            cfg.parallel_workers = 1
            cfg.embedding_model = str(EMB)
            for k, v in fixed.items():
                setattr(cfg, k, v)
            eng = SimulateStreamingAsr(cfg.resolve(REPO))
            eng.init()
            multi: list[int] = []
            orig = eng._label_job
            eng._label_job = lambda job, o=orig, m=multi: (o(job), m.append(len(job.pieces)))[0]
            pcm, _ = _read_wav_f32(wav)
            for i in range(0, pcm.size, 1600):
                eng.push_pcm(pcm[i : i + 1600])
            eng.flush()
            eng.close()
            self.assertGreater(max(multi), 1)  # the split really happened
            native = _rows_native(
                wav,
                ";turn_commit=0;early_commit_sec=0;change_detection=1;change_cut=pause_only"
                ";change_snap_pause_sec=0.1;change_snap_db=20",
            )
            self.assertEqual(native, _rows_python(wav, overrides=fixed))


LIB = library() or REPO / "build" / "libsherpa_embed_asr.so"


@unittest.skipUnless(LIB.is_file(), "native library not built")
class DictionaryParityTests(unittest.TestCase):
    CASES = [
        "クバネテスとくとうてんとクーベルネテスとテレビとクバネティス",
        "ユーチューブチャンネルでユーチューブを見る",
        "ガーデニングとガーデンニングとガーデェニング",
        "タカダノババ駅とタカダノバハ",
        "abcくとうてんxyz、ガーデニンゴ。",
        "",
        "アイウ",
    ]

    def test_native_dictionary_equals_python(self) -> None:
        import ctypes
        import tempfile

        from sherpa_embed_asr.textpost import TermDictionary

        lib = load_library()
        lib.asr_dictionary_apply.restype = ctypes.c_int
        lib.asr_dictionary_apply.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_dict(tmp)
            py = TermDictionary.load(path)
            buf = ctypes.create_string_buffer(4096)
            for text in self.CASES:
                with self.subTest(text=text):
                    n = lib.asr_dictionary_apply(path.encode(), text.encode(), buf, len(buf))
                    self.assertGreaterEqual(n, 0, buf.value.decode())
                    self.assertEqual(buf.value.decode("utf-8"), py.apply(text))


    def test_non_ascii_dictionary_path(self) -> None:
        """Paths are UTF-8 (asr_c_api.h). On Windows a narrow std::ifstream
        read them in the ANSI code page (cp932) and every non-ASCII folder
        failed with "cannot open"."""
        import ctypes
        import tempfile

        lib = load_library()
        lib.asr_dictionary_apply.restype = ctypes.c_int
        lib.asr_dictionary_apply.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "会議 テスト"
            folder.mkdir()
            path = _write_dict(str(folder))
            buf = ctypes.create_string_buffer(4096)
            n = lib.asr_dictionary_apply(path.encode("utf-8"), "くとうてん".encode("utf-8"), buf, len(buf))
            self.assertGreaterEqual(n, 0, buf.value.decode("utf-8", "replace"))
            self.assertEqual(buf.value.decode("utf-8"), "句読点")

    # CSV / TSV / JSON-strings dictionaries with readings (kana → term).
    CSV_DICT = (
        "用語,読み,別名,重み\n"
        "# comment\n"
        "日向,ひなた,,\n"
        "狼,おおかみ\n"
        "瓢箪,ひょうたん,ヒョータン|ひょーたん,6\n"
        "クバネティス,くばねてぃす,\"kube|クーベ\"\n"
        "\"蛇\",へび\n"
    )
    READING_CASES = [
        "ひなたに座っているのにオオカミとおおかみ",
        "こひなたさんとヒナタとひなたぼっこ",
        "ひょうたんから駒、ヒョータンとひょーたん",
        "kubeとクーベとクバネテス",
        "ヘビとへびとヘビー級",
        "",
    ]

    def _native_apply(self, lib, path: str, text: str) -> str:  # noqa: ANN001
        import ctypes

        buf = ctypes.create_string_buffer(4096)
        n = lib.asr_dictionary_apply(path.encode(), text.encode(), buf, len(buf))
        self.assertGreaterEqual(n, 0, buf.value.decode())
        return buf.value.decode("utf-8")

    def test_native_csv_and_readings_equal_python(self) -> None:
        import ctypes
        import tempfile

        from sherpa_embed_asr.textpost import TermDictionary

        lib = load_library()
        lib.asr_dictionary_apply.restype = ctypes.c_int
        lib.asr_dictionary_apply.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
        with tempfile.TemporaryDirectory() as tmp:
            files = {
                "terms.csv": self.CSV_DICT,
                "terms.tsv": self.CSV_DICT.replace(",", "\t").replace("\"kube|クーベ\"", "kube|クーベ"),
                "terms.json": json.dumps(
                    ["日向", {"term": "狼", "reading": "おおかみ"},
                     {"term": "瓢箪", "reading": "ひょうたん", "aliases": "ヒョータン|ひょーたん", "boost": 6},
                     {"term": "クバネティス", "reading": "くばねてぃす", "aliases": ["kube", "クーベ"]},
                     {"term": "蛇", "reading": "へび"}], ensure_ascii=False),
            }
            for name, body in files.items():
                path = os.path.join(tmp, name)
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(body)
                py = TermDictionary.load(path)
                for text in self.READING_CASES:
                    with self.subTest(file=name, text=text):
                        self.assertEqual(self._native_apply(lib, path, text), py.apply(text))
            csv_py = TermDictionary.load(os.path.join(tmp, "terms.csv"))
            self.assertEqual(csv_py.apply("ひなたにオオカミ"), "日向に狼")
            self.assertEqual(csv_py.boosts, {"瓢箪": 6.0})


@unittest.skipUnless(LIB.is_file(), "native library not built")
class CApiSurfaceTests(unittest.TestCase):
    """Every function declared in asr_c_api.h is exported (C# / C callers)."""

    def test_declared_functions_are_exported(self) -> None:
        import re

        header = (REPO / "include/sherpa_embed_asr/asr_c_api.h").read_text(encoding="utf-8")
        header = re.sub(r"/\*.*?\*/", "", header, flags=re.S)  # drop comments
        names = sorted(set(re.findall(r"ASR_API\s+[^;{()]*?\b(asr_\w+)\s*\(", header)))
        self.assertGreater(len(names), 20)
        lib = load_library()
        missing = [n for n in names if not hasattr(lib, n)]
        self.assertEqual(missing, [])
        self.assertEqual(lib.asr_diarization_available(), 1)


class InstallRootTests(unittest.TestCase):
    def test_discovery_order_and_validation(self) -> None:
        import tempfile

        from sherpa_embed_asr.install_root import discover_install_root, validate_bundle

        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(discover_install_root(tmp), Path(tmp))
            old = os.environ.get("SHERPA_EMBED_ASR_ROOT")
            os.environ["SHERPA_EMBED_ASR_ROOT"] = tmp
            try:
                self.assertEqual(discover_install_root(), Path(tmp))
                self.assertTrue(any(p.startswith("missing:") for p in validate_bundle()))
            finally:
                if old is None:
                    os.environ.pop("SHERPA_EMBED_ASR_ROOT")
                else:
                    os.environ["SHERPA_EMBED_ASR_ROOT"] = old
        # The dev checkout itself is a valid root when models are fetched.
        if (REPO / "models/silero_vad.int8.onnx").is_file():
            self.assertEqual(discover_install_root(), REPO)


@unittest.skipUnless((REPO / "dist/sherpa-embed-asr/bin/asr_bundle_check").is_file(), "distro not packed")
class DistroTests(unittest.TestCase):
    def test_packed_distro_runs_in_clean_env_from_any_cwd(self) -> None:
        dist = REPO / "dist/sherpa-embed-asr"
        env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp"}
        check = subprocess.run([str(dist / "bin/asr_bundle_check")], env=env, cwd="/", capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(check.returncode, 0, check.stdout)
        out = subprocess.run(
            [str(dist / "bin/asr_events_jsonl"), str(WAVS[1]), "--diarization", "--options", "emit_partials=0"],
            env=env, cwd="/", capture_output=True, text=True, encoding="utf-8", check=True,
        ).stdout
        finals = [json.loads(x) for x in out.splitlines() if '"final"' in x]
        self.assertTrue(finals and all(f["spk_id"] for f in finals))


def _release_archives() -> list[Path]:
    """The packed archives of this version (bench / python / lib flavors, docs/BUILD.md)."""
    pv = re.search(
        r"project\(sherpa_embed_asr VERSION ([0-9.]+)",
        (REPO / "CMakeLists.txt").read_text(encoding="utf-8"),
    ).group(1)
    return sorted(p for p in (REPO / "dist").glob("sherpa-embed-asr*-linux-*.tar.gz") if f"-{pv}" in p.name)


@unittest.skipUnless(_release_archives(), "release archive of this version not packed")
class ReleaseArchiveTests(unittest.TestCase):
    """Unpack each release tarball elsewhere and build / run a C consumer."""

    def test_unpacked_archive_builds_and_runs_the_c_example(self) -> None:
        for archive in _release_archives():
            with self.subTest(archive=archive.name):
                self._check_archive(archive)

    def _check_archive(self, archive: Path) -> None:
        import hashlib
        import shutil
        import tarfile
        import tempfile

        digest = (archive.parent / (archive.name + ".sha256")).read_text(encoding="utf-8").split()[0]
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), digest)
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(archive) as tf:
                tops = {m.name.split("/", 1)[0] for m in tf.getmembers()}
                self.assertEqual(len(tops), 1, tops)  # one top folder
                tf.extractall(tmp, filter="data")
            root = Path(tmp) / tops.pop()
            flavor = json.loads((root / "sherpa_embed_asr_manifest.json").read_text(encoding="utf-8")).get("flavor")
            self.assertEqual((root / "python").is_dir(), flavor in ("python", "bench"))
            self.assertEqual((root / "benchmark").is_dir(), flavor == "bench")
            self.assertTrue((root / "licenses/Apache-2.0.txt").is_file())
            self.assertFalse(list(root.glob("lib/libllama*")) or list(root.glob("lib/libggml*")))
            env = {"PATH": "/usr/bin:/bin", "HOME": tmp}
            # CMake package
            subprocess.run(["cmake", "-S", str(root / "examples/c"), "-B", f"{tmp}/b", f"-DCMAKE_PREFIX_PATH={root}"],
                           check=True, capture_output=True, env=env)
            subprocess.run(["cmake", "--build", f"{tmp}/b"], check=True, capture_output=True, env=env)
            run = subprocess.run([f"{tmp}/b/transcribe", str(WAVS[1]), "srt"], cwd="/", env=env,
                                 capture_output=True, text=True, encoding="utf-8", check=True)
            self.assertIn("-->", run.stdout)
            pv = re.search(r"project\(sherpa_embed_asr VERSION ([0-9.]+)", (REPO / "CMakeLists.txt").read_text(encoding="utf-8")).group(1)
            self.assertIn(pv, run.stderr)
            js = subprocess.run([f"{tmp}/b/transcribe", str(WAVS[1]), "json"], cwd="/", env=env,
                                capture_output=True, text=True, encoding="utf-8", check=True).stdout
            self.assertTrue(json.loads(js)["segments"][0]["chars"])
            # pkg-config
            if shutil.which("pkg-config"):
                flags = subprocess.run(["pkg-config", "--cflags", "--libs", "sherpa-embed-asr"], check=True, text=True, encoding="utf-8",
                                       capture_output=True, env={**env, "PKG_CONFIG_PATH": str(root / "lib/pkgconfig")}).stdout.split()
                subprocess.run(["cc", str(root / "examples/c/transcribe.c"), *flags, "-o", f"{tmp}/t2"], check=True, env=env)
                out = subprocess.run([f"{tmp}/t2", str(WAVS[1]), "txt", "--no-diarization"], cwd="/", env=env,
                                     capture_output=True, text=True, encoding="utf-8", check=True).stdout
                self.assertTrue(out.startswith("[00:00:"))


if __name__ == "__main__":
    unittest.main()
