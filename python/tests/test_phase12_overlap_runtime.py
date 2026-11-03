"""Phase 12: overlap / aizuchi handling and single-native-runtime guards."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from sherpa_embed_asr import native_runtime
from sherpa_embed_asr.diarization import DiarizationConfig, OnlineSpeakerClusterer
from sherpa_embed_asr.events import (
    SpeakerTurnMerger,
    TranscriptSegment,
    TurnOptions,
    merge_speaker_turns,
)
from sherpa_embed_asr.pipeline import AsrHarnessConfig, build_diarizer

PYTHON_DIR = Path(__file__).resolve().parents[1]


class OrtCoexistenceTests(unittest.TestCase):
    def test_windows_newer_pip_ort_is_refused(self) -> None:
        res = native_runtime.ort_coexistence(
            platform="win32", sherpa_version="1.28.2", pip_version="1.29.0"
        )
        self.assertFalse(res["ok"])
        self.assertIn("DLL", res["reason"])

    def test_windows_same_or_older_pip_ort_is_allowed(self) -> None:
        for pip_v in ("1.28.2", "1.28.0", "1.27.1"):
            res = native_runtime.ort_coexistence(
                platform="win32", sherpa_version="1.28.2", pip_version=pip_v
            )
            self.assertTrue(res["ok"], pip_v)

    def test_linux_private_copies_coexist(self) -> None:
        res = native_runtime.ort_coexistence(
            platform="linux", sherpa_version="1.28.2", pip_version="1.29.0"
        )
        self.assertTrue(res["ok"])

    def test_missing_pip_ort_is_not_ok(self) -> None:
        with mock.patch.object(native_runtime, "pip_ort_version", return_value=None):
            res = native_runtime.ort_coexistence(platform="win32", sherpa_version="1.28.2")
        self.assertFalse(res["ok"])

    def test_community1_falls_back_to_embedding_on_conflict(self) -> None:
        cfg = AsrHarnessConfig(enable_diarization=True, diarization_backend="community1")
        warnings: list[str] = []
        bad = {"ok": False, "reason": "pip onnxruntime 1.29 vs sherpa 1.28 (DLL)"}
        with mock.patch.object(native_runtime, "ort_coexistence", return_value=bad):
            dia = build_diarizer(cfg, warnings)
        self.assertIsInstance(dia, OnlineSpeakerClusterer)
        self.assertTrue(any(w.startswith("community1_disabled") for w in warnings))

    def test_default_path_loads_no_optional_native(self) -> None:
        """CPU default import + engine construction: sherpa/numpy only."""
        code = textwrap.dedent(
            f"""
            import sys
            sys.path.insert(0, {str(PYTHON_DIR)!r})
            from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr
            from sherpa_embed_asr.native_runtime import OPTIONAL_NATIVE_MODULES
            eng = SimulateStreamingAsr(AsrHarnessConfig(enable_diarization=True))
            bad = [m for m in OPTIONAL_NATIVE_MODULES if m in sys.modules]
            print(",".join(bad))
            """
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True
        )
        self.assertEqual(out.stdout.strip(), "")


def _onehot(i: int, dim: int = 8) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[i] = 1.0
    return v


class OverlapTests(unittest.TestCase):
    def _clusterer(self) -> OnlineSpeakerClusterer:
        c = OnlineSpeakerClusterer(
            DiarizationConfig(enabled=True, overlap_detection=True)
        )
        # Two established voices A (axis 0) and B (axis 1).
        c.assign_embedding(_onehot(0), 0.0, 3.0)
        c.assign_embedding(_onehot(1), 3.5, 6.5)
        self.assertEqual(c.speaker_count, 2)
        return c

    def test_mixed_voice_does_not_open_phantom_speaker(self) -> None:
        c = self._clusterer()
        mix = _onehot(0) + _onehot(1)  # cos 0.71 to both → above bar
        weak = 0.3 * _onehot(0) + 0.3 * _onehot(1) + 0.9 * _onehot(2)
        spk, partner = c._assign(weak, 10.0, 12.0)
        self.assertEqual(c.speaker_count, 2)
        self.assertIn(spk, ("spk_0", "spk_1"))
        self.assertIsNotNone(partner)
        self.assertNotEqual(spk, partner)
        _ = mix

    def test_distinct_new_voice_still_opens_speaker(self) -> None:
        c = self._clusterer()
        spk, partner = c._assign(_onehot(3), 10.0, 12.0)
        self.assertEqual(spk, "spk_2")
        self.assertIsNone(partner)

    def test_short_aizuchi_goes_to_nearest_not_last(self) -> None:
        c = self._clusterer()  # last speaker = spk_1 (B)
        listener = c.assign_embedding(0.4 * _onehot(0) + 0.9 * _onehot(4), 6.8, 7.3)
        self.assertEqual(listener, "spk_0")


def _seg(t0: float, t1: float, spk: str, text: str = "x", bc: bool = False):
    return TranscriptSegment(start=t0, end=t1, text=text, speaker=spk, backchannel=bc)


class BackchannelTurnTests(unittest.TestCase):
    def test_aizuchi_keeps_speaker_turn_open(self) -> None:
        m = SpeakerTurnMerger(TurnOptions())
        m.add(_seg(0.0, 3.0, "A", "今日は"))
        ev = m.add(_seg(3.2, 3.6, "B", "はい", bc=True))
        self.assertEqual([e.kind for e in ev], ["opened", "closed"])
        ev = m.add(_seg(3.8, 6.0, "A", "会議です"))
        self.assertEqual([e.kind for e in ev], ["updated"])
        self.assertEqual(ev[0].turn.text, "今日は会議です")
        self.assertEqual(len(m.turns), 2)
        self.assertTrue(m.turns[1].backchannel)

    def test_suite_mode_without_absorb_splits(self) -> None:
        turns = merge_speaker_turns(
            [_seg(0.0, 3.0, "A"), _seg(3.2, 3.6, "B"), _seg(3.8, 6.0, "A")],
            TurnOptions(absorb_backchannel=False),
        )
        self.assertEqual([t.speaker for t in turns], ["A", "B", "A"])

    def test_long_reply_is_not_aizuchi(self) -> None:
        turns = merge_speaker_turns(
            [_seg(0.0, 3.0, "A"), _seg(3.2, 5.6, "B"), _seg(5.8, 7.0, "A")]
        )
        self.assertEqual([t.speaker for t in turns], ["A", "B", "A"])

    def test_closed_emitted_when_next_turn_opens(self) -> None:
        m = SpeakerTurnMerger(TurnOptions())
        m.add(_seg(0.0, 2.0, "A"))
        ev = m.add(_seg(2.5, 5.0, "B"))
        self.assertEqual([(e.kind, e.index) for e in ev], [("closed", 0), ("opened", 1)])
        self.assertEqual([e.kind for e in m.close_open()], ["closed"])

    def test_ascii_join_keeps_space(self) -> None:
        turns = merge_speaker_turns([_seg(0, 1.5, "A", "Open"), _seg(1.6, 3, "A", "AI")])
        self.assertEqual(turns[0].text, "Open AI")


if __name__ == "__main__":
    unittest.main()


# ----------------------------------------------------------------------
# segmentation-3.0 (NumPy) + segmentation-driven overlap / aizuchi
# ----------------------------------------------------------------------
from sherpa_embed_asr import segmentation as segmod  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SEG_MODEL = REPO / segmod.DEFAULT_MODEL


def _pb_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _pb_field(num: int, payload: bytes) -> bytes:
    return _pb_varint((num << 3) | 2) + _pb_varint(len(payload)) + payload


class OnnxReaderTests(unittest.TestCase):
    def test_reads_raw_float_initializer(self) -> None:
        import tempfile

        arr = np.arange(6, dtype="<f4").reshape(2, 3)
        tensor = (
            _pb_field(1, _pb_varint(2) + _pb_varint(3))  # packed dims
            + _pb_varint((2 << 3) | 0) + _pb_varint(1)  # data_type FLOAT
            + _pb_field(8, b"w")
            + _pb_field(9, arr.tobytes())
        )
        model = _pb_field(7, _pb_field(5, tensor))
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as fh:
            fh.write(model)
        got = segmod.read_onnx_initializers(fh.name)
        np.testing.assert_array_equal(got["w"], arr)


@unittest.skipUnless(SEG_MODEL.is_file(), "segmentation model not fetched")
class NumpySegmenterTests(unittest.TestCase):
    def test_matches_onnxruntime(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError:
            self.skipTest("onnxruntime not installed (reference only)")
        rng = np.random.default_rng(0)
        x = (0.05 * rng.standard_normal(48000)).astype(np.float32)
        ref = ort.InferenceSession(str(SEG_MODEL), providers=["CPUExecutionProvider"]).run(
            None, {"x": x[None, None]}
        )[0][0]
        got = segmod.PyannoteSegmenter(SEG_MODEL).log_probs(x)
        self.assertEqual(ref.shape, got.shape)
        self.assertLess(float(np.abs(ref - got).max()), 1e-3)


class _FakeSeg:
    """Returns a scripted powerset class per frame."""

    def __init__(self, pattern) -> None:  # noqa: ANN001
        self.pattern = pattern

    def frames(self, audio: np.ndarray) -> np.ndarray:
        n = audio.size // segmod.FRAME_SHIFT + 1
        return np.array([self.pattern(i * segmod.FRAME_SHIFT / 16000.0) for i in range(n)])


class SegmentationDrivenTests(unittest.TestCase):
    def _clusterer(self, pattern) -> OnlineSpeakerClusterer:  # noqa: ANN001
        c = OnlineSpeakerClusterer(DiarizationConfig(enabled=True, change_detection=False))
        c.assign_embedding(_onehot(0), 0.0, 3.0)  # spk_0 (A)
        c.assign_embedding(_onehot(1), 3.5, 6.5)  # spk_1 (B)
        # Embedding: B-ish only where the scripted local speaker 1 talks.
        c._embedder = lambda a, sr: _onehot(1) if float(np.mean(a)) > 0.5 else _onehot(0)
        c._segmenter = _FakeSeg(pattern)
        return c

    def _audio(self, b_spans) -> np.ndarray:  # noqa: ANN001
        audio = np.zeros(4 * 16000, dtype=np.float32)
        for lo, hi in b_spans:
            audio[int(lo * 16000) : int(hi * 16000)] = 1.0
        return audio

    def test_overlap_range_gets_partner_voice(self) -> None:
        # local 0 speaks throughout; local 1 joins at 1.5–2.1 s (class 4).
        c = self._clusterer(lambda t: 4 if 1.5 <= t < 2.1 else 1)
        audio = self._audio([(0.0, 0.0)])
        pieces = c.label_segment(audio, 10.0, 16000)
        self.assertEqual(len(pieces), 1)
        self.assertEqual(pieces[0].speaker, "spk_0")
        self.assertEqual(len(pieces[0].overlaps), 1)
        lo, hi, partner = pieces[0].overlaps[0]
        self.assertEqual(partner, "spk_1")
        self.assertAlmostEqual(lo / 16000, 1.5, delta=0.05)
        self.assertAlmostEqual(hi / 16000, 2.1, delta=0.05)

    def test_exclusive_short_run_becomes_aizuchi_piece(self) -> None:
        # local 1 alone for 2.0–2.5 s inside local 0's segment.
        c = self._clusterer(lambda t: 2 if 2.0 <= t < 2.5 else 1)
        audio = self._audio([(2.0, 2.5)])
        pieces = c.label_segment(audio, 0.0, 16000)
        self.assertEqual([p.speaker for p in pieces], ["spk_0", "spk_1", "spk_0"])
        self.assertAlmostEqual(pieces[1].start / 16000, 2.0, delta=0.05)
        self.assertEqual(pieces[0].end, pieces[1].start)
        self.assertEqual(pieces[-1].end, audio.size)

    def test_unknown_partner_still_flags_overlap(self) -> None:
        c = OnlineSpeakerClusterer(DiarizationConfig(enabled=True, change_detection=False))
        c._embedder = lambda a, sr: _onehot(0)
        c._segmenter = _FakeSeg(lambda t: 4 if 1.0 <= t < 1.6 else 1)
        (piece,) = c.label_segment(np.zeros(3 * 16000, np.float32), 0.0, 16000)
        self.assertEqual(len(piece.overlaps), 1)
        self.assertIsNone(piece.overlaps[0][2])


class AsrGuardTests(unittest.TestCase):
    def test_tiny_piece_is_padded_and_errors_never_raise(self) -> None:
        from sherpa_embed_asr.pipeline import SimulateStreamingAsr

        seen: list[int] = []

        class _S:
            result = type("R", (), {"text": "ok"})()

            def accept_waveform(self, sr, a):  # noqa: ANN001
                seen.append(a.size)

        class _R:
            def __init__(self, fail: bool) -> None:
                self.fail = fail

            def create_stream(self):
                return _S()

            def decode_stream(self, s):  # noqa: ANN001
                if self.fail:
                    raise RuntimeError("Invalid input shape: {1,80}")

        events: list[dict] = []
        eng = SimulateStreamingAsr(AsrHarnessConfig(), on_event=events.append)
        eng._recognizer = _R(False)
        self.assertEqual(eng._run_asr(np.zeros(100, np.float32))[0], "ok")
        self.assertGreaterEqual(seen[-1], int(0.3 * 16000))
        eng._recognizer = _R(True)
        self.assertEqual(eng._run_asr(np.zeros(16000, np.float32))[0], "")
        self.assertTrue(any(e.get("text") == "asr_decode_failed" for e in events))
