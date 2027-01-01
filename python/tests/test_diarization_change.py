"""Phase 11: in-segment speaker change detection + pipeline wiring."""

from __future__ import annotations

import inspect
import unittest

import numpy as np

from sherpa_embed_asr.diarization import (
    DiarizationConfig,
    OnlineSpeakerClusterer,
    SegmentAnalysis,
    SpeakerPiece,
    _l2_normalize,
)
from sherpa_embed_asr.pipeline import AsrHarnessConfig, PcmRing, SimulateStreamingAsr
from sherpa_embed_asr.pipeline.jobs import _UtteranceJob

SR = 16000


def _tone(freq: float, sec: float) -> np.ndarray:
    t = np.arange(int(sec * SR), dtype=np.float32) / SR
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _freq_embedder(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Toy speaker embedding: one-hot of the dominant 100 Hz bin."""
    spec = np.abs(np.fft.rfft(audio))
    freq = np.argmax(spec) * sample_rate / audio.size
    vec = np.zeros(16, dtype=np.float32)
    vec[min(15, int(freq // 100))] = 1.0
    return vec


def _clusterer(**kw) -> OnlineSpeakerClusterer:
    # Tones with no pause between them: the product cut placement
    # (pause_only) never splits them, so these component tests use the
    # quietest-frame placement unless they say otherwise.
    kw.setdefault("change_cut", "quietest")
    # Short synthetic tones: the over-count guards (docs/DIAR_OVERCOUNT.md)
    # are not what these tests are about.
    for k, v in dict(min_new_speaker_sec=0.6, expected_speakers=0, relabel_absorb_share=0.0).items():
        kw.setdefault(k, v)
    c = OnlineSpeakerClusterer(DiarizationConfig(enabled=True, **kw))
    c._embedder = _freq_embedder
    return c


class ChangeDetectionTests(unittest.TestCase):
    def test_splits_two_speakers_in_one_segment(self) -> None:
        pcm = np.concatenate([_tone(250, 3.0), _tone(850, 3.0)])
        pieces = _clusterer().label_segment(pcm, 10.0, SR)
        self.assertEqual(len(pieces), 2)
        self.assertNotEqual(pieces[0].speaker, pieces[1].speaker)
        # Pieces tile the segment.
        self.assertEqual(pieces[0].start, 0)
        self.assertEqual(pieces[0].end, pieces[1].start)
        self.assertEqual(pieces[-1].end, pcm.size)
        # Cut lands within one hop of the true change (3.0 s).
        self.assertLess(abs(pieces[0].end / SR - 3.0), 0.75)

    def test_single_speaker_not_split(self) -> None:
        pieces = _clusterer().label_segment(_tone(250, 6.0), 0.0, SR)
        self.assertEqual(len(pieces), 1)

    def test_returning_speaker_reuses_id(self) -> None:
        c = _clusterer()
        pcm = np.concatenate(
            [_tone(250, 3.0), _tone(850, 3.0), _tone(250, 3.0)]
        )
        pieces = c.label_segment(pcm, 0.0, SR)
        self.assertEqual([p.speaker for p in pieces], ["spk_0", "spk_1", "spk_0"])
        self.assertEqual(c.speaker_count, 2)

    def test_disabled_keeps_whole_segment(self) -> None:
        pcm = np.concatenate([_tone(250, 3.0), _tone(850, 3.0)])
        pieces = _clusterer(change_detection=False).label_segment(pcm, 0.0, SR)
        self.assertEqual(len(pieces), 1)

    def test_edge_silence_trimmed_for_turn_timing(self) -> None:
        pcm = np.concatenate(
            [np.zeros(SR // 2, np.float32), _tone(250, 2.0), np.zeros(SR // 2, np.float32)]
        )
        (piece,) = _clusterer().label_segment(pcm, 0.0, SR)
        self.assertEqual((piece.start, piece.end), (0, pcm.size))
        self.assertGreater(piece.speech_start, int(0.4 * SR))
        self.assertLess(piece.speech_end, int(2.6 * SR))


class RobustnessTests(unittest.TestCase):
    def test_dim_mismatch_does_not_raise(self) -> None:
        c = OnlineSpeakerClusterer(DiarizationConfig(enabled=True, min_new_speaker_sec=0.6, expected_speakers=0, relabel_absorb_share=0.0))
        c._embedder = lambda a, sr: np.ones(512, dtype=np.float32)
        first = c.assign(_tone(250, 1.5), 0.0, 1.5)
        # Embedder breaks → 32-d band fingerprint fallback.
        def _boom(a, sr):  # noqa: ANN001
            raise RuntimeError("onnx failed")

        c._embedder = _boom
        second = c.assign(_tone(250, 1.5), 1.6, 3.1)
        self.assertEqual(first, second)  # gap reuse, no crash

    def test_fail_open_seed_adopts_first_real_embedding(self) -> None:
        c = OnlineSpeakerClusterer(DiarizationConfig(enabled=True, min_new_speaker_sec=0.6, expected_speakers=0, relabel_absorb_share=0.0))
        spk = c.assign_embedding(None, 0.0, 1.0)
        emb = _l2_normalize(np.ones(8, dtype=np.float32))
        # Within the gap the seed speaker is reused and gets the vector.
        self.assertEqual(c.assign_embedding(emb, 1.2, 2.5), spk)
        self.assertEqual(c.assign_embedding(emb, 10.0, 11.5), spk)


class PcmRingTests(unittest.TestCase):
    def test_absolute_slices_survive_compaction(self) -> None:
        ring = PcmRing(1000)
        data = np.arange(5000, dtype=np.float32)
        for i in range(0, data.size, 300):
            ring.append(data[i : i + 300])
        self.assertEqual(ring.end, 5000)
        # Retains at least ``capacity`` (≤ 2x before compaction).
        self.assertGreaterEqual(len(ring), 1000)
        self.assertLessEqual(len(ring), 2000)
        np.testing.assert_array_equal(ring.slice(4500, 4600), data[4500:4600])
        # Dropped head is clipped, not wrapped.
        head = ring.start
        np.testing.assert_array_equal(
            ring.slice(0, head + 10), data[head : head + 10]
        )
        self.assertEqual(ring.slice(6000, 7000).size, 0)

    def test_oversized_chunk(self) -> None:
        ring = PcmRing(100)
        ring.append(np.arange(250, dtype=np.float32))
        self.assertEqual((ring.start, ring.end), (150, 250))


class _Stream:
    def __init__(self) -> None:
        self.result = type("R", (), {"text": ""})()

    def accept_waveform(self, sr: int, audio: np.ndarray) -> None:
        self.result.text = f"{audio.size}"


class _Recognizer:
    def create_stream(self) -> _Stream:
        return _Stream()

    def decode_stream(self, stream: _Stream) -> None:
        pass


class ChangeCutPlacementTests(unittest.TestCase):
    """docs/DIAR_CHANGE_SPLIT.md: cuts go into pauses, never mid-word."""

    def test_pause_center_picks_the_nearest_run(self) -> None:
        from sherpa_embed_asr.diarization import _pause_center

        frame = 320
        mask = np.zeros(100, dtype=bool)
        mask[10:14] = True  # run centre: frame 12
        mask[40:50] = True  # run centre: frame 45
        self.assertEqual(_pause_center(mask, 44 * frame, 10 * frame, frame), 45 * frame)
        self.assertEqual(_pause_center(mask, 15 * frame, 4 * frame, frame), 12 * frame)
        self.assertEqual(_pause_center(mask, 70 * frame, 5 * frame, frame), -1)
        self.assertEqual(_pause_center(np.zeros(0, dtype=bool), 0, 10, frame), -1)

    def _split(self, gap_sec: float, cut: str):  # noqa: ANN202
        c = _clusterer(change_cut=cut, change_snap_pause_sec=0.1, change_snap_db=20.0)
        gap = np.zeros(int(gap_sec * SR), np.float32)
        pcm = np.concatenate([_tone(250, 3.0), gap, _tone(850, 3.0)])
        return c.label_segment(pcm, 0.0, SR), pcm

    def test_pause_only_cuts_inside_the_pause(self) -> None:
        pieces, _ = self._split(0.3, "pause_only")
        self.assertEqual(len(pieces), 2)
        cut = pieces[1].start
        self.assertGreaterEqual(cut, int(3.0 * SR))
        self.assertLessEqual(cut, int(3.3 * SR))

    def test_pause_only_does_not_cut_without_a_pause(self) -> None:
        pieces, _ = self._split(0.0, "pause_only")
        self.assertEqual(len(pieces), 1)
        quiet, _ = self._split(0.0, "quietest")
        self.assertEqual(len(quiet), 2)  # the old placement still splits

    def test_pause_only_skips_hop_embeds_without_a_pause(self) -> None:
        calls: list[int] = []

        def counting(audio: np.ndarray, sample_rate: int) -> np.ndarray:
            calls.append(int(audio.size))
            return _freq_embedder(audio, sample_rate)

        c = _clusterer(change_cut="pause_only")
        c._embedder = counting
        pcm = _tone(250, 6.0)
        pieces = c.label_segment(pcm, 0.0, SR)
        self.assertEqual(len(pieces), 1)
        self.assertEqual(calls, [pcm.size])

    def test_pause_only_embeds_fewer_windows_than_the_hop_grid(self) -> None:
        calls: list[int] = []

        def counting(audio: np.ndarray, sample_rate: int) -> np.ndarray:
            calls.append(int(audio.size))
            return _freq_embedder(audio, sample_rate)

        c = _clusterer(
            change_cut="pause_only",
            change_snap_pause_sec=0.1,
            change_snap_db=20.0,
        )
        c._embedder = counting
        gap = np.zeros(int(0.3 * SR), np.float32)
        pcm = np.concatenate([_tone(250, 3.0), gap, _tone(850, 3.0)])
        pieces = c.label_segment(pcm, 0.0, SR)
        self.assertEqual(len(pieces), 2)
        win = int(c.config.change_window_sec * SR)
        hop = max(1, int(c.config.change_hop_sec * SR))
        n_grid = len(range(0, pcm.size - win + 1, hop))
        if (n_grid - 1) * hop + win < pcm.size:
            n_grid += 1
        window_calls = sum(1 for n in calls if n == win)
        self.assertLess(window_calls, n_grid)
        self.assertGreater(window_calls, 0)


class TurnCutReuseTests(unittest.TestCase):
    def test_find_turn_cut_reuses_a_shared_window(self) -> None:
        calls: list[int] = []

        def counting(audio: np.ndarray, sample_rate: int) -> np.ndarray:
            calls.append(int(audio.size))
            return _freq_embedder(audio, sample_rate)

        c = _clusterer(change_cut="pause_only")
        c._embedder = counting
        win = int(1.5 * SR)
        pause = np.zeros(int(0.3 * SR), np.float32)
        # Two pauses on one hop grid: ContextWindows (≤2+2) share starts via
        # the start-keyed cache (Phase 23). Without reuse, 2 pauses × 4 would
        # be 8 embeds; with reuse the call count stays below that.
        pcm = np.concatenate(
            [_tone(250, 2.0), pause, _tone(250, 1.2), pause, _tone(850, 2.0)]
        )
        cut, checked, p_lo, p_hi = c.find_turn_cut(
            pcm, SR, win, pcm.size - win, win, 0.5, 0.25, 30.0, -1
        )
        self.assertGreaterEqual(cut, 0)
        self.assertGreater(checked, 0)
        self.assertGreaterEqual(p_hi, p_lo)
        self.assertLess(len(calls), 8)
        self.assertGreaterEqual(len(calls), 2)


class PipelineSplitTests(unittest.TestCase):
    def test_product_default_cuts_only_in_pauses(self) -> None:
        """docs/DIAR_CHANGE_SPLIT.md: split on, cuts only inside a pause."""
        from pathlib import Path

        want = {
            "change_detection": True, "change_cut": "pause_only", "change_snap_pause_sec": 0.1, "change_snap_db": 20.0,
            "relabel_center": True, "relabel_center_threshold": 0.38,
            "live_center": True, "live_center_threshold": 0.13,
        }
        dia = AsrHarnessConfig(enable_diarization=True).diarization_config()
        self.assertEqual({k: getattr(dia, k) for k in want}, want)
        # The component on its own starts at the same product default.
        self.assertEqual({k: getattr(DiarizationConfig(), k) for k in want}, want)
        cfg_path = Path(__file__).resolve().parents[2] / "configs/asr_diarization.json"
        dia = AsrHarnessConfig.from_json(cfg_path).diarization_config()
        self.assertEqual({k: getattr(dia, k) for k in want}, want)

    def test_final_per_speaker_piece(self) -> None:
        cfg = AsrHarnessConfig(
            enable_diarization=True, emit_partials=False,
            # Tones with no pause between them: the product cut placement
            # (pause_only) would not split; test the piece tiling with the
            # old quietest-frame placement.
            diarization_change_detection=True,
            diarization_change_cut="quietest",
            # raw_text counts samples fed to ASR: keep the tiling exact.
            asr_lead_pad_sec=0.0,
        )
        events: list[dict] = []
        eng = SimulateStreamingAsr(config=cfg, on_event=events.append)
        eng._recognizer = _Recognizer()
        assert isinstance(eng.diarizer, OnlineSpeakerClusterer)
        eng.diarizer._embedder = _freq_embedder
        pcm = np.concatenate([_tone(250, 3.0), _tone(850, 3.0)])
        pad = 0.35
        audio = np.concatenate(
            [np.zeros(int(pad * SR), np.float32), pcm, np.zeros(int(pad * SR), np.float32)]
        )
        eng._finalize_audio(audio, 5.0 - pad, 5.0, 11.0)
        finals = [e for e in events if e["type"] == "final"]
        speakers = [e for e in events if e["type"] == "speaker"]
        self.assertEqual(len(finals), 2)
        self.assertNotEqual(finals[0]["spk_id"], finals[1]["spk_id"])
        # ASR pieces tile the padded audio …
        self.assertAlmostEqual(finals[0]["t0"], 5.0 - pad, places=3)
        self.assertAlmostEqual(finals[1]["t1"], 11.0 + pad, places=3)
        self.assertAlmostEqual(finals[0]["t1"], finals[1]["t0"], places=6)
        # … while speaker turns use the unpadded speech span.
        self.assertGreaterEqual(speakers[0]["t0"], 5.0 - 1e-6)
        self.assertLessEqual(speakers[-1]["t1"], 11.0 + 1e-6)
        self.assertEqual(
            sum(int(e["raw_text"]) for e in finals), audio.size
        )


class _UserLabelClusterer:
    """oed-style clusterer: label_segment is user naming, not PCM split."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []
        self.speaker_count = 1

    def analyze(
        self,
        pcm: np.ndarray,
        sample_rate: int | None = None,
    ) -> SegmentAnalysis:
        audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
        self.calls.append(("analyze", int(audio.size), sample_rate))
        n = int(audio.size)
        return SegmentAnalysis(
            audio, int(sample_rate or SR), [(0, n)], [None], [], None, None
        )

    def label_analyzed(
        self, analysis: SegmentAnalysis, t0: float
    ) -> list[SpeakerPiece]:
        self.calls.append(("label_analyzed", t0))
        n = int(analysis.audio.size)
        return [SpeakerPiece(0, n, "spk_0")]

    def label_segment(
        self,
        t0: float,
        t1: float,
        speaker_id: str,
        display_name: str | None = None,
        consent_ref: str | None = None,
    ) -> dict:
        del display_name, consent_ref
        self.calls.append(("label_segment", t0, t1, speaker_id))
        raise AssertionError("pipeline must not call user-label API")

    def created_speakers(self) -> list:
        return []


class PipelineLabelContractTests(unittest.TestCase):
    """Live jobs use analyze + label_analyzed, never label_segment."""

    def _engine(self) -> SimulateStreamingAsr:
        cfg = AsrHarnessConfig(enable_diarization=True, emit_partials=False)
        return SimulateStreamingAsr(config=cfg, on_event=lambda *_: None)

    def test_label_job_skips_user_label_api_without_analysis(self) -> None:
        eng = self._engine()
        fake = _UserLabelClusterer()
        eng.diarizer = fake
        pcm = _tone(250, 0.5)
        job = _UtteranceJob(1, pcm, 0.0, 0, int(pcm.size))
        eng._label_job(job)
        names = [c[0] for c in fake.calls]
        self.assertEqual(names, ["analyze", "label_analyzed"])
        self.assertEqual(job.pieces[0].speaker, "spk_0")

    def test_analyze_job_then_label_job_still_skips_user_api(self) -> None:
        eng = self._engine()
        fake = _UserLabelClusterer()
        eng.diarizer = fake
        pcm = _tone(250, 0.5)
        job = _UtteranceJob(1, pcm, 1.0, 0, int(pcm.size))
        eng._analyze_job(job)
        eng._label_job(job)
        self.assertEqual(
            [c[0] for c in fake.calls],
            ["analyze", "label_analyzed"],
        )


class HostEmbedderTests(unittest.TestCase):
    def test_ort_flag_does_not_load_second_runtime(self) -> None:
        """Product clusterer never imports oed Embedder for embedder=ort."""
        c = OnlineSpeakerClusterer(DiarizationConfig(embedder="ort"))
        self.assertFalse(hasattr(c, "_try_ort_embedder"))
        src = inspect.getsource(
            OnlineSpeakerClusterer.try_load_embedding_model
        )
        self.assertNotIn("oed", src)
        self.assertNotIn("_try_ort_embedder", src)
        self.assertFalse(c.try_load_embedding_model("no_such.onnx"))
        self.assertIsNone(c._embedder)


if __name__ == "__main__":
    unittest.main()
