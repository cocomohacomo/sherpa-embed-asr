"""Phase 13: parallel finalizer determinism + text post-processing."""

from __future__ import annotations

import json
import random
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from sherpa_embed_asr.diarization import OnlineSpeakerClusterer
from sherpa_embed_asr.errors import SherpaEmbedAsrError, ModelNotReadyError
from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr, _ParallelFinalizer
from sherpa_embed_asr.textpost import DictionaryFormatError, TermDictionary, punctuate_rule

REPO = Path(__file__).resolve().parents[2]
SR = 16000


def _tone(freq: float, sec: float) -> np.ndarray:
    t = np.arange(int(sec * SR), dtype=np.float32) / SR
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _freq_embedder(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    spec = np.abs(np.fft.rfft(audio))
    freq = np.argmax(spec) * sample_rate / audio.size
    vec = np.zeros(16, dtype=np.float32)
    vec[min(15, int(freq // 100))] = 1.0
    return vec


class _SlowRecognizer:
    """Thread-safe stub; random latency scrambles completion order."""

    class _S:
        def __init__(self) -> None:
            self.result = type("R", (), {"text": ""})()

        def accept_waveform(self, sr: int, a: np.ndarray) -> None:
            self.result.text = f"{a.size}:{float(a.sum()):.3f}"

    def create_stream(self):
        return self._S()

    def decode_stream(self, s) -> None:  # noqa: ANN001
        time.sleep(random.uniform(0.0, 0.01))


def _engine(workers: int) -> tuple[SimulateStreamingAsr, list]:
    cfg = AsrHarnessConfig(enable_diarization=True, emit_partials=False, parallel_workers=workers)
    events: list = []
    eng = SimulateStreamingAsr(cfg, on_event=events.append)
    eng._recognizer = _SlowRecognizer()
    assert isinstance(eng.diarizer, OnlineSpeakerClusterer)
    eng.diarizer._embedder = _freq_embedder
    if workers > 1:
        eng._finalizer = _ParallelFinalizer(eng, workers)
    return eng, events


def _utterances() -> list[np.ndarray]:
    freqs = [250, 850, 250, 450, 850, 450, 250, 650]
    return [np.concatenate([_tone(f, 2.0), _tone(freqs[(i + 1) % 8], 1.5)]) for i, f in enumerate(freqs)]


def _key(events: list) -> list:
    return [
        (e["type"], round(e.get("t0", 0), 4), round(e.get("t1", 0), 4), e.get("text"), e.get("spk_id"), e.get("kind"))
        for e in events
        if e["type"] in ("final", "speaker", "overlap", "turn")
    ]


class ParallelDeterminismTests(unittest.TestCase):
    def test_parallel_events_identical_to_serial(self) -> None:
        random.seed(1)
        ser, ev_s = _engine(1)
        par, ev_p = _engine(4)
        t = 0.0
        for utt in _utterances():
            for eng in (ser, par):
                eng._finalize_audio(utt, t, t, t + utt.size / SR)
            t += utt.size / SR + 0.5
        par.drain()
        self.assertGreater(len(_key(ev_s)), 16)
        self.assertEqual(_key(ev_s), _key(ev_p))
        par.close()

    def test_backpressure_bounds_pending(self) -> None:
        par, _ = _engine(2)
        par._finalizer.close()
        par._finalizer = _ParallelFinalizer(par, 2, max_pending=2)
        seen = []
        stop = threading.Event()

        def watch() -> None:
            while not stop.is_set():
                seen.append(par._finalizer.pending_jobs)
                time.sleep(0.001)

        th = threading.Thread(target=watch)
        th.start()
        for i, utt in enumerate(_utterances()):
            par._finalize_audio(utt, 4.0 * i, 4.0 * i, 4.0 * i + 3.5)
        par.drain()
        stop.set()
        th.join()
        self.assertLessEqual(max(seen), 2)
        par.close()

    def test_stage_failure_is_raised_and_never_hangs(self) -> None:
        par, _ = _engine(2)
        calls = {"n": 0}
        real_emit_job = par._emit_job

        def flaky_emit_job(job) -> None:  # noqa: ANN001
            calls["n"] += 1
            if calls["n"] == 2:
                raise ValueError("boom")
            real_emit_job(job)

        par._emit_job = flaky_emit_job
        utts = _utterances()[:3]
        for i, utt in enumerate(utts):
            par._finalize_audio(utt, 4.0 * i, 4.0 * i, 4.0 * i + 3.5)
        done = threading.Event()
        errors: list = []

        def drain_twice() -> None:
            for _ in range(2):
                try:
                    par.drain()
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
            done.set()

        threading.Thread(target=drain_twice, daemon=True).start()
        self.assertTrue(done.wait(10), "drain() hung after a stage failure")
        # First call raises the original error, the next one says why.
        self.assertIsInstance(errors[0], ValueError)
        self.assertIsInstance(errors[1], RuntimeError)
        self.assertEqual(par._finalizer.pending_jobs, 0)
        with self.assertRaises(RuntimeError):
            par._finalize_audio(utts[0], 20.0, 20.0, 23.5)
        # reset() replaces the failed back-end: the engine works again.
        par._emit_job = real_emit_job
        par.reset()
        self.assertFalse(par._finalizer.failed)
        par._finalize_audio(utts[0], 0.0, 0.0, 3.5)
        par.drain()
        par.close()

    def test_failed_partial_does_not_block_drain(self) -> None:
        par, _ = _engine(2)

        def bad_tokens(audio):  # noqa: ANN001, ANN202
            raise RuntimeError("partial decode failed")

        par._run_asr_tokens = bad_tokens
        self.assertTrue(par._finalizer.submit_partial(_tone(300, 1.0), 0.0, 1.0))
        with self.assertRaises(RuntimeError):
            par.drain()
        self.assertFalse(par._finalizer._partial_inflight)
        par.close()


@unittest.skipUnless(
    __import__("importlib.util").util.find_spec("sherpa_onnx") is not None
    and (REPO / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/tokens.txt").is_file()
    and (REPO / "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx").is_file(),
    "ASR / embedding models not fetched",
)
class RealModelDeterminismTests(unittest.TestCase):
    def test_real_engine_parallel_equals_serial(self) -> None:
        wav = REPO / "testdata/fixtures/multi_spk_synth_16k.wav"
        from sherpa_embed_asr.der_eval import _read_wav_f32

        pcm, _ = _read_wav_f32(wav)
        outs = []
        for workers in (1, 3):
            cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_diarization.json")
            cfg.emit_partials = False
            cfg.parallel_workers = workers
            ev: list = []
            eng = SimulateStreamingAsr(cfg.resolve(REPO), on_event=ev.append)
            eng.init()
            for i in range(0, pcm.size, 1600):
                eng.push_pcm(pcm[i : i + 1600])
            eng.flush()
            eng.close()
            outs.append(_key(ev))
        self.assertEqual(outs[0], outs[1])


class ErrorsTests(unittest.TestCase):
    def test_missing_model_is_model_not_ready_and_file_not_found(self) -> None:
        eng = SimulateStreamingAsr(AsrHarnessConfig(vad_model_path="/nope/vad.onnx"))
        try:
            import sherpa_onnx  # noqa: F401
        except ImportError:
            self.skipTest("sherpa_onnx not installed")
        with self.assertRaises(ModelNotReadyError) as ctx:
            eng.init()
        self.assertIsInstance(ctx.exception, FileNotFoundError)
        self.assertIsInstance(ctx.exception, SherpaEmbedAsrError)
        self.assertFalse(ctx.exception.retryable)

    def test_warning_events_become_diagnostics(self) -> None:
        eng = SimulateStreamingAsr(AsrHarnessConfig())
        got = []
        eng.on_diagnostic = got.append
        eng._emit({"type": "metrics", "text": "asr_decode_failed", "warning": "boom"})
        eng._emit({"type": "metrics", "text": "rtf_ok"})
        self.assertEqual([d.code for d in eng.diagnostics], ["asr_decode_failed"])
        self.assertEqual(got[0].message, "boom")


class TextPostTests(unittest.TestCase):
    def test_rule_punctuation(self) -> None:
        self.assertEqual(punctuate_rule("今日は晴れです"), "今日は晴れです。")
        self.assertEqual(punctuate_rule("明日は来ますか"), "明日は来ますか？")
        self.assertEqual(punctuate_rule("はい。"), "はい。")
        self.assertEqual(punctuate_rule(""), "")

    def _dict(self, entries) -> TermDictionary:  # noqa: ANN001
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump(entries, fh, ensure_ascii=False)
        return TermDictionary.load(fh.name)

    def test_dictionary_single_pass_longest_first(self) -> None:
        d = self._dict(
            [
                {"term": "句読点", "aliases": ["くとうてん", "句読てん"]},
                {"term": "YouTube", "aliases": ["ユーチューブ"]},
                {"term": "AI", "aliases": ["エーアイ"]},
            ]
        )
        self.assertEqual(d.apply("くとうてんとユーチューブ"), "句読点とYouTube")
        # Katakana alias does not fire inside a longer katakana word.
        self.assertEqual(d.apply("ユーチューブチャンネル"), "ユーチューブチャンネル")

    def test_dictionary_fuzzy_katakana_and_reading(self) -> None:
        d = self._dict(
            [
                {"term": "クバネティス"},
                {"term": "高田馬場", "reading": "たかだのばば"},
                {"term": "ガーデニング"},
                {"term": "ガーデンニング"},
                {"term": "テレビ"},  # < 4 chars: exact only
            ]
        )
        self.assertEqual(d.terms[:2], ["クバネティス", "高田馬場"])
        self.assertEqual(d.apply("クバネテスの設定"), "クバネティスの設定")
        self.assertEqual(d.apply("タカダノバハ駅"), "高田馬場駅")
        # Equidistant to two keys → unchanged; short runs never fuzzy.
        self.assertEqual(d.apply("ガーデェニング"), "ガーデェニング")
        self.assertEqual(d.apply("テレベ"), "テレベ")
        # Whole-run only: a longer katakana word is left alone.
        self.assertEqual(d.apply("クバネテスクラスタ"), "クバネテスクラスタ")

    def test_hotwords_follow_dictionary_and_vocab(self) -> None:
        from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr

        tokens = Path(__file__).resolve().parents[2] / (
            "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/tokens.txt"
        )
        if not tokens.is_file():
            self.skipTest("ASR tokens missing")
        eng = SimulateStreamingAsr(AsrHarnessConfig(tokens=str(tokens)))
        eng._dictionary = self._dict([{"term": "句読点"}, {"term": "kubernetes"}, {"term": "😀絵"}])
        # "term :score" (score = hotwords_score x length factor; >= 3 chars = x1).
        base = eng.config.hotwords_score
        self.assertEqual(eng._build_hotwords().split("\n"), [f"句読点 :{base:.3g}", f"k u b e r n e t e s :{base:.3g}"])
        eng.config.hotwords_score = 0.0
        self.assertEqual(eng._build_hotwords(), "")

    def test_dictionary_format_errors(self) -> None:
        with self.assertRaises(DictionaryFormatError):
            self._dict([{"term": "x", "aliases": 3}])
        with self.assertRaises(DictionaryFormatError):
            self._dict([{"term": "x", "boost": "strong"}])
        with self.assertRaises(DictionaryFormatError):
            self._dict({"term": "x"})


if __name__ == "__main__":
    unittest.main()
