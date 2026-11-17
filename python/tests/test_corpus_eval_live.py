"""Corpus session eval, live partial duty cap, short low-confidence filter."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr

SR = 16000


class _Recognizer:
    """Fixed text + log-probs; optional fake decode cost (seconds)."""

    def __init__(self, text: str, logprobs: list[float], cost: float = 0.0) -> None:
        self.text, self.logprobs, self.cost, self.calls = text, logprobs, cost, 0

    def create_stream(self, *_):  # noqa: ANN002
        r = type("R", (), {"text": self.text, "tokens": [], "timestamps": [], "ys_log_probs": self.logprobs})()
        return type("S", (), {"accept_waveform": lambda self, sr, a: None, "result": r})()

    def decode_stream(self, s) -> None:  # noqa: ANN001
        import time

        self.calls += 1
        if self.cost:
            time.sleep(self.cost)


class _AlwaysSpeechVad:
    def accept_waveform(self, a) -> None:  # noqa: ANN001
        pass

    def is_speech_detected(self) -> bool:
        return True

    def empty(self) -> bool:
        return True

    def reset(self) -> None:
        pass


def _engine(text: str, logprobs: list[float], **cfg) -> tuple[SimulateStreamingAsr, list, _Recognizer]:  # noqa: ANN003
    events: list = []
    eng = SimulateStreamingAsr(AsrHarnessConfig(enable_diarization=False, punctuation="off", **cfg), on_event=events.append)
    rec = _Recognizer(text, logprobs)
    eng._recognizer = rec
    return eng, events, rec


class ShortTextFilterTests(unittest.TestCase):
    def _final_texts(self, text: str, logprobs: list[float], **cfg) -> list[str]:  # noqa: ANN003
        eng, events, _ = _engine(text, logprobs, emit_partials=False, **cfg)
        eng._ring.append(np.full(2 * SR, 0.1, dtype=np.float32))
        eng._finalize_span(0, 2 * SR, 0, 2 * SR)
        return [e["text"] for e in events if e["type"] == "final"]

    def test_unsure_short_text_is_dropped_without_an_empty_final(self) -> None:
        self.assertEqual(self._final_texts("うん", [-1.1, -0.9]), [])

    def test_confident_short_text_and_long_text_stay(self) -> None:
        self.assertEqual(self._final_texts("はい", [-0.05, -0.1]), ["はい"])
        self.assertEqual(self._final_texts("今日は晴れです", [-1.5] * 7), ["今日は晴れです"])

    def test_filter_can_be_turned_off(self) -> None:
        self.assertEqual(self._final_texts("うん", [-1.1, -0.9], short_text_min_logprob=None), ["うん"])

    def test_default_threshold(self) -> None:
        self.assertAlmostEqual(AsrHarnessConfig().short_text_min_logprob, -0.5)


class PartialDutyTests(unittest.TestCase):
    def _partials(self, duty: float, cost: float) -> int:
        """Partials in one second of a fake wall clock: the decode costs `cost`
        seconds and pushes come every 10 ms (no real time: a busy machine
        cannot change the count)."""
        from unittest import mock

        clock = {"t": 1000.0}
        eng, _, rec = _engine("あいう", [-0.1] * 3, emit_partials=True, partial_clock="wall",
                              partial_interval_sec=0.05, partial_max_duty=duty,
                              early_commit_sec=0.0, turn_commit=False)
        rec.cost = 0.0
        eng._vad = _AlwaysSpeechVad()
        decode = rec.decode_stream

        def costly(s):  # noqa: ANN001, ANN202
            decode(s)
            clock["t"] += cost

        rec.decode_stream = costly
        chunk = np.full(1600, 0.1, dtype=np.float32)
        with mock.patch("time.perf_counter", lambda: clock["t"]):
            t_end = clock["t"] + 1.0
            while clock["t"] < t_end:
                eng.push_pcm(chunk)
                clock["t"] += 0.01
        return rec.calls

    def test_slow_partials_are_spaced_out(self) -> None:
        free = self._partials(0.0, 0.05)    # back to back
        capped = self._partials(0.25, 0.05)  # wait 3 x cost after each
        self.assertGreater(free, capped * 1.8)


class CorpusEvalTests(unittest.TestCase):
    def test_sessions_and_scores(self) -> None:
        try:
            import soundfile as sf
        except ImportError:
            self.skipTest("soundfile not installed")

        from sherpa_embed_asr import corpus_eval as ce

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            rows = []
            for i, text in enumerate(["今日は晴れです。", "明日は雨でしょう。", "はい。"]):
                sf.write(str(cache / f"{i}.wav"), np.full(SR, 0.1 * (i + 1), np.float32), SR)
                rows.append({"id": str(i), "path": f"{i}.wav", "text": text, "sec": 1.0})
            (cache / "manifest.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"
            )
            sessions = ce.build_sessions(cache, per_session=2, gap=(0.5, 0.5), snr_db=20, seed=0)
            self.assertEqual(len(sessions), 2)
            s = sessions[0]
            self.assertEqual(s.text, "今日は晴れです。明日は雨でしょう。")
            self.assertAlmostEqual(s.spans[1][0], 1.5, places=3)
            finals = [
                {"text": "今日は晴れです。", "speech_t0": 0.0, "speech_t1": 1.0},
                {"text": "うん。", "speech_t0": 1.05, "speech_t1": 1.45},  # in the pause
                {"text": "明日は雨です。", "speech_t0": 1.5, "speech_t1": 2.5},
            ]
            sc = ce.score_session(s, finals)
            self.assertEqual(sc["phantom_finals"], 1)
            self.assertEqual(sc["fragments"], 1)
            self.assertGreater(sc["ins"] + sc["del"] + sc["sub"], 0)
            self.assertEqual(sc["marks"]["period"]["tp"], 1)


if __name__ == "__main__":
    unittest.main()


class QualityGateTests(unittest.TestCase):
    def test_gate_flags_regressions_per_snr(self) -> None:
        from sherpa_embed_asr.corpus_eval import gate

        row = {"snr_db": None, "cer": 0.20, "phantom_finals": 0, "marks": {"period": {"f1": 0.78}}}
        noisy = {**row, "snr_db": 10.0, "cer": 0.25, "marks": {"period": {"f1": 0.60}}}
        limits = {"by_snr": {"none": {"cer_max": 0.22, "period_f1_min": 0.74, "phantom_max": 2},
                             "10": {"cer_max": 0.21, "period_f1_min": 0.68}}}
        self.assertEqual(gate([row], {"by_snr": {"none": limits["by_snr"]["none"]}}), [])
        fails = gate([row, noisy], limits)
        self.assertEqual(len(fails), 2)
        self.assertTrue(all(f.startswith("SNR 10") for f in fails))
        self.assertIn("no result", gate([row], limits)[0])

    def test_repo_gate_file_is_valid(self) -> None:
        limits = json.loads((Path(__file__).resolve().parents[2] / "configs" / "ci_quality_gate.json").read_text(encoding="utf-8"))
        self.assertEqual(set(limits["by_snr"]), {"none", "10"})
