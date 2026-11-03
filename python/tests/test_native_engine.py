"""NativeStreamingAsr: the C++ engine behind the Python engine's interface.

Step 1 of one product engine (the bench app runs it with ASR_ENGINE=native):
the same AsrHarnessConfig in, the same event dicts out.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from native_build import has_sherpa, library
from sherpa_embed_asr.errors import ModelNotReadyError
from sherpa_embed_asr.native_engine import NativeStreamingAsr, find_library, load_library

REPO = Path(__file__).resolve().parents[2]
SR = 16000
WAVS = REPO / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/test_wavs"
READY = (
    library() is not None
    and has_sherpa()
    and (WAVS / "1.wav").is_file()
    and (REPO / "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx").is_file()
    and importlib.util.find_spec("sherpa_onnx") is not None
)
DROP = {"rtf", "wall_sec", "provider_used", "audio_sec", "warning"}


def _norm(v):  # noqa: ANN001, ANN202
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in sorted(v.items()) if k not in DROP}
    return v


def _burst() -> np.ndarray:
    """Speaker A, reversed speech (a text-less 'voice'), speaker B."""
    from sherpa_embed_asr.audio_io import read_wav_mono

    a1, a2, a4 = (read_wav_mono(WAVS / f"{k}.wav") for k in (1, 2, 4))
    sil = np.zeros(SR, np.float32)
    return np.concatenate([a1, sil, a4[8000:32000][::-1], sil, a2])


def _cfg(name: str, **over):  # noqa: ANN003, ANN202
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg = AsrHarnessConfig.from_json(REPO / "configs" / name)
    cfg.parallel_workers = 1
    cfg.partial_clock = "stream"
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg.resolve(REPO)


def _run(engine_cls, cfg, pcm: np.ndarray, **kw) -> tuple[list[dict], object]:  # noqa: ANN001
    events: list[dict] = []
    eng = engine_cls(cfg, on_event=events.append, **kw)
    eng.init()
    for i in range(0, pcm.size, 1600):
        eng.push_pcm(pcm[i : i + 1600])
    eng.flush()
    return events, eng


class LibraryTests(unittest.TestCase):
    def test_missing_library_is_model_not_ready(self) -> None:
        with mock.patch.dict(os.environ, {"SHERPA_EMBED_ASR_LIB": "/nope/libsherpa_embed_asr.so"}):
            self.assertIsNone(find_library(REPO))
            with self.assertRaises(ModelNotReadyError):
                NativeStreamingAsr(_cfg("asr_default.json")).init()


@unittest.skipUnless(READY, "native ASR build or models missing")
class NativeEngineTests(unittest.TestCase):
    def test_same_events_as_the_python_engine(self) -> None:
        from sherpa_embed_asr.pipeline import SimulateStreamingAsr

        pcm = _burst()
        for name, partials, growth in (
            ("asr_diarization.json", True, 0.0),
            ("asr_default.json", False, 0.0),
            ("asr_default.json", True, 1.0),  # partial_growth (ported to C++)
        ):
            with self.subTest(config=name, partials=partials, growth=growth):
                cfg = _cfg(name, emit_partials=partials, partial_growth=growth)
                py, e1 = _run(SimulateStreamingAsr, cfg, pcm)
                nat, e2 = _run(NativeStreamingAsr, cfg, pcm, root=REPO)
                e1.close()
                e2.close()
                py = [_norm(e) for e in py if e["type"] != "metrics"]
                nat = [_norm(e) for e in nat if e["type"] != "metrics"]
                self.assertTrue(any(e["type"] == "final" for e in py))
                self.assertEqual(nat, py)

    def test_same_llm_records_as_the_python_engine(self) -> None:
        """llm_session / llm_context (ported to C++): same records, same ids."""
        from sherpa_embed_asr.pipeline import SimulateStreamingAsr

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "terms.csv"
            # 「です」→「デス」: a dictionary edit in most finals
            path.write_text("用語,読み,別名\nデス,です,です\n", encoding="utf-8")
            for name in ("asr_diarization.json", "asr_default.json"):
                with self.subTest(config=name):
                    cfg = _cfg(name, llm_context=True, llm_context_reading="off", dictionary_path=str(path),
                               llm_context_low_logprob=-0.3)
                    py, e1 = _run(SimulateStreamingAsr, cfg, _burst())
                    nat, e2 = _run(NativeStreamingAsr, cfg, _burst(), root=REPO)
                    e1.close()
                    e2.close()
                    py = [_norm(e) for e in py if e["type"] != "metrics"]
                    nat = [_norm(e) for e in nat if e["type"] != "metrics"]
                    ctx = [e for e in py if e["type"] == "llm_context"]
                    self.assertTrue(ctx and ctx[0]["tokens"])
                    self.assertTrue(any(e["dictionary_edits"] for e in ctx))
                    self.assertEqual(nat, py)

    def test_async_finalization_gives_the_same_events(self) -> None:
        """parallel_workers != 1 (ported to C++): finals on a worker thread,
        same events as the serial engine (partials off: they are skipped
        while finals wait, as in python)."""
        import threading

        pcm = _burst()
        for name in ("asr_diarization.json", "asr_default.json"):
            with self.subTest(config=name):
                serial, e1 = _run(NativeStreamingAsr, _cfg(name, emit_partials=False, llm_context=True,
                                                           llm_context_reading="off"), pcm, root=REPO)
                e1.close()
                threads: set = set()
                events: list[dict] = []
                cfg = _cfg(name, emit_partials=False, llm_context=True, llm_context_reading="off",
                           parallel_workers=0)

                def on_event(ev: dict) -> None:
                    threads.add(threading.get_ident())
                    events.append(ev)

                eng = NativeStreamingAsr(cfg, on_event=on_event, root=REPO)
                eng.init()
                for i in range(0, pcm.size, 1600):
                    eng.push_pcm(pcm[i : i + 1600])
                self.assertGreaterEqual(eng.pending_seconds, 0.0)
                eng.drain()
                self.assertEqual(eng.pending_seconds, 0.0)
                eng.flush()
                eng.close()
                self.assertIn(threading.get_ident(), threads)  # engine_ready / llm_session
                self.assertGreater(len(threads), 1)  # finals came from the worker
                strip = lambda evs: [_norm(e) for e in evs if e["type"] != "metrics"]  # noqa: E731
                self.assertEqual(strip(events), strip(serial))

    def test_ready_event_metrics_and_stage_times(self) -> None:
        events, eng = _run(NativeStreamingAsr, _cfg("asr_diarization.json", emit_partials=True), _burst(), root=REPO)
        ready = next(e for e in events if e.get("text") == "engine_ready")
        self.assertEqual((ready["engine"], ready["diarization"]), ("native", True))
        self.assertIsInstance(ready["native_ignored"], list)  # python-only settings that differ
        m = eng.metrics
        self.assertGreater(len(m.samples), 0)
        self.assertGreater(m.diarization_wall_sec, 0.0)
        self.assertGreater(m.punctuation_wall_sec, 0.0)
        self.assertGreater(m.partial_calls, 0)
        self.assertEqual(eng.diarizer.speaker_count, 2)
        segs = eng.relabel_speakers()
        self.assertTrue(segs and {"t0", "t1", "from", "to"} <= set(segs[0]))
        self.assertIn('"segments"', eng.export("json"))
        eng.close()

    def test_partials_switch_at_run_time(self) -> None:
        cfg = _cfg("asr_default.json", emit_partials=True)
        events, eng = _run(NativeStreamingAsr, cfg, _burst()[: 8 * SR], root=REPO)
        self.assertTrue(any(e["type"] == "partial" for e in events))
        events.clear()
        eng.config.emit_partials = False  # the bench does this before live capture
        eng.reset()
        for i in range(0, 8 * SR, 1600):
            eng.push_pcm(_burst()[i : i + 1600])
        eng.flush()
        self.assertFalse(any(e["type"] == "partial" for e in events))
        self.assertTrue(any(e["type"] == "final" for e in events))
        # Anything but the partial cadence cannot change at run time.
        rc = eng._lib.asr_engine_set_options(eng._handle, b"vad_threshold=0.9")
        self.assertEqual(rc, -1)
        self.assertIn(b"vad_threshold", eng._lib.asr_engine_last_error(eng._handle))
        eng.close()

    def test_dictionary_is_the_cpp_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "terms.csv"
            path.write_text("用語,読み,別名\nクバネティス,くばねてぃす,kube\n", encoding="utf-8")
            eng = NativeStreamingAsr(_cfg("asr_default.json", dictionary_path=str(path)), root=REPO)
            eng.init()
            self.assertEqual(eng._dictionary.apply("kubeとクバネテス"), "クバネティスとクバネティス")
            self.assertTrue(eng._hotwords.startswith("クバネティス"))  # same line as the python engine builds
            eng.close()

    def test_library_handle_is_shared(self) -> None:
        path = find_library(REPO)
        self.assertIs(load_library(path), load_library(path))
        self.assertIsInstance(load_library(path), ctypes.CDLL)


if __name__ == "__main__":
    unittest.main()
