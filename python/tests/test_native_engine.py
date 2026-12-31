"""NativeStreamingAsr: the C++ engine behind the Python engine's interface.

Step 1 of one product engine (the bench app runs it with ASR_ENGINE=native):
the same AsrHarnessConfig in, the same event dicts out.

Process isolation: the C++ engine never runs in the pytest process. The
parity tests run each engine in its own child (``engine_child.py``) and
compare the JSON events; the other tests re-run themselves in a child pytest
(:func:`_isolated`). On Windows the sherpa_onnx wheel's onnxruntime (loaded
by other tests / the Python engine) and the one next to sherpa_embed_asr.dll
in one process gave access violations on the target PC.
"""

from __future__ import annotations

import ctypes
import functools
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from native_build import has_sherpa, library, subprocess_env
from sherpa_embed_asr.errors import ModelNotReadyError
from sherpa_embed_asr.install_root import asr_model_dir
from sherpa_embed_asr.native_engine import NativeStreamingAsr, dll_dirs, find_library, load_library, resolve_engine

REPO = Path(__file__).resolve().parents[2]
SR = 16000
WAVS = asr_model_dir(REPO) / "test_wavs"
READY = (
    library() is not None
    and has_sherpa()
    and (WAVS / "1.wav").is_file()
    and (REPO / "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx").is_file()
    and importlib.util.find_spec("sherpa_onnx") is not None
)
# t0_unix / t1_unix: wall clock of the run (A3), native only and different per run
DROP = {"rtf", "wall_sec", "provider_used", "audio_sec", "warning", "t0_unix", "t1_unix"}


CHILD_ENV = "SHERPA_EMBED_ASR_TEST_CHILD"
HERE = Path(__file__).resolve().parent


def _child_env() -> dict[str, str]:
    env = subprocess_env()
    env[CHILD_ENV] = "1"
    env["PYTHONPATH"] = os.pathsep.join([str(REPO / "python"), str(HERE), env.get("PYTHONPATH", "")])
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _child_run(engine: str, config: str, audio: str = "burst", **over) -> dict:  # noqa: ANN003
    """One engine on the test audio in its own process (engine_child.py)."""
    spec = json.dumps({"engine": engine, "config": config, "over": over, "audio": audio}, ensure_ascii=False)
    proc = subprocess.run(
        [sys.executable, str(HERE / "engine_child.py"), spec],
        env=_child_env(), capture_output=True, text=True, encoding="utf-8", timeout=900,
    )
    if proc.returncode != 0:
        raise AssertionError(f"{engine} child failed ({proc.returncode}):\n{proc.stderr[-4000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _isolated(test):  # noqa: ANN001, ANN202
    """Run this test in a child pytest (the C++ engine stays out of this process)."""

    @functools.wraps(test)
    def wrapper(self):  # noqa: ANN001, ANN202
        if os.environ.get(CHILD_ENV) == "1":
            return test(self)
        node = f"{Path(__file__).resolve()}::{type(self).__name__}::{test.__name__}"
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", node],
            cwd=str(REPO / "python"), env=_child_env(), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=900,
        )
        if proc.returncode != 0:
            self.fail(f"child pytest failed ({proc.returncode}):\n{proc.stdout[-4000:]}\n{proc.stderr[-2000:]}")
        return None

    return wrapper


def _norm(v):  # noqa: ANN001, ANN202
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in sorted(v.items()) if k not in DROP}
    return v


from engine_child import burst as _burst  # noqa: E402
from engine_child import config as _cfg  # noqa: E402


def _events(result: dict) -> list:
    return [_norm(e) for e in result["events"] if e["type"] != "metrics"]


# llm_context schema /2: fields only the C++ engine knows (runtime state:
# unix times, channel, speaker identity, overlaps, char times, input level,
# the session's live terms / speakers) and its llm_update records. The rest
# must match the python reference record by record.
LLM_NATIVE_ONLY = {"channel", "speaker_name", "speaker_identity", "overlaps", "char_times", "audio",
                   "library_version", "live_hotwords", "session_terms", "speakers", "input", "text_processing"}


def _llm_shared(events: list) -> list:
    out = []
    for e in events:
        if e["type"] == "llm_update":
            continue
        if e["type"] in ("llm_context", "llm_session"):
            e = {k: v for k, v in e.items() if k not in LLM_NATIVE_ONLY}
        out.append(e)
    return out


def _run(engine_cls, cfg, pcm: np.ndarray, **kw) -> tuple[list[dict], object]:  # noqa: ANN001
    events: list[dict] = []
    eng = engine_cls(cfg, on_event=events.append, **kw)
    eng.init()
    for i in range(0, pcm.size, 1600):
        eng.push_pcm(pcm[i : i + 1600])
    eng.flush()
    return events, eng


class LibraryTests(unittest.TestCase):
    def test_auto_engine_is_native_when_the_library_is_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp)
            with mock.patch.dict(os.environ, {"SHERPA_EMBED_ASR_LIB": ""}):
                self.assertEqual(resolve_engine(None, empty)[0], "python")
                self.assertEqual(resolve_engine("auto", empty)[0], "python")
                self.assertEqual(resolve_engine("native", empty)[0], "native")  # error at init
                (empty / "bin").mkdir()
                (empty / "bin" / ("sherpa_embed_asr.dll" if sys.platform == "win32"
                                  else "libsherpa_embed_asr.so")).write_bytes(b"")
                self.assertEqual(resolve_engine("", empty)[0], "native")
                self.assertEqual(resolve_engine("python", empty)[0], "python")
            with self.assertRaises(ValueError):
                resolve_engine("cpp", empty)

    def test_dll_dirs_of_a_dev_build(self) -> None:
        """build/Release: the sherpa-onnx DLLs come from the configured SHERPA_ONNX_ROOT."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "build" / "Release").mkdir(parents=True)
            (t / "ort" / "bin").mkdir(parents=True)
            (t / "extra").mkdir()
            (t / "build" / "CMakeCache.txt").write_text(f"SHERPA_ONNX_ROOT:PATH={t / 'ort'}\n", encoding="utf-8")
            lib = t / "build" / "Release" / "sherpa_embed_asr.dll"
            with mock.patch.dict(os.environ, {"SHERPA_EMBED_ASR_DLL_DIRS": str(t / "extra"), "SHERPA_ONNX_ROOT": ""}):
                dirs = dll_dirs(lib)
            self.assertEqual(dirs, [(t / "build" / "Release").resolve(), (t / "extra").resolve(),
                                    (t / "ort" / "bin").resolve()])

    def test_missing_library_is_model_not_ready(self) -> None:
        with mock.patch.dict(os.environ, {"SHERPA_EMBED_ASR_LIB": "/nope/libsherpa_embed_asr.so"}):
            self.assertIsNone(find_library(REPO))
            with self.assertRaises(ModelNotReadyError):
                NativeStreamingAsr(_cfg("asr_default.json")).init()


@unittest.skipUnless(READY, "native ASR build or models missing")
class NativeEngineTests(unittest.TestCase):
    def test_same_events_as_the_python_engine(self) -> None:
        for name, partials, growth in (
            ("asr_diarization.json", True, 0.0),
            ("asr_default.json", False, 0.0),
            ("asr_default.json", True, 1.0),  # partial_growth (ported to C++)
        ):
            with self.subTest(config=name, partials=partials, growth=growth):
                over = {"emit_partials": partials, "partial_growth": growth}
                py = _events(_child_run("python", name, **over))
                nat = _events(_child_run("native", name, **over))
                self.assertTrue(any(e["type"] == "final" for e in py))
                self.assertEqual(nat, py)

    def test_same_llm_records_as_the_python_engine(self) -> None:
        """llm_session / llm_context (ported to C++): same records, same ids."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "terms.csv"
            # 「です」→「デス」: a dictionary edit in most finals
            path.write_text("用語,読み,別名\nデス,です,です\n", encoding="utf-8")
            for name in ("asr_diarization.json", "asr_default.json"):
                with self.subTest(config=name):
                    over = {"llm_context": True, "llm_context_reading": "off", "dictionary_path": str(path),
                            "llm_context_low_logprob": -0.3}
                    py = _events(_child_run("python", name, **over))
                    nat = _llm_shared(_events(_child_run("native", name, **over)))
                    ctx = [e for e in py if e["type"] == "llm_context"]
                    self.assertTrue(ctx and ctx[0]["tokens"])
                    self.assertTrue(any(e["dictionary_edits"] for e in ctx))
                    self.assertEqual(nat, py)

    def test_async_finalization_gives_the_same_events(self) -> None:
        """parallel_workers != 1 (ported to C++): finals on a worker thread,
        same events as the serial engine (partials off: they are skipped
        while finals wait, as in python)."""
        for name in ("asr_diarization.json", "asr_default.json"):
            with self.subTest(config=name):
                over = {"emit_partials": False, "llm_context": True, "llm_context_reading": "off"}
                serial = _child_run("native", name, **over)
                par = _child_run("native", name, parallel_workers=0, **over)
                self.assertTrue(par["caller_thread_events"])  # engine_ready / llm_session
                self.assertGreater(par["threads"], 1)  # finals came from the worker
                self.assertEqual(serial["threads"], 1)
                self.assertEqual(par["pending_after_drain"], 0.0)
                self.assertEqual(_events(par), _events(serial))

    @_isolated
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
        # A, A (played backwards), B. The clip's first 0.6 s may be cut off as a
        # piece of their own (one LSB decides): not a third speaker (unsettled_similarity)
        self.assertEqual(eng.diarizer.speaker_count, 2)
        segs = eng.relabel_speakers()
        self.assertTrue(segs and {"t0", "t1", "from", "to"} <= set(segs[0]))
        self.assertIn('"segments"', eng.export("json"))
        eng.close()

    @_isolated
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

    @_isolated
    def test_reset_diarization_starts_a_new_meeting(self) -> None:
        cfg = _cfg("asr_diarization.json", emit_partials=False)
        first, eng = _run(NativeStreamingAsr, cfg, _burst(), root=REPO)
        ids = [e["spk_id"] for e in first if e["type"] == "final"]
        self.assertEqual(len(set(ids)), 2)
        self.assertEqual(eng.diarizer.speaker_count, 2)
        eng.reset_diarization()
        self.assertEqual(eng.diarizer.speaker_count, 0)
        self.assertEqual(json.loads(eng.export("json"))["segments"], [])  # transcript cleared
        events: list[dict] = []
        eng.on_event = events.append
        pcm = _burst()
        for i in range(0, pcm.size, 1600):
            eng.push_pcm(pcm[i : i + 1600])
        eng.flush()
        self.assertEqual([e["spk_id"] for e in events if e["type"] == "final"], ids)  # spk_0 again, same ids
        eng.close()

    @_isolated
    def test_relabel_to_the_automatic_count_keeps_the_automatic_result(self) -> None:
        cfg = _cfg("asr_diarization.json", emit_partials=False)
        _events, eng = _run(NativeStreamingAsr, cfg, _burst(), root=REPO)
        auto = [(round(x["t0"], 2), x["to"]) for x in eng.relabel_speakers(0)]
        n = len({to for _t, to in auto})
        self.assertEqual([(round(x["t0"], 2), x["to"]) for x in eng.relabel_speakers(n)], auto)
        one = eng.relabel_speakers(1)
        self.assertEqual(len({x["to"] for x in one}), 1)
        eng.close()

    @_isolated
    def test_dictionary_is_the_cpp_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "terms.csv"
            path.write_text("用語,読み,別名\nクバネティス,くばねてぃす,kube\n", encoding="utf-8")
            eng = NativeStreamingAsr(_cfg("asr_default.json", dictionary_path=str(path)), root=REPO)
            eng.init()
            self.assertEqual(eng._dictionary.apply("kubeとクバネテス"), "クバネティスとクバネティス")
            self.assertTrue(eng._hotwords.startswith("クバネティス"))  # same line as the python engine builds
            eng.close()

    def test_out_of_range_options_fail_init(self) -> None:
        eng = NativeStreamingAsr(_cfg("asr_default.json", parallel_workers=100000), root=REPO)
        with self.assertRaises(Exception) as cm:
            eng.init()
        self.assertIn("parallel_workers", str(cm.exception))
        eng.close()

    def test_mix_of_opposite_phase_channels_is_turned_over(self) -> None:
        pcm = np.asarray(_burst(), dtype=np.float32).reshape(-1)[: 5 * 16000]
        for other, inverted in ((pcm, 0), (-pcm, 1)):
            eng = NativeStreamingAsr(_cfg("asr_default.json"), root=REPO)
            eng.init()
            eng.push_pcm_channels(np.stack([pcm, other], axis=1))
            eng.flush()
            st = json.loads(eng._read_text(eng._lib.asr_engine_stats_json))
            eng.close()
            self.assertEqual(st["input_inverted_channels"], inverted)
            self.assertEqual(st["mix_cancelled_sec"], 0)  # turned over before it cost anything

    def test_close_inside_on_event_is_refused(self) -> None:
        eng = NativeStreamingAsr(_cfg("asr_default.json", parallel_workers=1), root=REPO)
        eng.init()
        seen: list = []

        def on_event(ev: dict) -> None:
            if ev.get("type") == "final" and not seen:
                try:
                    eng.close()
                except RuntimeError as exc:
                    seen.append(str(exc))

        eng.on_event = on_event
        for c in _burst():
            eng.push_pcm(c)
        eng.flush()
        self.assertTrue(seen and "inside on_event" in seen[0])
        self.assertIsNotNone(eng._handle)  # still owned, closed below
        eng.close()
        self.assertIsNone(eng._handle)

    @_isolated
    def test_engine_call_from_a_worker_event_is_refused(self) -> None:
        """Events come from the finalization worker while flush() holds the
        engine lock: a call back into the engine must fail, not wait forever."""
        eng = NativeStreamingAsr(_cfg("asr_diarization.json", parallel_workers=3), root=REPO)
        eng.init()
        seen: list = []

        def on_event(ev: dict) -> None:
            if ev.get("type") == "final" and not seen:
                try:
                    eng.rename_speaker(ev["spk_id"], "A")
                except RuntimeError as exc:
                    seen.append(str(exc))

        eng.on_event = on_event
        runner = threading.Thread(target=lambda: ([eng.push_pcm(c) for c in _burst()], eng.flush()), daemon=True)
        runner.start()
        runner.join(120)
        self.assertFalse(runner.is_alive(), "deadlock")
        self.assertTrue(seen and "event callback" in seen[0], seen)
        eng.close()

    @_isolated
    def test_library_handle_is_shared(self) -> None:
        path = find_library(REPO)
        self.assertIs(load_library(path), load_library(path))
        self.assertIsInstance(load_library(path), ctypes.CDLL)


if __name__ == "__main__":
    unittest.main()
