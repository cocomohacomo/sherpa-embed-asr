"""Native C ABI ↔ Python reference equivalence (Phase 14).

Runs ``build/asr_events_jsonl`` and the Python engine on the same WAV with
the same settings and requires identical final / speaker / overlap / turn
events. Skipped when the native build or the models are not present.

Build first::

    SHERPA_ONNX_ROOT=<sherpa-onnx with include/ + lib/> cmake -S . -B build
    cmake --build build --parallel
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BIN = REPO / "build" / "asr_events_jsonl"
EMB = REPO / "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
SEG = REPO / "models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
ASR = REPO / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/tokens.txt"
WAVS = [
    REPO / "testdata/fixtures/mic_clip_5s.wav",
    REPO / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/test_wavs/1.wav",
    REPO / "testdata/fixtures/multi_spk_synth_16k.wav",
]


def _sherpa_lib() -> str:
    spec = importlib.util.find_spec("sherpa_onnx")
    return str(Path(spec.origin).parent / "lib") if spec and spec.origin else ""


def _rows_native(wav: Path) -> list[tuple]:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{REPO / 'build'}:{_sherpa_lib()}:" + env.get("LD_LIBRARY_PATH", "")
    opts = (
        f"embedding_model={EMB};segmentation_model={SEG};emit_partials=0;"
        f"punct_model={REPO / 'configs/punct_ja_cv.tsv'}"
    )
    out = subprocess.run(
        [str(BIN), str(wav), "--diarization", "--options", opts,
         "--model-dir", str(ASR.parent), "--vad", str(REPO / "models/silero_vad.int8.onnx")],
        capture_output=True, text=True, env=env, check=True, cwd=REPO,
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
    return rows


def _rows_python(wav: Path) -> list[tuple]:
    from asr_sherpa_lfm.der_eval import _read_wav_f32
    from asr_sherpa_lfm.pipeline import AsrHarnessConfig, SimulateStreamingAsr

    cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_diarization.json")
    cfg.emit_partials = False
    cfg.parallel_workers = 1
    cfg.embedding_model = str(EMB)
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
    return rows


@unittest.skipUnless(
    BIN.is_file() and EMB.is_file() and SEG.is_file() and ASR.is_file(),
    "native build or models missing",
)
class NativeEquivalenceTests(unittest.TestCase):
    def test_native_events_equal_python(self) -> None:
        for wav in WAVS:
            with self.subTest(wav=wav.name):
                self.assertEqual(_rows_native(wav), _rows_python(wav))


if __name__ == "__main__":
    unittest.main()


class InstallRootTests(unittest.TestCase):
    def test_discovery_order_and_validation(self) -> None:
        import tempfile

        from asr_sherpa_lfm.install_root import discover_install_root, validate_bundle

        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(discover_install_root(tmp), Path(tmp))
            old = os.environ.get("ASR_SHERPA_LFM_ROOT")
            os.environ["ASR_SHERPA_LFM_ROOT"] = tmp
            try:
                self.assertEqual(discover_install_root(), Path(tmp))
                self.assertTrue(any(p.startswith("missing:") for p in validate_bundle()))
            finally:
                if old is None:
                    os.environ.pop("ASR_SHERPA_LFM_ROOT")
                else:
                    os.environ["ASR_SHERPA_LFM_ROOT"] = old
        # The dev checkout itself is a valid root when models are fetched.
        if (REPO / "models/silero_vad.int8.onnx").is_file():
            self.assertEqual(discover_install_root(), REPO)


@unittest.skipUnless((REPO / "dist/asr-sherpa-lfm/bin/asr_bundle_check").is_file(), "distro not packed")
class DistroTests(unittest.TestCase):
    def test_packed_distro_runs_in_clean_env_from_any_cwd(self) -> None:
        dist = REPO / "dist/asr-sherpa-lfm"
        env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp"}
        check = subprocess.run([str(dist / "bin/asr_bundle_check")], env=env, cwd="/", capture_output=True, text=True)
        self.assertEqual(check.returncode, 0, check.stdout)
        out = subprocess.run(
            [str(dist / "bin/asr_events_jsonl"), str(WAVS[1]), "--diarization", "--options", "emit_partials=0"],
            env=env, cwd="/", capture_output=True, text=True, check=True,
        ).stdout
        finals = [json.loads(x) for x in out.splitlines() if '"final"' in x]
        self.assertTrue(finals and all(f["spk_id"] for f in finals))
