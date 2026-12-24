"""Run one engine on test audio in its own process (test_native_engine).

The Python engine loads the ``sherpa_onnx`` wheel's onnxruntime, the C++
engine the onnxruntime next to ``sherpa_embed_asr.dll``. On Windows the two
in one process can crash (the first DLL of a name wins; target PC: access
violations late in a run), so the parity tests run each engine here and
compare the JSON events.

  python engine_child.py '{"engine": "python"|"native", "config": "asr_default.json",
                           "over": {...}, "audio": "burst"|"burst8"}'

Prints {"events": [...], "threads": n, "caller_thread_events": bool,
"pending_after_drain": s}.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import numpy as np
from sherpa_embed_asr.install_root import asr_model_dir

REPO = Path(__file__).resolve().parents[2]
SR = 16000
WAVS = asr_model_dir(REPO) / "test_wavs"


def burst() -> np.ndarray:
    """Speaker A, reversed speech (a text-less 'voice'), speaker B."""
    from sherpa_embed_asr.audio_io import read_wav_mono

    a1, a2, a4 = (read_wav_mono(WAVS / f"{k}.wav") for k in (1, 2, 4))
    sil = np.zeros(SR, np.float32)
    return np.concatenate([a1, sil, a4[8000:32000][::-1], sil, a2])


def config(name: str, **over):  # noqa: ANN003, ANN201
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg = AsrHarnessConfig.from_json(REPO / "configs" / name)
    cfg.parallel_workers = 1
    cfg.partial_clock = "stream"
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg.resolve(REPO)


def run(spec: dict) -> dict:
    cfg = config(spec["config"], **spec.get("over", {}))
    pcm = burst()
    if spec.get("audio") == "burst8":
        pcm = pcm[: 8 * SR]
    events: list[dict] = []
    threads: set[int] = set()

    def on_event(ev: dict) -> None:
        threads.add(threading.get_ident())
        events.append(ev)

    if spec["engine"] == "native":
        from sherpa_embed_asr.native_engine import NativeStreamingAsr

        # parity with the Python engine, which has no 正文化
        # nor the longer lead of a piece after a commit cut (C++ only, docs/CER_TARGET.md §3)
        eng = NativeStreamingAsr(cfg, on_event=on_event, root=REPO, seibunka=False, correction=False, conditioning=False,
                                 punct_tidy=False, native_options="asr_cut_lead_sec=0;asr_hole_sec=0;vad_rescue_db=0;asr_redecode_gap_sec=0;"
                                                "asr_native_decode=0")  # the same recognizer (test_native_decoder.py)
    else:
        from sherpa_embed_asr.pipeline import SimulateStreamingAsr

        eng = SimulateStreamingAsr(cfg, on_event=on_event)
    eng.init()
    for i in range(0, pcm.size, 1600):
        eng.push_pcm(pcm[i : i + 1600])
    eng.drain()
    pending = float(getattr(eng, "pending_seconds", 0.0))
    eng.flush()
    eng.close()
    return {"events": events, "threads": len(threads), "caller_thread_events": threading.get_ident() in threads,
            "pending_after_drain": pending}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    print(json.dumps(run(json.loads(sys.argv[1])), ensure_ascii=False))
