#!/usr/bin/env python3
"""Refactor gate: meeting DER / e2e RTF of the native engine (docs/REFACTOR_PLAN.md).

Two session shapes on the JVNV meeting set (``.cache/eval/ja_meet_gate``,
built by ``scripts/make_ja_meeting_jvnv.py --files 6 --out-dir ...``):

* ``isolated``  — per file: reset + reset_diarization (phase24_verify style).
* ``continued`` — one engine, files back to back with ``flush`` between and no
  ``reset_diarization`` (a live session that keeps its speakers). Exposes
  state that survives ``Reset`` (e.g. the window-embedding cache, B2).

The library is chosen with ``SHERPA_EMBED_ASR_LIB`` so a baseline build and
the working tree can be compared on the same machine:

    SHERPA_EMBED_ASR_LIB=/path/base/libsherpa_embed_asr.so \\
      python scripts/refactor_gate.py --label base --out .cache/eval_gate/refactor.json
    python scripts/refactor_gate.py --label new --out .cache/eval_gate/refactor.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
MEET = REPO / ".cache" / "eval" / "ja_meet_gate"


def _speakers(rttm: Path) -> int:
    return len({ln.split()[7] for ln in rttm.read_text(encoding="utf-8").splitlines()
                if len(ln.split()) >= 8 and ln.split()[0] == "SPEAKER"})


class _Collector:
    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.speaker_turns: list = []
        self.final_turns: list = []
        self.relabel: list = []

    def __call__(self, ev: dict) -> None:
        et = ev.get("type")
        if et == "speaker_relabel" and ev.get("final"):
            self.relabel[:] = list(ev.get("segments") or [])
            return
        t0, t1 = float(ev.get("t0") or 0.0), float(ev.get("t1") or 0.0)
        if et == "overlap" and not ev.get("spk_id"):
            return
        if et in ("speaker", "overlap"):
            self.speaker_turns.append((t0, t1, str(ev.get("spk_id") or "spk_0")))
        elif et == "final":
            self.final_turns.append((t0, t1, str(ev.get("spk_id") or ev.get("speaker") or "spk_0")))


def _score(col: _Collector, ref, pcm) -> float:
    from sherpa_embed_asr.der_fair import score_fair
    from sherpa_embed_asr.meeting_eval import apply_relabel

    hyp = col.speaker_turns or col.final_turns
    if col.relabel:
        hyp = [(a, b, apply_relabel(a, b, s, col.relabel)) for a, b, s in hyp]
    return score_fair(ref, hyp, pcm, sr=16000).der


def _engine(col: _Collector, nspk: int, overrides: dict):
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg = AsrHarnessConfig.from_json(REPO / "configs" / "asr_diarization_der.json")
    cfg.emit_partials = False
    cfg.provider = "cpu"
    cfg.diarization_expected_speakers = nspk
    native = []  # C++-only options (not config fields): the engine's option string
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
        else:
            native.append(f"{k}={str(v).lower() if isinstance(v, bool) else v}")
    eng = NativeStreamingAsr(cfg.resolve(REPO), on_event=col, root=REPO, native_options=";".join(native))
    eng.init()
    return eng


def _push(eng, pcm) -> float:
    t0 = time.perf_counter()
    for i in range(0, pcm.size, 1600):
        eng.push_pcm(pcm[i: i + 1600])
    eng.flush()
    return time.perf_counter() - t0


def run(overrides: dict) -> dict:
    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.der import parse_rttm

    files = []
    for wav in sorted(MEET.glob("meet*.wav")):
        pcm, sr = read_wav(wav)
        files.append((wav.name, pcm, parse_rttm(wav.with_suffix(".rttm")),
                      _speakers(wav.with_suffix(".rttm")), len(pcm) / sr))
    if not files:
        raise SystemExit(f"no meeting files under {MEET}")
    out: dict = {}

    rows = []
    col = _Collector()
    for name, pcm, ref, nspk, dur in files:
        eng = _engine(col, nspk, overrides)
        col.clear()
        wall = _push(eng, pcm)
        rows.append({"wav": name, "audio_sec": dur, "wall_sec": wall, "der": _score(col, ref, pcm)})
        eng.close()
    out["isolated"] = rows

    rows = []
    col = _Collector()
    eng = _engine(col, 0, overrides)
    for name, pcm, ref, _nspk, dur in files:
        col.clear()
        wall = _push(eng, pcm)  # flush → Reset; speakers kept
        rows.append({"wav": name, "audio_sec": dur, "wall_sec": wall, "der": _score(col, ref, pcm)})
    eng.close()
    out["continued"] = rows

    for key in ("isolated", "continued"):
        r = out[key]
        audio = sum(x["audio_sec"] for x in r)
        out[key + "_summary"] = {
            "der_w": sum(x["der"] * x["audio_sec"] for x in r) / audio,
            "rtf_w": sum(x["wall_sec"] for x in r) / audio,
            "rtf_max": max(x["wall_sec"] / x["audio_sec"] for x in r),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", default=str(REPO / ".cache" / "eval_gate" / "refactor_gate.json"))
    ap.add_argument("--set", action="append", default=[], help="config field override KEY=VALUE (JSON value)")
    a = ap.parse_args()
    over = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            over[k] = json.loads(v)
        except json.JSONDecodeError:
            over[k] = v
    res = run(over)
    res["label"] = a.label
    res["lib"] = os.environ.get("SHERPA_EMBED_ASR_LIB", "build/")
    res["overrides"] = over
    for key in ("isolated", "continued"):
        s = res[key + "_summary"]
        print(f"[{a.label}] {key:9s} der_w={s['der_w']:.4f} rtf_w={s['rtf_w']:.4f} rtf_max={s['rtf_max']:.4f}",
              flush=True)
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    prev.append(res)
    path.write_text(json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
