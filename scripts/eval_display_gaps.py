#!/usr/bin/env python3
"""What the screen gets while someone talks (docs/REALTIME_FEEDBACK.md).

The audio is pushed in real time (100 ms chunks, ``--speed`` x); every
partial / final is stamped with the wall clock. Reported:

* update gaps while speech is going on (between two shown updates, partial or
  final): median / p95 / max — a long gap is the screen standing still;
* final latency: wall time of the final minus the wall time its speech ended;
* first-text latency: per utterance, from the moment 0.5 s into its speech
  was spoken to the first shown event (partial or final) whose audio reaches
  that moment — the wait before anything of what was said shows;
* partials skipped while finals waited (the engine's rule) show up as gaps.

    python scripts/eval_display_gaps.py audio.wav --options "asr_languages=en:models/…"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))


def run(wav: Path, options: str, speed: float, config: str, partials: bool = True) -> dict:
    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg = AsrHarnessConfig.from_json(REPO / config).resolve(REPO)
    cfg.emit_partials = partials
    pcm, sr = read_wav(wav)
    events: list[tuple[float, dict]] = []
    t0 = [0.0]
    eng = NativeStreamingAsr(cfg, on_event=lambda e: events.append((time.perf_counter() - t0[0], e))
                             if e.get("type") in ("partial", "final") else None, native_options=options)
    eng.init()
    chunk = int(0.1 * sr)
    t0[0] = time.perf_counter()
    for i in range(0, pcm.size, chunk):
        due = t0[0] + (i / sr) / speed
        while time.perf_counter() < due:
            time.sleep(0.002)
        eng.push_pcm(pcm[i: i + chunk].astype(np.float32))
    eng.flush()
    eng.close()
    finals = [(w, e) for w, e in events if e["type"] == "final"]
    # speech spans (audio time) from the finals; updates inside them count
    spans = [(float(e.get("speech_t0", e["t0"])), float(e.get("speech_t1", e["t1"]))) for _, e in finals]

    def speaking(wall: float) -> bool:
        a = wall * speed
        return any(s0 <= a <= s1 + 0.5 for s0, s1 in spans)

    shown = [w for w, e in events if e.get("text")]
    gaps = [b - a for a, b in zip(shown, shown[1:]) if speaking(a)]
    lat = [w - float(e.get("speech_t1", e["t1"])) / speed for w, e in finals]
    # first text of each utterance: the earliest shown event (partial or
    # final) whose audio reaches 0.5 s into it — a final cut out of a longer
    # stretch was often on screen already in the partial before the cut
    first = []
    texts = [(w, float(x.get("t0", 0.0)), float(x.get("t1", 0.0))) for w, x in events if x.get("text")]
    for _w, e in finals:
        s0 = float(e.get("speech_t0", e["t0"]))
        s1 = float(e.get("speech_t1", e["t1"]))
        probe = min(s0 + 0.5, s1)
        cands = [w for w, a, b in texts if a <= probe + 0.05 and b >= probe]
        if cands:
            first.append(min(cands) - probe / speed)
    q = lambda xs, p: round(float(np.percentile(xs, p)), 3) if xs else None  # noqa: E731
    return {"options": options, "partials_on": partials, "partials": sum(1 for _, e in events if e["type"] == "partial"),
            "finals": len(finals), "gap_median": q(gaps, 50), "gap_p95": q(gaps, 95),
            "gap_max": round(max(gaps), 3) if gaps else None,
            "final_latency_median": q(lat, 50), "final_latency_p95": q(lat, 95),
            "first_text_median": q(first, 50), "first_text_p95": q(first, 95),
            "languages": sorted({e.get("language", "ja") for _, e in finals})}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", type=Path)
    ap.add_argument("--options", action="append", default=[],
                    help="engine options; repeat to compare ('base' = the defaults, for shells that drop \"\")")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--config", default="configs/asr_diarization.json")
    ap.add_argument("--no-partials", action="store_true", help="finals only (what the bench's live tab did)")
    a = ap.parse_args()
    for opts in [("" if o == "base" else o) for o in (a.options or [""])]:
        print(json.dumps(run(a.wav, opts, a.speed, a.config, not a.no_partials), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
