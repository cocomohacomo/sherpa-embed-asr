"""Text doubled across decoding boundaries (``eval boundaries``).

Every boundary between consecutive decoded pieces of ReazonSpeech sessions
(``corpus fetch`` cache) is classified:

* ``change``: speaker change inside one VAD segment (diarization split);
* ``commit``: the job ended at an early / turn commit (speech goes on);
* ``vad``: the job ended at a VAD segment end.

A boundary is ``doubled`` when the last 4 characters on the left and the
first 4 on the right share a run of 2 or more (both sides wrote the word at
the cut, docs/DIAR_CHANGE_SPLIT.md), ``empty_side`` when one side has no
text. Also counted: zero-text pieces (single- / multi-piece jobs), speaker
ids issued and those that carry no text, live or after the final relabel
(phantom speakers).

Usage::

  python -m sherpa_embed_asr.eval boundaries [--cache .cache/reazon_test] [--snr 10] [--set KEY=VALUE]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

from ..cer import normalize_for_cer
from ..eval_common import add_config_args, load_harness_config, write_json
from ..meeting_eval import apply_relabel
from ._run import stream

DEFAULT_CONFIG = Path("configs/asr_diarization.json")
DEFAULT_CACHE = Path(".cache/reazon_test")


def doubled(left: str, right: str, n: int = 4, run: int = 2) -> bool:
    """The tail of ``left`` and the head of ``right`` share >= ``run`` chars."""
    a, b = normalize_for_cer(left)[-n:], normalize_for_cer(right)[:n]
    best = 0
    for i in range(len(a)):
        for j in range(len(b)):
            k = 0
            while i + k < len(a) and j + k < len(b) and a[i + k] == b[j + k]:
                k += 1
            best = max(best, k)
    return best >= run


def classify(sequence: list[tuple[str, str]], stats: dict, examples: dict, keep: int = 4) -> None:
    """``sequence`` = [(kind of the boundary after this piece, text)]."""
    for (kind, left), (_, right) in zip(sequence, sequence[1:]):
        stats[kind]["boundaries"] += 1
        if not left.strip() or not right.strip():
            stats[kind]["empty_side"] += 1
        elif doubled(left, right):
            stats[kind]["doubled"] += 1
            if len(examples[kind]) < keep:
                examples[kind].append([left[-12:], right[:12]])


def run_session(audio: Any, cfg: Any, stats: dict, examples: dict, pieces: Counter) -> None:
    seq: list[tuple[str, str]] = []
    finals: list[dict] = []

    def on_job(job: Any) -> None:
        multi = len(job.pieces) > 1
        end_kind = "commit" if job.cut_end else "vad"
        for k, p in enumerate(job.pieces):
            text = p.text or ""
            seq.append(("change" if k < len(job.pieces) - 1 else end_kind, text))
            if not text.strip():
                pieces["zero_text_multi" if multi else "zero_text_single"] += 1
            pieces["pieces"] += 1

    relabel: list[dict] = []

    def on_event(ev: dict) -> None:
        if ev["type"] == "final":
            finals.append(ev)
        elif ev["type"] == "speaker_relabel":
            relabel[:] = ev["segments"]  # the last (final) one is authoritative

    issued = stream(cfg, audio, on_event=on_event, on_job=on_job)
    classify(seq, stats, examples)
    pieces["speakers_labeled"] += len(issued)
    voiced = {f.get("spk_id") for f in finals}
    voiced |= {apply_relabel(f["speech_t0"], f["speech_t1"], f.get("spk_id"), relabel) for f in finals}
    pieces["speakers_without_text"] += len(set(issued) - voiced)


def main(argv: Optional[list[str]] = None) -> int:
    from ..corpus_eval import build_sessions

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=None, help=f"corpus cache (default <root>/{DEFAULT_CACHE})")
    ap.add_argument("--snr", default="none", help="noise SNR in dB, or none")
    ap.add_argument("--per-session", type=int, default=40)
    ap.add_argument("--sessions", type=int, default=0, help="use only the first N sessions (0 = all)")
    add_config_args(ap)
    ap.set_defaults(config=DEFAULT_CONFIG)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)
    cache = args.cache or args.root / DEFAULT_CACHE
    if not (cache / "manifest.jsonl").is_file():
        ap.error(f"no corpus at {cache} (python -m sherpa_embed_asr.eval corpus fetch --cache {cache})")
    snr = None if str(args.snr).lower() in ("none", "off", "") else float(args.snr)
    try:
        cfg = load_harness_config(
            args.config, args.root, provider=args.provider, overrides=args.overrides,
            emit_partials=False, parallel_workers=1, num_threads_asr=1,
        )
    except (FileNotFoundError, ValueError) as exc:
        ap.error(str(exc))
    sessions = build_sessions(cache, per_session=args.per_session, snr_db=snr, seed=0)
    if args.sessions > 0:
        sessions = sessions[: args.sessions]
    stats: dict = defaultdict(Counter)
    examples: dict = defaultdict(list)
    pieces: Counter = Counter()
    for s in sessions:
        run_session(s.audio, cfg, stats, examples, pieces)
    out = {
        "sessions": len(sessions),
        "boundaries": {k: dict(v) for k, v in sorted(stats.items())},
        "pieces": dict(pieces),
        "examples": dict(examples),
    }
    print(json.dumps(out, ensure_ascii=False))
    write_json(args.json_out, {"set": args.overrides, "snr": args.snr, **out})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
