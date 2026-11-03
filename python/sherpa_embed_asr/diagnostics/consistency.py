"""Label / content consistency on a meeting set (``eval consistency``).

Per meeting (``meetNN.wav`` + ``meetNN.json`` turns, from
``scripts/make_ja_meeting_jvnv.py``), every character of every final is
placed in the reference turn its time stamp falls in:

* ``mixed_char_rate``: characters of finals that span two or more reference
  speakers, minority part (one label cannot be right for all of its text);
* ``label_wrong_char_rate`` (live / after the final relabel): characters
  whose final's label, mapped to the reference speaker it most often covers
  in that file, differs from the turn they lie in;
* ``zero_text_pieces``: decoded speaker pieces with no text (no events);
  ``speakers``: speaker ids issued, ``speakers_without_text``: issued ids
  that carry no text, live or after the final relabel (phantom speakers; a
  speaker only text-less pieces created is retracted).

Usage::

  python -m sherpa_embed_asr.eval consistency [--dir .cache/eval/ja_meet] [--set KEY=VALUE]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

from ..audio_io import read_wav_mono
from ..eval_common import add_config_args, data_dir, load_harness_config, write_json
from ..meeting_eval import apply_relabel
from ._run import stream

DEFAULT_CONFIG = Path("configs/asr_diarization.json")


def reference_speaker(turns: list[dict], t: float, tolerance: float = 0.5) -> Optional[str]:
    """Speaker of the turn containing ``t`` (else the nearest within ``tolerance`` s)."""
    best, gap = None, float("inf")
    for x in turns:
        if x["start"] <= t <= x["end"]:
            return x["spk"]
        g = min(abs(t - x["start"]), abs(t - x["end"]))
        if g < gap:
            best, gap = x["spk"], g
    return best if gap < tolerance else None


def score_file(turns: list[dict], finals: list[dict], relabel: list[dict]) -> Counter:
    """Counts for one file (see the module docstring)."""
    c: Counter = Counter()
    rows = []  # (live label, relabeled label, reference speaker per char)
    for f in finals:
        refs = [r for r in (reference_speaker(turns, ch["t"]) for ch in f.get("chars") or []) if r]
        if not refs:
            continue
        cnt = Counter(refs)
        c["finals"] += 1
        c["chars"] += len(refs)
        if len(cnt) > 1:
            c["mixed_finals"] += 1
            c["mixed_minority_chars"] += len(refs) - cnt.most_common(1)[0][1]
        live = f.get("spk_id")
        rel = apply_relabel(f["speech_t0"], f["speech_t1"], live, relabel) if relabel else live
        rows.append((live, rel, refs))
    for which, idx in (("live", 0), ("relabeled", 1)):
        votes: dict[Any, Counter] = defaultdict(Counter)
        for row in rows:
            votes[row[idx]].update(row[2])
        mapping = {h: v.most_common(1)[0][0] for h, v in votes.items()}
        c[f"label_wrong_chars_{which}"] += sum(1 for row in rows for r in row[2] if r != mapping[row[idx]])
    return c


def run_file(wav: Path, cfg: Any) -> Counter:
    turns = json.loads(wav.with_suffix(".json").read_text(encoding="utf-8"))
    finals: list[dict] = []
    relabel: list[dict] = []
    c: Counter = Counter()

    def on_event(ev: dict) -> None:
        if ev["type"] == "final":
            finals.append(ev)
        elif ev["type"] == "speaker_relabel":
            relabel[:] = ev["segments"]

    def on_job(job: Any) -> None:
        for p in job.pieces:
            c["pieces"] += 1
            if not (p.text or "").strip():
                c["zero_text_pieces"] += 1

    issued = stream(cfg, read_wav_mono(wav, cfg.sample_rate), on_event=on_event, on_job=on_job)
    c.update(score_file(turns, finals, relabel))
    voiced = {f.get("spk_id") for f in finals}
    voiced |= {apply_relabel(f["speech_t0"], f["speech_t1"], f.get("spk_id"), relabel) for f in finals}
    c["speakers"] += len(issued)
    c["speakers_without_text"] += len(set(issued) - voiced)
    return c


def summarize(total: Counter) -> dict[str, Any]:
    chars = max(1, total["chars"])
    out: dict[str, Any] = dict(total)
    out["mixed_char_rate"] = round(total["mixed_minority_chars"] / chars, 4)
    out["label_wrong_char_rate_live"] = round(total["label_wrong_chars_live"] / chars, 4)
    out["label_wrong_char_rate_relabeled"] = round(total["label_wrong_chars_relabeled"] / chars, 4)
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=None, help="meeting set (default <root>/.cache/eval/ja_meet)")
    add_config_args(ap)
    ap.set_defaults(config=DEFAULT_CONFIG)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)
    folder = args.dir or data_dir(args.root, "ja_meet")
    wavs = sorted(Path(folder).glob("*.wav"))
    if not wavs:
        print(f"no *.wav under {folder} (make them with scripts/make_ja_meeting_jvnv.py)", file=sys.stderr)
        return 2
    try:
        cfg = load_harness_config(
            args.config, args.root, provider=args.provider, overrides=args.overrides,
            emit_partials=False, parallel_workers=1,
        )
    except (FileNotFoundError, ValueError) as exc:
        ap.error(str(exc))
    total: Counter = Counter()
    per_file = {}
    for wav in wavs:
        c = run_file(wav, cfg)
        per_file[wav.stem] = summarize(c)
        total.update(c)
    out = summarize(total)
    print(json.dumps(out, ensure_ascii=False))
    write_json(args.json_out, {"set": args.overrides, "total": out, "files": per_file})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
