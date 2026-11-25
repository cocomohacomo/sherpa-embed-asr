#!/usr/bin/env python3
"""Audio directory -> train / valid manifests (jsonl {path, dur}) for train.py.

Any Japanese speech works (no transcripts or speaker labels are used); many
different speakers matter more than hours. The split is by file-name hash,
or by the parent directory with ``--group-by-dir`` (keeps one speaker /
programme on one side when the layout is <speaker or show>/<file>).

    python scripts/distill/make_manifest.py /data/reazonspeech --out data/ --valid-share 0.01
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

EXT = {".wav", ".flac", ".ogg", ".mp3"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-sec", type=float, default=2.0)
    ap.add_argument("--max-sec", type=float, default=30.0)
    ap.add_argument("--valid-share", type=float, default=0.01)
    ap.add_argument("--group-by-dir", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many files (smoke tests)")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    from sherpa_embed_asr.audio_io import decode_audio

    a.out.mkdir(parents=True, exist_ok=True)
    n = {"train": 0, "valid": 0, "skipped": 0}
    hours = 0.0
    with open(a.out / "train.jsonl", "w", encoding="utf-8") as tr, open(a.out / "valid.jsonl", "w", encoding="utf-8") as va:
        for root in a.roots:
            for p in sorted(root.rglob("*")):
                if p.suffix.lower() not in EXT:
                    continue
                try:
                    if p.suffix.lower() == ".wav":  # the header is enough
                        import wave

                        with wave.open(str(p)) as w:
                            dur = w.getnframes() / w.getframerate()
                    else:
                        x, sr, _fmt = decode_audio(p)
                        dur = len(x) / sr
                except Exception:  # unreadable / unsupported container
                    n["skipped"] += 1
                    continue
                if not a.min_sec <= dur <= a.max_sec:
                    n["skipped"] += 1
                    continue
                key = str(p.parent if a.group_by_dir else p.relative_to(root))
                h = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
                side = "valid" if h < a.valid_share else "train"
                (va if side == "valid" else tr).write(json.dumps({"path": str(p.resolve()), "dur": round(dur, 3)},
                                                                  ensure_ascii=False) + "\n")
                n[side] += 1
                hours += dur / 3600
                if a.limit and n["train"] + n["valid"] >= a.limit:
                    break
    print(f"train {n['train']}, valid {n['valid']}, skipped {n['skipped']}, {hours:.1f} h -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
