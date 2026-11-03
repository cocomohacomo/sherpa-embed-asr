#!/usr/bin/env python3
"""Moved: ``python -m sherpa_embed_asr.eval meeting`` (sherpa_embed_asr.meeting_eval).

Kept as a wrapper so existing commands keep working:

    python scripts/eval_ja_meeting.py --dir .cache/eval/ja_meet '{"turn_commit": true}'
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from sherpa_embed_asr.meeting_eval import apply_relabel, cp_errors, main, run_file  # noqa: E402,F401

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--root" not in argv:
        argv = ["--root", str(REPO), *argv]
    raise SystemExit(main(argv))
