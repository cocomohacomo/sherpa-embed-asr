"""``python -m whisper_diarization_suite.benchmark`` — Zipformer-backed UI."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure benchmark/ (zipformer_pipeline) and python/ are importable.
_BENCH_ROOT = Path(__file__).resolve().parents[2]
_REPO = _BENCH_ROOT.parent
for _p in (_BENCH_ROOT, _REPO / "python", _REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from asr_bench import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
