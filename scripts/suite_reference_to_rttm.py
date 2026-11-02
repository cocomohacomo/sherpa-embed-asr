#!/usr/bin/env python3
"""Convert suite ``reference.json`` turns → RTTM (local eval only).

Does **not** copy or commit CC BY-NC suite ``samples/``. Point at a local
checkout::

  set WHISPER_DIARIZATION_SUITE_ROOT=D:\\DX\\whisper-suite
  C:\\py311\\python.exe scripts/suite_reference_to_rttm.py ^
    --reference %WHISPER_DIARIZATION_SUITE_ROOT%\\samples\\multispk\\reference.json ^
    --out benchmark_out\\suite_dialogue01.rttm

Then run ``python -m sherpa_embed_asr.der_eval --wav … --rttm …``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running without install when repo root is cwd.
_ROOT = Path(__file__).resolve().parents[1]
_PY = _ROOT / "python"
if str(_PY) not in sys.path:
    sys.path.insert(0, str(_PY))

from sherpa_embed_asr.der import turns_to_rttm  # noqa: E402
from sherpa_embed_asr.der_eval import parse_reference_json  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--file-id", default="suite_ref")
    parser.add_argument(
        "--max-end",
        type=float,
        default=None,
        help="Clip turns to this end time (e.g. 180 for dialogue01_180s)",
    )
    args = parser.parse_args(argv)

    turns = parse_reference_json(args.reference)
    if args.max_end is not None:
        clipped = []
        for t0, t1, spk in turns:
            if t0 >= args.max_end:
                continue
            clipped.append((t0, min(t1, args.max_end), spk))
        turns = clipped

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        turns_to_rttm(turns, file_id=args.file_id),
        encoding="utf-8",
    )
    meta = {
        "reference": str(args.reference),
        "out": str(args.out),
        "n_turns": len(turns),
        "max_end": args.max_end,
        "license_note": (
            "If source is IngCrowd / suite samples/, license is CC BY-NC — "
            "do not commit WAV or derived RTTM into redistributable trees."
        ),
    }
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
