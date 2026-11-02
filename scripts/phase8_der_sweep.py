#!/usr/bin/env python3
"""Phase 8: small DER hyperparameter sweep on local suite dialogue01.

Does NOT copy CC BY-NC suite WAV into the repo. Requires
WHISPER_DIARIZATION_SUITE_ROOT (default D:/DX/whisper-suite).

Usage:
  C:/py311/python.exe scripts/phase8_der_sweep.py --root .
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def _run_one(
    py: str,
    root: Path,
    wav: Path,
    ref: Path,
    out_json: Path,
    similarity: float,
    sticky: float,
    gap: float,
    soft_cap: int,
) -> dict:
    cmd = [
        py,
        "-m",
        "sherpa_embed_asr.der_eval",
        "--wav",
        str(wav),
        "--reference-json",
        str(ref),
        "--root",
        str(root),
        "--provider",
        "cpu",
        "--config",
        "configs/asr_diarization.json",
        "--regions",
        "--similarity",
        str(similarity),
        "--sticky",
        str(sticky),
        "--gap-sec",
        str(gap),
        "--soft-cap",
        str(soft_cap),
        "--json-out",
        str(out_json),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"der_eval failed ({proc.returncode}): {proc.stderr[-2000:]}"
        )
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--python",
        default=os.environ.get("PYTHON", sys.executable),
    )
    parser.add_argument(
        "--suite-root",
        type=Path,
        default=Path(
            os.environ.get(
                "WHISPER_DIARIZATION_SUITE_ROOT",
                "D:/DX/whisper-suite",
            )
        ),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    suite = args.suite_root
    wav = suite / "samples" / "multispk" / "dialogue01_180s.wav"
    ref = suite / "samples" / "multispk" / "reference.json"
    if not wav.is_file() or not ref.is_file():
        print(f"Missing suite samples under {suite}", file=sys.stderr)
        return 2

    out_dir = root / "benchmark_out" / "phase8_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Default candidate first, then a few neighbors.
    grid = [
        (0.35, 0.20, 2.5, 12),
        (0.30, 0.15, 2.5, 12),
        (0.25, 0.15, 3.0, 8),
        (0.40, 0.25, 2.0, 12),
        (0.55, 0.20, 2.5, 12),  # old-ish threshold + sticky fix only
    ]
    rows: list[dict] = []
    for sim, sticky, gap, cap in grid:
        tag = f"sim{sim}_st{sticky}_g{gap}_cap{cap}".replace(".", "p")
        out_json = out_dir / f"dialogue01_{tag}.json"
        print(f"=== {tag} ===", flush=True)
        data = _run_one(
            args.python,
            root,
            wav,
            ref,
            out_json,
            sim,
            sticky,
            gap,
            cap,
        )
        score = data.get("score", {})
        timing = data.get("timing") or {}
        row = {
            "tag": tag,
            "similarity": sim,
            "sticky": sticky,
            "gap": gap,
            "soft_cap": cap,
            "der": score.get("der"),
            "hyp_speakers": score.get("hypothesis_speakers"),
            "ref_speakers": score.get("reference_speakers"),
            "rtf_combined": timing.get("rtf_combined"),
            "passes_combined_rtf_lt_1": timing.get(
                "passes_combined_rtf_lt_1"
            ),
            "json": str(out_json),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    summary = out_dir / "sweep_summary.json"
    summary.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
