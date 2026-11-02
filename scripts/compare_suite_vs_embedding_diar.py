#!/usr/bin/env python3
"""Compare suite batch diarization vs product embedding clusterer.

Uses local suite samples (CC BY-NC — do not copy into git). Writes a
comparison table JSON under ``benchmark_out/`` (gitignored).

Example::

    set WHISPER_DIARIZATION_SUITE_ROOT=D:\\DX\\whisper-suite
    C:\\py311\\python.exe scripts\\compare_suite_vs_embedding_diar.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _run_der_eval(
    root: Path,
    wav: Path,
    ref: Path,
    json_out: Path,
    *,
    backend: str,
    suite_slice: float = 0.0,
    config: str = "configs/asr_diarization.json",
) -> dict[str, Any]:
    """Invoke ``python -m sherpa_embed_asr.der_eval`` and load JSON."""
    py = Path(os.environ.get("PYTHON", r"C:\py311\python.exe"))
    cmd = [
        str(py),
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
        config,
        "--regions",
        "--backend",
        backend,
        "--json-out",
        str(json_out),
    ]
    if backend == "suite":
        cmd.extend(["--suite-slice-seconds", str(suite_slice)])
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "python") + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    print("RUN:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    wall = time.perf_counter() - t0
    json_out.parent.mkdir(parents=True, exist_ok=True)
    (json_out.with_suffix(".stderr.txt")).write_text(
        proc.stderr or "", encoding="utf-8"
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"der_eval failed ({proc.returncode}): {proc.stderr[-2000:]}"
        )
    data = json.loads(json_out.read_text(encoding="utf-8"))
    data["_compare_proc_wall_sec"] = wall
    return data


def _row(label: str, data: dict[str, Any]) -> dict[str, Any]:
    timing = data.get("timing") or {}
    score = data.get("score") or {}
    return {
        "label": label,
        "backend": data.get("backend") or data.get("mode"),
        "der": round(float(score.get("der", 0.0)), 4),
        "hyp_speakers": score.get("hypothesis_speakers"),
        "ref_speakers": score.get("reference_speakers"),
        "n_hyp_turns": data.get("n_hyp_turns"),
        "diarization_wall_sec": round(
            float(timing.get("diarization_wall_sec") or 0.0), 3
        ),
        "pipeline_wall_sec": round(
            float(timing.get("pipeline_wall_sec") or 0.0), 3
        ),
        "rtf_asr": (
            round(float(timing["rtf"]), 4)
            if timing.get("rtf") is not None and label.startswith("embedding")
            else None
        ),
        "rtf_combined": (
            round(float(timing["rtf_combined"]), 4)
            if timing.get("rtf_combined") is not None
            else None
        ),
        "rtf_e2e_file": (
            round(float(timing["rtf_e2e_file"]), 4)
            if timing.get("rtf_e2e_file") is not None
            else None
        ),
        "passes_combined_rtf_lt_1": timing.get(
            "passes_combined_rtf_lt_1"
        ),
        "embedding_loaded": data.get("embedding_loaded"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--suite-root",
        type=Path,
        default=Path(
            os.environ.get(
                "WHISPER_DIARIZATION_SUITE_ROOT",
                r"D:\DX\whisper-suite",
            )
        ),
    )
    parser.add_argument(
        "--dialogue",
        default="dialogue01_180s.wav",
        help="Filename under samples/multispk/",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Comparison JSON path (default benchmark_out/…)",
    )
    args = parser.parse_args(argv)

    root = _repo_root()
    suite = args.suite_root
    wav = suite / "samples" / "multispk" / args.dialogue
    ref = suite / "samples" / "multispk" / "reference.json"
    if not wav.is_file() or not ref.is_file():
        print(
            f"Missing suite samples under {suite} "
            "(CC BY-NC local only)",
            file=sys.stderr,
        )
        return 2

    out_dir = root / "benchmark_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}

    suite_full = _run_der_eval(
        root,
        wav,
        ref,
        out_dir / "cmp_suite_diar_full.json",
        backend="suite",
        suite_slice=0.0,
    )
    rows.append(_row("suite_diar_full", suite_full))
    details["suite_diar_full"] = suite_full

    suite_30 = _run_der_eval(
        root,
        wav,
        ref,
        out_dir / "cmp_suite_diar_slice30.json",
        backend="suite",
        suite_slice=30.0,
    )
    rows.append(_row("suite_diar_slice30", suite_30))
    details["suite_diar_slice30"] = suite_30

    emb = _run_der_eval(
        root,
        wav,
        ref,
        out_dir / "cmp_embedding_phase8.json",
        backend="embedding",
    )
    rows.append(_row("embedding_phase8_e2e", emb))
    details["embedding_phase8_e2e"] = emb

    # Diarization-only contribution from embedding E2E timing.
    emb_timing = emb.get("timing") or {}
    diar_only = float(emb_timing.get("diarization_wall_sec") or 0.0)
    audio_sec = float(emb_timing.get("audio_duration_sec") or 180.0)
    rows.append(
        {
            "label": "embedding_diar_contrib",
            "backend": "embedding_contrib",
            "der": rows[-1]["der"],
            "hyp_speakers": rows[-1]["hyp_speakers"],
            "ref_speakers": rows[-1]["ref_speakers"],
            "n_hyp_turns": rows[-1]["n_hyp_turns"],
            "diarization_wall_sec": round(diar_only, 3),
            "pipeline_wall_sec": None,
            "rtf_asr": None,
            "rtf_combined": (
                round(diar_only / audio_sec, 4) if audio_sec > 0 else None
            ),
            "rtf_e2e_file": None,
            "passes_combined_rtf_lt_1": (
                (diar_only / audio_sec) < 1.0 if audio_sec > 0 else None
            ),
            "embedding_loaded": emb.get("embedding_loaded"),
            "note": "diarization_wall only (ASR excluded)",
        }
    )

    report = {
        "meta": {
            "wav": str(wav),
            "reference": str(ref),
            "suite_root": str(suite),
            "note": (
                "DER=suite frame DER (collarなし・同時発話込み). "
                "suite WAV is local CC BY-NC — not shipped."
            ),
            "adoption_hint": (
                "suite diar-only is faster+lower DER on dialogue01; "
                "prefer optional call integration for batch/file, "
                "keep embedding for live default (no suite model dep)."
            ),
        },
        "table": rows,
        "details_keys": list(details.keys()),
    }
    out_path = args.out or (
        out_dir / "compare_suite_vs_embedding_diar.json"
    )
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print()
    print(
        f"{'label':<28} {'DER':>6} {'spk':>5} "
        f"{'diar_s':>8} {'rtf_c':>8} {'pipe_s':>8}"
    )
    for row in rows:
        print(
            f"{row['label']:<28} {row['der']:6.3f} "
            f"{str(row.get('hyp_speakers')):>5} "
            f"{(row.get('diarization_wall_sec') or 0):8.2f} "
            f"{(row.get('rtf_combined') or 0):8.4f} "
            f"{(row.get('pipeline_wall_sec') or 0):8.2f}"
        )
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
