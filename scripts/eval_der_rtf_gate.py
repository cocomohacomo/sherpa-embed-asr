#!/usr/bin/env python3
"""Phase 20 gate: DER < 0.2 and e2e RTF < 0.2 on one or more WAV+RTTM pairs.

DER gate uses ``score_fair_final`` (speech-trimmed reference + 0.25 s collar,
after flush relabel) — same fair metric as onnx-embed-diarization der-refactor.
RTF gate uses ``rtf_e2e_file`` (pipeline wall / file duration).

    python scripts/eval_der_rtf_gate.py \\
        --wav meet00.wav --rttm meet00.rttm \\
        --config configs/asr_diarization_der.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _rttm_speaker_count(rttm: Path) -> int:
    """Unique SPEAKER ids in an RTTM (0 if unreadable)."""
    spks = set()
    for line in rttm.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[0] == "SPEAKER":
            spks.add(parts[7])
    return len(spks)


def _one(wav: Path, rttm: Path, args: argparse.Namespace) -> dict:
    out_json = args.out_dir / f"{wav.stem}.json"
    cmd = [
        sys.executable,
        "-m",
        "sherpa_embed_asr.eval",
        "der",
        "--root",
        str(REPO),
        "--config",
        args.config,
        "--provider",
        args.provider,
        "--wav",
        str(wav),
        "--rttm",
        str(rttm),
        "--combined-rtf-gate",
        str(args.rtf_gate),
        "--json-out",
        str(out_json),
        "--parallel-workers",
        str(args.parallel_workers),
    ]
    if args.expected_from_rttm:
        n = _rttm_speaker_count(rttm)
        if n > 0:
            cmd.extend(["--set", f"diarization_expected_speakers={n}"])
    # the checkout's package (as phase9_ja_meeting_der.py): no install needed
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "python") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(cmd, cwd=str(REPO), env=env, check=False)
    data = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
    fair = data.get("score_fair_final") or data.get("score_fair") or {}
    collar = data.get("score_final_collar") or data.get("score_final") or {}
    score = fair or collar
    der = float(score.get("der", float("nan")))
    timing = data.get("timing") or {}
    rtf = timing.get("rtf_e2e_file")
    if rtf is None:
        rtf = timing.get("rtf_combined")
    rtf_f = float(rtf) if rtf is not None else float("nan")
    return {
        "wav": str(wav),
        "der": der,
        "der_collar": float((collar or {}).get("der", float("nan"))),
        "rtf": rtf_f,
        "der_pass": der < args.der_gate,
        "rtf_pass": rtf_f < args.rtf_gate,
        "eval_rc": proc.returncode,
        "json": str(out_json),
        "hypothesis_speakers": score.get("hypothesis_speakers"),
        "reference_speakers": score.get("reference_speakers"),
        "metric": "score_fair_final" if fair else "score_final_collar",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wav", action="append", required=True)
    ap.add_argument("--rttm", action="append", required=True)
    ap.add_argument("--config", default="configs/asr_diarization_der.json")
    ap.add_argument("--provider", default="cpu")
    ap.add_argument("--der-gate", type=float, default=0.2)
    ap.add_argument("--rtf-gate", type=float, default=0.2)
    ap.add_argument("--parallel-workers", type=int, default=3)
    ap.add_argument(
        "--expected-from-rttm",
        action="store_true",
        help="Set diarization.expected_speakers from unique RTTM labels (file eval)",
    )
    ap.add_argument("--out-dir", default=str(REPO / ".cache" / "eval_gate"))
    args = ap.parse_args()
    if len(args.wav) != len(args.rttm):
        print("error: --wav and --rttm counts must match", file=sys.stderr)
        return 2
    args.out_dir = Path(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for w, r in zip(args.wav, args.rttm):
        row = _one(Path(w), Path(r), args)
        rows.append(row)
        print(
            f"{Path(w).name}: fairDER={row['der']:.4f} "
            f"(collar={row['der_collar']:.4f}) "
            f"({'pass' if row['der_pass'] else 'FAIL'}) "
            f"RTF={row['rtf']:.4f} "
            f"({'pass' if row['rtf_pass'] else 'FAIL'}) "
            f"spk={row['hypothesis_speakers']}/{row['reference_speakers']}"
        )
    summary = {
        "der_gate": args.der_gate,
        "rtf_gate": args.rtf_gate,
        "config": args.config,
        "rows": rows,
        "pass": all(r["der_pass"] and r["rtf_pass"] for r in rows),
        "mean_der": sum(r["der"] for r in rows) / max(len(rows), 1),
        "mean_rtf": sum(r["rtf"] for r in rows) / max(len(rows), 1),
    }
    (args.out_dir / "gate_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: summary[k] for k in ("pass", "mean_der", "mean_rtf")},
            indent=2,
        )
    )
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
