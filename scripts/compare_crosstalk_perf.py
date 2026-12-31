#!/usr/bin/env python3
"""Paired baseline/candidate benchmark for CrosstalkCanceller."""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path


def run(binary: Path, mode: str, channels: int) -> dict:
    proc = subprocess.run(
        [str(binary), mode, str(channels)],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        result = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid output from {binary}: {proc.stdout!r}") from exc
    if result.get("mode") != mode or result.get("channels") != channels:
        raise RuntimeError(f"wrong scenario returned by {binary}: {result}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("crosstalk_perf.json"))
    args = parser.parse_args()
    if args.repeats < 1 or args.repeats > 15:
        parser.error("--repeats must be in 1..15")
    for binary in (args.baseline, args.candidate):
        if not binary.is_file():
            parser.error(f"benchmark binary not found: {binary}")

    scenarios = [("one_active", c) for c in (2, 4, 8, 16, 32, 64)]
    scenarios += [("all_active", c) for c in (2, 4, 8, 16, 32, 64)]
    rows = []
    failures = []
    for mode, channels in scenarios:
        before, after = [], []
        # Alternate order to reduce systematic thermal / frequency bias.
        for repeat in range(args.repeats):
            pair = ((args.baseline, before), (args.candidate, after))
            if repeat % 2:
                pair = tuple(reversed(pair))
            results = []
            for binary, samples in pair:
                result = run(binary, mode, channels)
                samples.append(result["elapsed_ms"])
                results.append(result)
            b, c = (results if pair[0][0] == args.baseline else results[::-1])
            same = (b["output_samples"] == c["output_samples"] and b["hash"] == c["hash"])
            if not same:
                failures.append({"mode": mode, "channels": channels, "repeat": repeat + 1,
                                 "baseline": b, "candidate": c})
        b_med, c_med = statistics.median(before), statistics.median(after)
        rows.append({
            "mode": mode,
            "channels": channels,
            "baseline_ms": round(b_med, 3),
            "candidate_ms": round(c_med, 3),
            "speedup": round(b_med / c_med, 3) if c_med > 0 else None,
            "repeats": args.repeats,
            "bit_exact": not any(x["mode"] == mode and x["channels"] == channels for x in failures),
        })
        print(f"{mode:10s} C={channels:2d} baseline={b_med:9.3f} ms "
              f"candidate={c_med:9.3f} ms speedup={b_med / c_med:6.3f}x "
              f"bit_exact={rows[-1]['bit_exact']}", flush=True)

    report = {
        "benchmark": "CrosstalkCanceller quiet-target subtraction bypass",
        "repeats": args.repeats,
        "scenarios": rows,
        "mismatches": failures,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
