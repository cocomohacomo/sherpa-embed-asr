#!/usr/bin/env python3
"""Time and peak memory of the C++ engine on one recording, one fresh process per
run, the variants in turn (the options of scripts/eval_native_meeting.py).

    python scripts/distill/engine_cost.py --wav .cache/eval/dev/meet00.wav --variants "base=;k2=..." --repeat 5
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

RUN = """
import json, resource, sys, time
sys.path.insert(0, sys.argv[1])
from eval_native_meeting import run_one
t = time.time()
run_one((sys.argv[2], "x", sys.argv[3], "configs/asr_diarization.json", 0.0))
u = resource.getrusage(resource.RUSAGE_SELF)
print(json.dumps([time.time() - t, u.ru_utime + u.ru_stime, u.ru_maxrss / 1024]))
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav", type=Path, required=True)
    ap.add_argument("--variants", default="base=")
    ap.add_argument("--repeat", type=int, default=5)
    a = ap.parse_args()
    variants = [v.partition("=")[::2] for v in a.variants.split(";")]
    got: dict[str, list] = {n: [] for n, _ in variants}
    for _ in range(a.repeat):
        for n, o in variants:
            r = subprocess.run([sys.executable, "-c", RUN, str(Path(__file__).resolve().parents[1]), str(a.wav),
                                o.replace(",", ";")], capture_output=True, text=True, check=True)
            got[n].append(json.loads(r.stdout.splitlines()[-1]))
    for n, v in got.items():
        w, c, m = (statistics.median(x[i] for x in v) for i in range(3))
        print(f"{n:8} wall {w:.2f} s, CPU {c:.2f} s, peak {m:.0f} MB (median of {a.repeat})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
