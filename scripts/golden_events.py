#!/usr/bin/env python3
"""Golden event gate for behaviour-preserving refactors (docs/REFACTOR_PLAN.md).

Runs ``asr_events_jsonl`` on fixed inputs × option sets and records the event
lines (they carry no wall-clock fields), then compares a later build with
the record byte for byte. Any difference fails the gate.

    python scripts/golden_events.py record .cache/golden/base   # before
    python scripts/golden_events.py compare .cache/golden/base  # after

Cases use the JVNV meeting set (``.cache/eval/ja_meet_gate``) when it exists,
else only the repository fixtures (CI). ``--bin`` picks another build.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import difflib
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python" / "tests"))
from sherpa_embed_asr.install_root import asr_model_dir  # noqa: E402
MEET = REPO / ".cache" / "eval" / "ja_meet_gate"
DER = "config=configs/asr_diarization_der.json;emit_partials=0"


def cases() -> list[tuple[str, Path, bool, str]]:
    out = []
    fx = REPO / "testdata" / "fixtures"
    zip_wav = asr_model_dir(REPO) / "test_wavs/1.wav"
    out += [
        ("fx_meeting_diar", fx / "ja_meeting_synth_16k.wav", True, DER),
        ("fx_multi_diar_llm", fx / "multi_spk_synth_16k.wav", True, DER + ";llm_context=1"),
        ("fx_meeting_sync", fx / "ja_meeting_synth_16k.wav", True, DER + ";parallel_workers=1"),
        ("zip_partials_sync", zip_wav, False, "emit_partials=1;partial_clock=stream;parallel_workers=1"),
    ]
    if MEET.is_dir():
        out += [
            ("m00_diar", MEET / "meet00.wav", True, DER),
            ("m05_diar", MEET / "meet05.wav", True, DER),
            ("m03_diar_llm", MEET / "meet03.wav", True, DER + ";llm_context=1"),
            ("m01_diar_piece", MEET / "meet01.wav", True, DER + ";asr_unit=piece"),
            ("m02_nodiar", MEET / "meet02.wav", False, "emit_partials=0;parallel_workers=3"),
            ("m04_nodiar_llm", MEET / "meet04.wav", False, "emit_partials=0;llm_context=1"),
            ("m00_sync", MEET / "meet00.wav", True, DER + ";parallel_workers=1"),
        ]
    return out


def run_case(binary: Path, wav: Path, diar: bool, options: str) -> str:
    from native_build import subprocess_env

    # 正文化 and the context correction (on by default) run after the finals on
    # their own thread; the gate pins the ASR / diarization event stream
    cmd = [str(binary), str(wav), "--options", (options + ";seibunka=0;correction_suggest=0").lstrip(";")]
    if diar:
        cmd.insert(2, "--diarization")
    res = subprocess.run(cmd, cwd=REPO, env=subprocess_env(), capture_output=True, text=True,
                         encoding="utf-8", timeout=1800)
    if res.returncode != 0:
        raise SystemExit(f"{wav.name}: exit {res.returncode}\n{res.stderr[-2000:]}")
    # llm_context (schema /2) carries the final's wall-clock time: not part of the gate
    return re.sub(r'\\*"t[01]_unix\\*":[-0-9.e+]+,?', "", res.stdout)


def main() -> int:
    from native_build import binary as find_binary

    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("record", "compare"))
    ap.add_argument("dir", type=Path)
    ap.add_argument("--bin", type=Path, default=None)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    binary = a.bin or find_binary("asr_events_jsonl")
    if binary is None:
        raise SystemExit("asr_events_jsonl not built")
    a.dir.mkdir(parents=True, exist_ok=True)
    todo = cases()
    with cf.ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        outs = list(ex.map(lambda c: run_case(binary, c[1], c[2], c[3]), todo))
    failed = 0
    for (name, *_), text in zip(todo, outs):
        path = a.dir / f"{name}.jsonl"
        if a.mode == "record":
            path.write_text(text, encoding="utf-8")
            print(f"recorded {name}: {text.count(chr(10))} events")
            continue
        if not path.exists():
            print(f"MISSING  {name} (no record)")
            failed += 1
            continue
        want = path.read_text(encoding="utf-8")
        if want == text:
            print(f"SAME     {name}")
        else:
            failed += 1
            diff = list(difflib.unified_diff(want.splitlines(), text.splitlines(), "record", "now", lineterm="", n=0))
            print(f"DIFF     {name}: {sum(1 for d in diff if d.startswith('-') and not d.startswith('---'))} lines")
            print("\n".join(diff[:12]))
    if a.mode == "compare":
        print("golden: PASS" if failed == 0 else f"golden: FAIL ({failed} cases)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
