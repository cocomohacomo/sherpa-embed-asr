#!/usr/bin/env python3
"""Long-meeting Vox vs JA calibration: DER, RTF, identified, misname.

Reuses ``.cache/eval/ja_meet_long_hard`` and the recommended-enroll store.
Calibration is a linear LLR map, so RTF must stay within the Vox run.

    python scripts/eval_calib_meeting.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OED_ROOT = REPO.parent / "onnx-embed-diarization"
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if OED_ROOT.is_dir() and str(OED_ROOT) not in sys.path:
    sys.path.insert(0, str(OED_ROOT))
sys.path.insert(0, str(REPO / "python"))

import eval_enroll_reco_long as er  # noqa: E402

VOX_CAL = (
    OED_ROOT / "configs" / "calibration" / "sherpa-campp-zh-host-default.json"
)
JA_CAL = REPO / "configs" / "calibration" / "sherpa-campp-zh-host-ja.json"
OUT = REPO / ".cache" / "eval_gate" / "ja_ece" / "meeting_calib.json"


def run_calibrated(cal: Path, wav: Path, profiles: str) -> dict[str, Any]:
    """One enrolled long-meeting pass with an explicit calibration JSON."""
    rec = er.run_file("oed", profiles, wav, calibration=cal)
    rec["calibration_name"] = cal.name
    rec["identified_frac_turns"] = (
        rec["n_identified"] / rec["n_hyp"] if rec.get("n_hyp") else None
    )
    return rec


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    split_path = er.OUT_MEET / "split.json"
    wav = er.OUT_MEET / "meet_long.wav"
    if not split_path.is_file() or not wav.is_file():
        print("building long meeting + enroll split…", flush=True)
        er.build_split(seed=17)
    enroll_pcm = {
        k: v for k, v in np.load(er.OUT_MEET / "enroll_pcm.npz").items()
    }
    if not er.STORE.is_file():
        print("recommended enroll…", flush=True)
        os.environ["OED_CALIBRATION"] = str(
            JA_CAL if JA_CAL.is_file() else VOX_CAL
        )
        er.enroll_recommended(enroll_pcm)
    rows: dict[str, Any] = {"meeting": str(wav), "store": str(er.STORE)}
    for name, cal in (("vox", VOX_CAL), ("ja", JA_CAL)):
        if not cal.is_file():
            print(f"skip {name}: missing {cal}", flush=True)
            continue
        print(f"enrolled meeting with {name}…", flush=True)
        rec = run_calibrated(cal, wav, str(er.STORE))
        rows[name] = rec
        print(
            f"  {name} DER={rec['fair_der_final']:.4f} "
            f"RTF={rec['rtf']:.4f} "
            f"id={rec['n_identified']}/{rec['n_hyp']}",
            flush=True,
        )
    if "vox" in rows and "ja" in rows:
        rows["delta"] = {
            "der": rows["ja"]["fair_der_final"] - rows["vox"]["fair_der_final"],
            "rtf": rows["ja"]["rtf"] - rows["vox"]["rtf"],
            "identified_turns": (
                rows["ja"]["n_identified"] - rows["vox"]["n_identified"]
            ),
        }
        rows["gates"] = {
            "rtf_ok": (
                rows["ja"]["rtf"] < 0.2
                and rows["ja"]["rtf"] <= rows["vox"]["rtf"] + 0.01
            ),
            "der_not_worse": (
                rows["ja"]["fair_der_final"]
                <= rows["vox"]["fair_der_final"] + 0.02
            ),
        }
    OUT.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
