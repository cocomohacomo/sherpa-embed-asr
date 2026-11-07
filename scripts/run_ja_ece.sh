#!/usr/bin/env bash
# JVS layout → JA beta fit → JVNV ECE → long-meeting DER/RTF.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
python scripts/prepare_jvs_spk.py
python scripts/fit_ja_calibration.py
python scripts/eval_jvnv_ece.py
python scripts/eval_calib_meeting.py
