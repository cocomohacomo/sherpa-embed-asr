#!/usr/bin/env python3
"""Phase 9: run embedding (+ optional suite) DER on JA meeting assets.

Default:
  - redistributable ``ja_meeting_synth_16k`` (embedding)
  - local suite ``dialogue01_180s`` embedding + suite backend
    (CC BY-NC — path from WHISPER_DIARIZATION_SUITE_ROOT only)

Writes summary JSON under ``benchmark_out/`` (gitignored).

Example::

    set WHISPER_DIARIZATION_SUITE_ROOT=D:\\DX\\whisper-suite
    set PYTHON=C:\\py311\\python.exe
    C:\\py311\\python.exe scripts\\phase9_ja_meeting_der.py --root .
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
    *,
    wav: Path,
    ref_json: Path | None,
    rttm: Path | None,
    json_out: Path,
    backend: str,
    suite_slice: float = 0.0,
    config: str = "configs/asr_diarization.json",
) -> dict[str, Any]:
    """Invoke der_eval and return parsed JSON."""
    py = Path(os.environ.get("PYTHON", r"C:\py311\python.exe"))
    cmd = [
        str(py),
        "-m",
        "sherpa_embed_asr.der_eval",
        "--wav",
        str(wav),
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
    if ref_json is not None:
        cmd.extend(["--reference-json", str(ref_json)])
    if rttm is not None:
        cmd.extend(["--rttm", str(rttm)])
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
            f"der_eval failed ({proc.returncode}): "
            f"{(proc.stderr or '')[-2000:]}"
        )
    data = json.loads(json_out.read_text(encoding="utf-8"))
    data["_phase9_proc_wall_sec"] = wall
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
        "n_ref_turns": data.get("n_ref_turns"),
        "embedding_loaded": data.get("embedding_loaded"),
        "rtf": timing.get("rtf"),
        "rtf_combined": timing.get("rtf_combined"),
        "rtf_e2e_file": timing.get("rtf_e2e_file"),
        "passes_combined_rtf_lt_1": timing.get(
            "passes_combined_rtf_lt_1"
        ),
        "json": data.get("wav"),
    }


def _gate_synth(row: dict[str, Any]) -> dict[str, Any]:
    """Wiring gates for redistributable synth (not absolute DER)."""
    der = float(row.get("der") or 1.0)
    hyp = int(row.get("hyp_speakers") or 0)
    ref = int(row.get("ref_speakers") or 0)
    rtf_ok = bool(row.get("passes_combined_rtf_lt_1"))
    # Allow mild overseg; reject collapse to 1 or wild explosion.
    spk_ok = ref > 0 and hyp >= 2 and hyp <= max(6, ref * 3)
    return {
        "rtf_combined_lt_1": rtf_ok,
        "speakers_plausible": spk_ok,
        "embedding_loaded": bool(row.get("embedding_loaded")),
        # Synth DER is diagnostic; soft warn if worse than random-ish.
        "der_soft_lt_0_85": der < 0.85,
        "pass": rtf_ok and spk_ok and bool(row.get("embedding_loaded")),
    }


def _gate_suite_local(row: dict[str, Any]) -> dict[str, Any]:
    """Phase8-carried gates for local dialogue01 (CC BY-NC path)."""
    der = float(row.get("der") or 1.0)
    hyp = int(row.get("hyp_speakers") or 99)
    rtf_ok = bool(row.get("passes_combined_rtf_lt_1"))
    return {
        "der_lt_0_50": der < 0.50,
        "hyp_speakers_le_6": hyp <= 6,
        "rtf_combined_lt_1": rtf_ok,
        "pass": der < 0.50 and hyp <= 6 and rtf_ok,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument(
        "--skip-suite",
        action="store_true",
        help="Skip local suite dialogue01 paths",
    )
    parser.add_argument(
        "--user-wav",
        type=Path,
        default=None,
        help="Optional real JA meeting WAV (not committed)",
    )
    parser.add_argument(
        "--user-rttm",
        type=Path,
        default=None,
        help="Optional real JA meeting RTTM",
    )
    parser.add_argument(
        "--user-reference-json",
        type=Path,
        default=None,
        help="Optional suite-style turns JSON",
    )
    args = parser.parse_args(argv)

    root = (args.root or _repo_root()).resolve()
    out_dir = root / "benchmark_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    fixtures = root / "testdata" / "fixtures"
    synth_wav = fixtures / "ja_meeting_synth_16k.wav"
    synth_rttm = fixtures / "ja_meeting_synth_16k.rttm"
    synth_ref = fixtures / "ja_meeting_synth_16k.reference.json"
    if not synth_wav.is_file():
        py = Path(os.environ.get("PYTHON", r"C:\py311\python.exe"))
        subprocess.check_call(
            [
                str(py),
                str(root / "scripts" / "make_ja_meeting_synth_fixture.py"),
                "--root",
                str(root),
            ],
            cwd=str(root),
        )

    rows: list[dict[str, Any]] = []
    gates: dict[str, Any] = {}

    emb_synth = _run_der_eval(
        root,
        wav=synth_wav,
        ref_json=synth_ref,
        rttm=synth_rttm,
        json_out=out_dir / "der_ja_meeting_synth_embedding.json",
        backend="embedding",
    )
    row_synth = _row("ja_meeting_synth/embedding", emb_synth)
    rows.append(row_synth)
    gates["ja_meeting_synth_embedding"] = _gate_synth(row_synth)

    suite_root = Path(
        os.environ.get(
            "WHISPER_DIARIZATION_SUITE_ROOT",
            r"D:\DX\whisper-suite",
        )
    )
    dialogue_wav = (
        suite_root / "samples" / "multispk" / "dialogue01_180s.wav"
    )
    dialogue_ref = (
        suite_root / "samples" / "multispk" / "reference.json"
    )

    if not args.skip_suite and dialogue_wav.is_file() and dialogue_ref.is_file():
        emb_dlg = _run_der_eval(
            root,
            wav=dialogue_wav,
            ref_json=dialogue_ref,
            rttm=None,
            json_out=out_dir / "der_ja_dialogue01_embedding_phase9.json",
            backend="embedding",
        )
        row_emb = _row("dialogue01/embedding", emb_dlg)
        rows.append(row_emb)
        gates["dialogue01_embedding"] = _gate_suite_local(row_emb)

        suite_dlg = _run_der_eval(
            root,
            wav=dialogue_wav,
            ref_json=dialogue_ref,
            rttm=None,
            json_out=out_dir / "der_ja_dialogue01_suite_phase9.json",
            backend="suite",
            suite_slice=0.0,
        )
        row_suite = _row("dialogue01/suite", suite_dlg)
        rows.append(row_suite)
        gates["dialogue01_suite"] = {
            "der_lt_0_25": float(row_suite.get("der") or 1) < 0.25,
            "hyp_speakers_le_6": int(row_suite.get("hyp_speakers") or 99)
            <= 6,
            "rtf_combined_lt_1": bool(
                row_suite.get("passes_combined_rtf_lt_1")
            ),
            "pass": (
                float(row_suite.get("der") or 1) < 0.25
                and int(row_suite.get("hyp_speakers") or 99) <= 6
                and bool(row_suite.get("passes_combined_rtf_lt_1"))
            ),
        }
    else:
        gates["dialogue01"] = {
            "skipped": True,
            "reason": (
                "suite samples missing or --skip-suite; "
                "set WHISPER_DIARIZATION_SUITE_ROOT"
            ),
        }

    if args.user_wav is not None:
        u_wav = (
            args.user_wav
            if args.user_wav.is_absolute()
            else root / args.user_wav
        )
        u_rttm = args.user_rttm
        u_ref = args.user_reference_json
        if u_rttm is None and u_ref is None:
            raise SystemExit(
                "--user-wav requires --user-rttm or "
                "--user-reference-json"
            )
        if u_rttm is not None and not u_rttm.is_absolute():
            u_rttm = root / u_rttm
        if u_ref is not None and not u_ref.is_absolute():
            u_ref = root / u_ref
        user_emb = _run_der_eval(
            root,
            wav=u_wav,
            ref_json=u_ref,
            rttm=u_rttm,
            json_out=out_dir / "der_ja_user_meeting_embedding.json",
            backend="embedding",
        )
        row_user = _row("user_meeting/embedding", user_emb)
        rows.append(row_user)
        gates["user_meeting_embedding"] = {
            "rtf_combined_lt_1": bool(
                row_user.get("passes_combined_rtf_lt_1")
            ),
            "hyp_speakers": row_user.get("hyp_speakers"),
            "ref_speakers": row_user.get("ref_speakers"),
            "der": row_user.get("der"),
            "note": "User-provided; no fixed DER gate in Phase 9 synth path",
        }

    summary = {
        "phase": 9,
        "title": "JA meeting DER",
        "asr_provider_default": "cpu",
        "product_diar_default": "embedding",
        "suite_batch": "opt-in",
        "rows": rows,
        "gates": gates,
        "suite_root": str(suite_root),
        "note": (
            "Suite WAV/RTTM are CC BY-NC local references only; "
            "not committed. Synth fixture is redistributable wiring."
        ),
    }
    summary_path = out_dir / "phase9_ja_meeting_der_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {summary_path}", file=sys.stderr)

    hard = [
        gates.get("ja_meeting_synth_embedding", {}).get("pass"),
    ]
    if "dialogue01_embedding" in gates:
        hard.append(gates["dialogue01_embedding"].get("pass"))
    if "dialogue01_suite" in gates:
        hard.append(gates["dialogue01_suite"].get("pass"))
    if any(x is False for x in hard):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
