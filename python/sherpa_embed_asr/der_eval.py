"""Phase 3/7 DER eval: online diarization hyp vs RTTM / suite reference.

Scoring mirrors whisper-diarization-suite
``diarization/metrics.py`` (collar なし・同時発話込み・0.01 s フレーム).

Also records **合算 RTF** (ASR decode + diarization wall) so the
``合算 RTF < 1.0`` product check has local evidence.

Usage:
  python -m sherpa_embed_asr.der_eval \\
    --wav path.wav --rttm path.rttm --root . \\
    --config configs/asr_diarization.json --json-out out.json

  # Suite-style reference.json (turns[].start/end/speaker):
  python -m sherpa_embed_asr.der_eval \\
    --wav path.wav --reference-json path/reference.json --root .
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .der import (
    parse_rttm,
    score_diarization,
    score_regions,
    turns_to_rttm,
)
from .audio_io import read_wav, resample
from .eval_common import add_config_args, apply_overrides, load_harness_config
from .pipeline import SimulateStreamingAsr

# GitHub (private): suite DER definition / eval entrypoints.
_SUITE_DER_URLS = {
    "metrics": (
        "https://github.com/cocomohacomo/whisper-diarization-suite/blob/"
        "main/src/whisper_diarization_suite/diarization/metrics.py"
    ),
    "eval_diarization": (
        "https://github.com/cocomohacomo/whisper-diarization-suite/blob/"
        "main/scripts/eval_diarization.py"
    ),
    "compare_diarization": (
        "https://github.com/cocomohacomo/whisper-diarization-suite/blob/"
        "main/scripts/compare_diarization.py"
    ),
}

# Suite compare_diarization meta.note (verbatim intent).
_SUITE_SCORING_NOTE = (
    "DER は collar なし・同時発話込み"
    "（scoring: diarization.metrics.score_regions）"
)


# Back-compat name (scripts / tests / journal import it from here).
_read_wav_f32 = read_wav


def parse_reference_json(path: Path | str) -> list[tuple[float, float, str]]:
    """Parse suite ``reference.json`` turns (start/end/speaker)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    turns_raw = data.get("turns")
    if not isinstance(turns_raw, list):
        raise ValueError(f"{path}: missing turns[]")
    out: list[tuple[float, float, str]] = []
    for turn in turns_raw:
        out.append(
            (
                float(turn["start"]),
                float(turn["end"]),
                str(turn["speaker"]),
            )
        )
    return out


def collect_hyp_turns(
    engine: SimulateStreamingAsr,
    audio: np.ndarray,
    sample_rate: int,
    relabel_out: Optional[list] = None,
) -> list[tuple[float, float, str]]:
    """Push PCM through simulate-streaming; collect hypothesis turns
    (speaker / overlap events; finals when there are none). The live labels;
    ``relabel_out`` receives the end-of-session re-labeling segments."""
    speaker_turns: list[tuple[float, float, str]] = []
    final_turns: list[tuple[float, float, str]] = []

    def on_event(ev: dict) -> None:
        et = ev.get("type")
        if et == "speaker_relabel" and ev.get("final") and relabel_out is not None:
            relabel_out[:] = list(ev.get("segments") or [])
            return
        t0 = float(ev.get("t0") or 0.0)
        t1 = float(ev.get("t1") or 0.0)
        if et == "overlap" and not ev.get("spk_id"):
            return  # overlap flagged but partner voice unknown
        if et in ("speaker", "overlap"):
            # overlap = second simultaneous voice (Phase 12).
            spk = str(ev.get("spk_id") or "spk_0")
            speaker_turns.append((t0, t1, spk))
        elif et == "final":
            spk = str(ev.get("spk_id") or ev.get("speaker") or "spk_0")
            final_turns.append((t0, t1, spk))

    prev = engine.on_event
    engine.on_event = on_event
    engine.reset()
    if engine.diarizer is not None:
        engine.reset_diarization()
    chunk = 1600
    for i in range(0, len(audio), chunk):
        engine.push_pcm(audio[i : i + chunk])
    engine.flush()
    engine.on_event = prev
    _ = sample_rate
    return speaker_turns if speaker_turns else final_turns


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser, root_default=Path("."))
    parser.set_defaults(config=Path("configs/asr_diarization.json"))
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument(
        "--rttm",
        type=Path,
        default=None,
        help="Reference RTTM (SPEAKER lines)",
    )
    parser.add_argument(
        "--reference-json",
        type=Path,
        default=None,
        help="Suite-style reference.json (turns with start/end/speaker)",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument(
        "--hyp-rttm-out",
        type=Path,
        default=None,
        help="Write hypothesis turns as RTTM",
    )
    parser.add_argument(
        "--regions",
        action="store_true",
        help="Also score single/overlap regions (suite-style)",
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Score --hyp-rttm vs reference without running ASR",
    )
    parser.add_argument("--hyp-rttm", type=Path, default=None)
    parser.add_argument(
        "--combined-rtf-gate",
        type=float,
        default=1.0,
        help="Pass if rtf_combined < this (default 1.0)",
    )
    parser.add_argument(
        "--similarity",
        type=float,
        default=None,
        help="Override diarization.similarity_threshold",
    )
    parser.add_argument(
        "--sticky",
        type=float,
        default=None,
        help="Override diarization.sticky_similarity",
    )
    parser.add_argument(
        "--gap-sec",
        type=float,
        default=None,
        help="Override diarization.speaker_gap_seconds",
    )
    parser.add_argument(
        "--change-threshold",
        type=float,
        default=None,
        help="Override diarization.change_threshold (Phase 11)",
    )
    parser.add_argument(
        "--no-change-detection",
        action="store_true",
        help="Disable in-segment speaker change split (Phase 8 behaviour)",
    )
    parser.add_argument(
        "--early-commit-sec",
        type=float,
        default=None,
        help="Override early_commit_sec (0 disables; Phase 14)",
    )
    parser.add_argument(
        "--parallel-workers",
        type=int,
        default=None,
        help="Override parallel_workers (1 = serial)",
    )
    parser.add_argument(
        "--soft-cap",
        type=int,
        default=None,
        help="Override diarization.soft_cap",
    )
    parser.add_argument(
        "--backend",
        choices=("embedding", "online", "suite"),
        default="embedding",
        help=(
            "embedding (= online)=E2E streaming engine (product); "
            "suite=external whisper-suite checkout (legacy)"
        ),
    )
    parser.add_argument(
        "--suite-root",
        type=Path,
        default=None,
        help="whisper-diarization-suite checkout (backend=suite)",
    )
    parser.add_argument(
        "--suite-slice-seconds",
        type=float,
        default=0.0,
        help="suite slice width; 0=whole file, 30≈product",
    )
    args = parser.parse_args(argv)
    relabel: list = []  # end-of-session re-labeling (embedding backend)

    if args.rttm is None and args.reference_json is None:
        print(
            "Need --rttm and/or --reference-json",
            file=sys.stderr,
        )
        return 2
    if args.rttm is not None:
        ref = parse_rttm(args.rttm)
        ref_path = str(args.rttm)
        ref_format = "rttm"
    else:
        assert args.reference_json is not None
        ref = parse_reference_json(args.reference_json)
        ref_path = str(args.reference_json)
        ref_format = "suite_reference_json"

    asr_summary: dict[str, Any] | None = None
    pipeline_wall_sec: float | None = None
    audio_duration_sec: float | None = None
    mode = "online_vad_asr_diar"
    if args.text_only:
        if args.hyp_rttm is None:
            print("--text-only requires --hyp-rttm", file=sys.stderr)
            return 2
        hyp = parse_rttm(args.hyp_rttm)
        emb_loaded = None
        mode = "text_only"
    elif args.backend == "suite":
        wav = args.wav if args.wav.is_absolute() else args.root / args.wav
        from .suite_batch_diarizer import diarize_wav_suite

        print(
            "Suite batch diarization "
            f"(slice={args.suite_slice_seconds}s)…",
            file=sys.stderr,
        )
        batch_res = diarize_wav_suite(
            wav,
            suite_root=args.suite_root,
            slice_seconds=float(args.suite_slice_seconds),
            similarity_threshold=args.similarity,
            max_seconds=None,
        )
        backend_key = "suite"
        mode = "suite_batch_diar_only"
        extra = {"suite": batch_res.to_dict()}
        hyp = batch_res.turns
        emb_loaded = None
        audio_duration_sec = batch_res.audio_sec
        pipeline_wall_sec = batch_res.elapsed_sec
        asr_summary = {
            "backend": backend_key,
            "diarization_wall_sec": batch_res.elapsed_sec,
            "audio_sec": batch_res.audio_sec,
            "rtf": batch_res.rtf,
            "rtf_combined": batch_res.rtf,
            "passes_combined_rtf_lt_1": (
                batch_res.rtf < args.combined_rtf_gate
            ),
            "pipeline_wall_sec": pipeline_wall_sec,
            "audio_duration_sec": audio_duration_sec,
            "rtf_e2e_file": (
                pipeline_wall_sec / audio_duration_sec
                if audio_duration_sec and audio_duration_sec > 0
                else None
            ),
            "passes_e2e_combined_rtf_lt_1": (
                (pipeline_wall_sec / audio_duration_sec)
                < args.combined_rtf_gate
                if audio_duration_sec and audio_duration_sec > 0
                else None
            ),
            **extra,
        }
    else:
        try:
            cfg = load_harness_config(
                args.config, args.root, resolve=False, enable_diarization=True
            )
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        if args.provider:
            cfg.provider = args.provider
        if args.similarity is not None:
            cfg.diarization_similarity = float(args.similarity)
        if args.sticky is not None:
            cfg.diarization_sticky_similarity = float(args.sticky)
        if args.gap_sec is not None:
            cfg.diarization_gap_seconds = float(args.gap_sec)
        if args.soft_cap is not None:
            cfg.diarization_soft_cap = int(args.soft_cap)
        if args.change_threshold is not None:
            cfg.diarization_change_threshold = float(args.change_threshold)
        if args.no_change_detection:
            cfg.diarization_change_detection = False
        if args.early_commit_sec is not None:
            cfg.early_commit_sec = float(args.early_commit_sec)
        # Serial by default: the parallel back-end skips partials while
        # finals wait, which moves commit cuts run to run (DER varied by
        # +-0.06 on one file); --parallel-workers N to measure it anyway.
        cfg.parallel_workers = 1 if args.parallel_workers is None else int(args.parallel_workers)
        cfg.emit_partials = False
        try:
            apply_overrides(cfg, args.overrides)  # --set wins over the flags
        except ValueError as exc:
            parser.error(str(exc))
        cfg = cfg.resolve(args.root)
        engine = SimulateStreamingAsr(config=cfg)
        print(
            f"Init diarization ASR provider={cfg.provider}…",
            file=sys.stderr,
        )
        t_init0 = time.perf_counter()
        engine.init()
        init_wall = time.perf_counter() - t_init0
        emb_loaded = (
            engine.diarizer is not None
            and getattr(engine.diarizer, "_embedder", None) is not None
        )
        wav = args.wav if args.wav.is_absolute() else args.root / args.wav
        audio, sr = read_wav(wav)
        if sr != cfg.sample_rate:
            # The engine assumes cfg.sample_rate: feeding other-rate PCM
            # used to skew every time stamp (and the DER) silently.
            print(f"note: resampling {wav.name} {sr} → {cfg.sample_rate} Hz", file=sys.stderr)
            audio = resample(audio, sr, cfg.sample_rate)
            sr = cfg.sample_rate
        audio_duration_sec = float(len(audio)) / float(sr)
        t0 = time.perf_counter()
        hyp = collect_hyp_turns(engine, audio, sr, relabel)
        pipeline_wall_sec = time.perf_counter() - t0
        asr_summary = engine.metrics.summary()
        asr_summary["backend"] = "embedding"
        asr_summary["init_wall_sec"] = init_wall
        asr_summary["pipeline_wall_sec"] = pipeline_wall_sec
        asr_summary["audio_duration_sec"] = audio_duration_sec
        # End-to-end RTF over full file duration (includes silence).
        if audio_duration_sec and audio_duration_sec > 0:
            asr_summary["rtf_e2e_file"] = (
                pipeline_wall_sec / audio_duration_sec
            )
            asr_summary["passes_e2e_combined_rtf_lt_1"] = (
                asr_summary["rtf_e2e_file"] < args.combined_rtf_gate
            )

    score = score_diarization(ref, hyp)
    # What hosts show / export: the end-of-meeting re-labeling applied.
    from .meeting_eval import apply_relabel

    hyp_final = [(a, b, apply_relabel(a, b, s, relabel)) for a, b, s in hyp] if relabel else list(hyp)
    out: dict[str, Any] = {
        "mode": mode,
        "backend": args.backend if not args.text_only else "text_only",
        "wav": str(args.wav),
        "reference": ref_path,
        "reference_format": ref_format,
        "rttm": str(args.rttm) if args.rttm else None,
        "n_ref_turns": len(ref),
        "n_hyp_turns": len(hyp),
        "embedding_loaded": emb_loaded,
        "score": score.to_dict(),
        # score = live labels (as before); score_final = after the
        # end-of-meeting re-labeling (what the bench result / export shows);
        # *_collar = 0.25 s around reference boundaries not scored.
        "score_final": score_diarization(ref, hyp_final).to_dict(),
        "score_collar": score_diarization(ref, hyp, collar=0.25).to_dict(),
        "score_final_collar": score_diarization(ref, hyp_final, collar=0.25).to_dict(),
        "normalize": "suite_frame_der",
        "suite_scoring_note": _SUITE_SCORING_NOTE,
        "suite_refs": _SUITE_DER_URLS,
        "timing": asr_summary,
    }
    # Phase 20: fair DER (speech-trimmed reference + collar) — primary gate.
    try:
        from .der_fair import score_fair

        wav_path = args.wav if Path(args.wav).is_absolute() else args.root / args.wav
        if "audio" in locals() and audio is not None:
            pcm_fair, sr_fair = audio, int(sr)
        else:
            pcm_fair, sr_fair = read_wav(wav_path)
        out["score_fair"] = score_fair(
            ref, hyp, pcm_fair, sr=int(sr_fair)
        ).to_dict()
        out["score_fair_final"] = score_fair(
            ref, hyp_final, pcm_fair, sr=int(sr_fair)
        ).to_dict()
    except Exception as exc:  # noqa: BLE001 — keep classic scores
        out["score_fair_error"] = str(exc)
    if args.regions:
        out["regions"] = score_regions(ref, hyp).to_dict()

    print(json.dumps(out, ensure_ascii=False, indent=2))
    if asr_summary is not None:
        rtf_c = asr_summary.get("rtf_combined")
        rtf_e = asr_summary.get("rtf_e2e_file")
        print(
            f"合算RTF(speech)={rtf_c}  e2e_file={rtf_e}  "
            f"gate<{args.combined_rtf_gate} "
            f"pass_speech={asr_summary.get('passes_combined_rtf_lt_1')} "
            f"pass_e2e={asr_summary.get('passes_e2e_combined_rtf_lt_1')}",
            file=sys.stderr,
        )
    if args.hyp_rttm_out:
        args.hyp_rttm_out.parent.mkdir(parents=True, exist_ok=True)
        args.hyp_rttm_out.write_text(
            turns_to_rttm(hyp), encoding="utf-8"
        )
        print(f"Wrote {args.hyp_rttm_out}", file=sys.stderr)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(out, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote {args.json_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
