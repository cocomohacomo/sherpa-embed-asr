#!/usr/bin/env python3
"""Evaluate the library on your own recordings (docs/USER_EVAL.md).

Put recordings and reference transcripts in one folder:

    meetings/
      teireikai_0412.wav          16 kHz (other rates / stereo are converted)
      teireikai_0412.ref.txt      the correct transcript, one utterance per line:
                                      田中: では始めます。
                                      佐藤: よろしくお願いします。
      teireikai_0412.rttm         optional: who spoke when (for DER)

1. Make draft references from the engine itself, then correct them by hand
   (much faster than typing from scratch):

       python scripts/eval_user_recordings.py meetings --draft

   writes <name>.draft.txt next to each wav (``spk_0: ...`` per final).
   Fix the text and the speaker names, save it as <name>.ref.txt.

2. Measure:

       python scripts/eval_user_recordings.py meetings --report report.md

   For each recording and in total: CER (text only), speaker-attributed
   CER (text under the right speaker, after the best speaker mapping, live
   and after the end-of-meeting relabel), speakers found vs reference, DER
   when an .rttm is present, and the real-time factor (or, with
   ``--realtime``, the delay from the end of an utterance to its final).

The report contains no transcript text, only numbers, so it can be shared.
Options: ``--set k=v`` (engine options, e.g. vad_threshold=0.3),
``--no-diarization``, ``--config``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

LINE = re.compile(r"^\s*([^:：]{1,40})\s*[:：]\s*(.*)$")


def read_ref(path: Path) -> list[tuple[str, str]]:
    """``speaker: text`` lines (a line without a speaker continues the last one)."""
    out: list[tuple[str, str]] = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        m = LINE.match(raw)
        if m:
            out.append((m.group(1).strip(), m.group(2).strip()))
        elif out:
            out[-1] = (out[-1][0], out[-1][1] + raw.strip())
        else:
            out.append(("?", raw.strip()))
    return out


def load_audio(path: Path, keep_channels: bool = False) -> np.ndarray:
    """16 kHz float32: mono (the channels' mean), or (frames, channels) when
    keep_channels and the file has several (docs/MULTICHANNEL_PLAN.md)."""
    from sherpa_embed_asr.audio_io import decode_audio

    x, sr, _fmt = decode_audio(path)
    if not keep_channels or x.shape[1] == 1:
        x = x.mean(axis=1)
    if sr != 16000:
        # sherpa_embed_asr.audio_io.resample: polyphase with scipy, linear without
        # (the distribution's Python runtime has no scipy)
        from sherpa_embed_asr.audio_io import resample

        x = (np.stack([resample(x[:, k], sr, 16000) for k in range(x.shape[1])], axis=1) if x.ndim == 2
             else resample(x, sr, 16000))
    return np.ascontiguousarray(x, dtype=np.float32)


def run(wav: Path, cfg, opts: str, realtime: bool = False, input_mode: str = "mix") -> dict:
    from sherpa_embed_asr.native_engine import NativeStreamingAsr

    finals: list[dict] = []
    turns: list[tuple[float, float, str]] = []
    relabel: list[dict] = []
    pushed = [0]
    delays: list[float] = []

    def on(ev: dict) -> None:
        t = ev.get("type")
        if t == "final":
            finals.append(ev)
            delays.append(pushed[0] / 16000 - float(ev.get("speech_t1") or 0.0))
        elif t in ("speaker", "overlap") and ev.get("spk_id"):
            turns.append((ev["t0"], ev["t1"], ev["spk_id"]))
        elif t == "speaker_relabel":
            relabel[:] = ev["segments"]

    x = load_audio(wav, keep_channels=input_mode != "mix")
    if x.ndim == 2:
        opts = ";".join(p for p in (opts, f"input_mode={input_mode}") if p)
    eng = NativeStreamingAsr(cfg, on_event=on, native_options=opts, seibunka=False, correction=False)
    eng.init()
    t0 = time.perf_counter()
    n = x.shape[0]
    status: dict = {}
    try:
        for i in range(0, n, 1600):
            if realtime:  # pace like a microphone so the finalisation delay means something
                ahead = i / 16000 - (time.perf_counter() - t0)
                if ahead > 0:
                    time.sleep(ahead)
            if x.ndim == 2:
                eng.push_pcm_channels(x[i: i + 1600])
            else:
                eng.push_pcm(x[i: i + 1600])
            pushed[0] = min(n, i + 1600)
        if x.ndim == 2:
            status = eng.input_status()  # before the flush resets it
        eng.flush()
        if x.ndim == 2 and not status.get("mode"):
            status = eng.input_status()
    finally:
        eng.close()
    wall = time.perf_counter() - t0
    return {"finals": finals, "turns": turns, "relabel": relabel, "sec": n / 16000, "wall": wall,
            "delays": [d for d in delays if d >= 0] if realtime else [],
            "channels": 1 if x.ndim == 1 else int(x.shape[1]), "input_mode_used": status.get("mode", "")}


def score(wav: Path, r: dict, ref: list[tuple[str, str]]) -> dict:
    from sherpa_embed_asr.cer import normalize_for_cer
    from sherpa_embed_asr.der import parse_rttm, score_diarization
    from sherpa_embed_asr.meeting_eval import _errors, apply_relabel, cp_errors

    ref_all = "".join(t for _, t in ref)
    hyp_all = "".join(f.get("text") or "" for f in r["finals"])
    ref_spk: dict[str, str] = {}
    for s, t in ref:
        ref_spk[s] = ref_spk.get(s, "") + t

    def per(fn) -> dict[str, str]:
        out: dict[str, str] = {}
        for f in r["finals"]:
            k = fn(f)
            out[k] = out.get(k, "") + (f.get("text") or "")
        return out

    live = per(lambda f: f.get("spk_id") or "?")
    rel = per(lambda f: apply_relabel(f["speech_t0"], f["speech_t1"], f.get("spk_id") or "?", r["relabel"]))
    chars = max(1, len(normalize_for_cer(ref_all)))
    out = {
        "file": wav.stem, "sec": r["sec"], "chars": chars,
        "cer": _errors(ref_all, hyp_all) / chars,
        "ref_speakers": len(ref_spk),
        "speakers_live": len({k for k, v in live.items() if normalize_for_cer(v)}),
        "speakers_relabel": len({k for k, v in rel.items() if normalize_for_cer(v)}),
        "rtf": None if r["delays"] else r["wall"] / max(r["sec"], 1e-9),  # paced runs: wall = audio length
        "delay_p50": float(np.median(r["delays"])) if r["delays"] else None,
        "delay_p90": float(np.percentile(r["delays"], 90)) if r["delays"] else None,
    }
    if len(ref_spk) > 1 or len(live) > 1:
        out["cpcer_live"] = cp_errors(ref_spk, live) / chars
        out["cpcer_relabel"] = cp_errors(ref_spk, rel) / chars
        out["indiv_cer"], out["indiv_cer_worst"] = individual_cer(ref_spk, rel)
    out["channels"] = r.get("channels", 1)
    out["input_mode"] = r.get("input_mode_used") or ("mix" if r.get("channels", 1) > 1 else "")
    rttm = wav.with_suffix(".rttm")
    if rttm.is_file() and r["turns"]:
        ref_t = parse_rttm(rttm)
        s_live = score_diarization(ref_t, r["turns"])
        rel_t = [(a, b, apply_relabel(a, b, k, r["relabel"])) for a, b, k in r["turns"]]
        s_rel = score_diarization(ref_t, rel_t)
        out.update(der_live=s_live.der, der_relabel=s_rel.der,
                   confusion_live=s_live.confusion / max(s_live.reference_seconds, 1e-9),
                   confusion_relabel=s_rel.confusion / max(s_rel.reference_seconds, 1e-9))
    return out


def individual_cer(ref_spk: dict[str, str], hyp_spk: dict[str, str]) -> tuple[float, float]:
    """Each speaker's own CER under the best one-to-one speaker mapping
    (mean, worst): what each participant would read about themselves."""
    from sherpa_embed_asr.cer import normalize_for_cer
    from sherpa_embed_asr.meeting_eval import _errors

    rk, hk = list(ref_spk), list(hyp_spk)
    cost = np.array([[_errors(ref_spk[r], hyp_spk[h]) for h in hk] + [len(normalize_for_cer(ref_spk[r]))] * len(rk)
                     for r in rk], dtype=float)
    try:
        from scipy.optimize import linear_sum_assignment

        ri, ci = linear_sum_assignment(cost)
    except ImportError:  # no scipy (distribution runtime): greedy, cheapest pairs first
        ri, ci, used = [], [], set()
        for r, c in sorted(((r, c) for r in range(cost.shape[0]) for c in range(cost.shape[1])), key=lambda rc: cost[rc]):
            if r in ri or c in used:
                continue
            ri.append(r)
            ci.append(c)
            used.add(c)
    cers = [cost[r, c] / max(1, len(normalize_for_cer(ref_spk[rk[r]]))) for r, c in zip(ri, ci)]
    return float(np.mean(cers)), float(np.max(cers))


def fmt(v, pct: bool = False) -> str:
    if v is None:
        return "—"
    return f"{100 * v:.1f}%" if pct else (f"{v:.3f}" if isinstance(v, float) else str(v))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--draft", action="store_true", help="write <name>.draft.txt from the engine to correct by hand")
    ap.add_argument("--report", type=Path, help="markdown report (numbers only)")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--config", default="configs/asr_diarization.json")
    ap.add_argument("--no-diarization", action="store_true")
    ap.add_argument("--realtime", action="store_true",
                    help="push at real-time speed and report the finalisation delay (takes as long as the audio)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="native engine option")
    ap.add_argument("--input-mode", default="mix", choices=("mix", "auto", "separate", "array"),
                    help="multichannel recordings (one microphone per speaker, docs/MULTICHANNEL_PLAN.md): "
                         "mix = the channels' mean as before; separate / auto = transcribe per microphone")
    a = ap.parse_args()
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg = AsrHarnessConfig.from_json(REPO / a.config).resolve(REPO)
    cfg.emit_partials = False
    if a.no_diarization:
        cfg.enable_diarization = False
    opts = ";".join(a.set)
    wavs = sorted(p for p in a.folder.iterdir() if p.suffix.lower() in (".wav", ".flac"))
    if not wavs:
        print(f"no .wav / .flac in {a.folder}", file=sys.stderr)
        return 2
    rows = []
    for wav in wavs:
        ref_path = wav.with_name(wav.stem + ".ref.txt")
        if not a.draft and not ref_path.is_file():
            print(f"skip {wav.name}: no {ref_path.name} (make one with --draft)")
            continue
        print(f"{wav.name} ...", flush=True)
        r = run(wav, cfg, opts, a.realtime, a.input_mode)
        if a.draft:
            lines = [f"{f.get('spk_id') or 'spk'}: {f.get('text') or ''}" for f in r["finals"] if f.get("text")]
            d = wav.with_name(wav.stem + ".draft.txt")
            d.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"  wrote {d.name} ({len(lines)} lines) - correct it and save as {ref_path.name}")
            continue
        row = score(wav, r, read_ref(ref_path))
        rows.append(row)
        print("  " + ", ".join(f"{k} {fmt(v)}" for k, v in row.items() if k != "file"), flush=True)
    if not rows:
        return 0
    chars = sum(r["chars"] for r in rows)
    tot = {
        "file": "合計", "sec": sum(r["sec"] for r in rows), "chars": chars,
        "cer": sum(r["cer"] * r["chars"] for r in rows) / chars,
        "ref_speakers": sum(r["ref_speakers"] for r in rows),
        "speakers_live": sum(r["speakers_live"] for r in rows),
        "speakers_relabel": sum(r["speakers_relabel"] for r in rows),
    }
    if all(r["rtf"] is not None for r in rows):
        tot["rtf"] = sum(r["rtf"] * r["sec"] for r in rows) / tot["sec"]
    if all(r["delay_p90"] is not None for r in rows):
        tot["delay_p90"] = max(r["delay_p90"] for r in rows)
    for k in ("cpcer_live", "cpcer_relabel", "indiv_cer"):
        if all(k in r for r in rows):
            tot[k] = sum(r[k] * r["chars"] for r in rows) / chars
    if all("indiv_cer_worst" in r for r in rows):
        tot["indiv_cer_worst"] = max(r["indiv_cer_worst"] for r in rows)
    for k in ("der_live", "der_relabel", "confusion_live", "confusion_relabel"):
        if all(k in r for r in rows):
            tot[k] = sum(r[k] * r["sec"] for r in rows) / tot["sec"]
    if a.report:
        cols = [("file", "録音", False), ("sec", "秒", False), ("cer", "CER", True),
                ("cpcer_live", "話者別 CER 会議中", True), ("cpcer_relabel", "話者別 CER 振り直し後", True),
                ("indiv_cer", "個別 CER 平均", True), ("indiv_cer_worst", "個別 CER 最悪", True),
                ("channels", "ch", False), ("input_mode", "入力", False),
                ("ref_speakers", "話者 正解", False), ("speakers_live", "話者 会議中", False),
                ("speakers_relabel", "話者 振り直し後", False), ("der_live", "DER 会議中", True),
                ("der_relabel", "DER 振り直し後", True), ("rtf", "RTF", False), ("delay_p90", "確定の遅れ p90 秒", False)]
        lines = ["# 録音での評価結果", "", f"設定: `{a.config}`" + (f"、`{opts}`" if opts else "") +
                 ("、話者分離なし" if a.no_diarization else "") + (f"、複数チャンネル {a.input_mode}" if a.input_mode != "mix" else ""), "",
                 "| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
        for r in rows + [tot]:
            lines.append("| " + " | ".join(fmt(r.get(k), pct) if k != "sec" else f"{r[k]:.0f}" for k, _, pct in cols) + " |")
        lines += ["", "CER = 文字誤り率（句読点を除く）。話者別 CER = 正しい話者の下に正しい文字が出たか（話者の対応は最良のもの）。"]
        a.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {a.report}")
    if a.json:
        a.json.write_text(json.dumps({"rows": rows, "total": tot}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
