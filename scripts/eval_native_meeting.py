#!/usr/bin/env python3
"""Meeting sets through the C++ engine (the product path): DER, speaker
confusion, speaker counts, CER and speaker-attributed CER, live and after
the end-of-meeting relabel. Variants differ by native options.

``python -m sherpa_embed_asr.eval meeting`` measures the same on the Python
engine, which has no input conditioning; this one is for changes of the C++
defaults (docs/VAD_TUNING.md).

    python scripts/eval_native_meeting.py --dir .cache/eval/ja_meet --dir .cache/eval/ja_meet_tight \\
        --variants "new=;old=vad_threshold=0.35,audio_hpf_hz=60,audio_gain_scope=all,audio_asr_filter=1" --jobs 4

Each meeting directory holds meetNN.wav / .rttm / .json
(scripts/make_ja_meeting_jvnv.py).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))


def enroll_audio(wav: Path, spk: str, seconds: float, manifest: Path) -> "np.ndarray":
    """``seconds`` of ``spk`` from JVNV clips whose text is not in this meeting
    (the voice enrolled beforehand, as a user would)."""
    from sherpa_embed_asr.audio_io import read_wav

    used = {t["text"] for t in json.loads(wav.with_suffix(".json").read_text(encoding="utf-8"))}
    rows = [r for r in json.loads(manifest.read_text(encoding="utf-8"))
            if r.get("ok", True) and r["spk"] == spk and r["text"] not in used]
    rng = np.random.default_rng(abs(hash((wav.stem, spk))) % (2 ** 32))
    rng.shuffle(rows)
    parts, n = [], 0
    for r in rows:
        x, _ = read_wav(manifest.parent / r["wav"])
        parts.append(x)
        n += x.size
        if n >= seconds * 16000:
            break
    return np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, np.float32)


def run_one(args) -> dict:
    wav, vname, opts, config, enroll_sec = args
    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.cer import normalize_for_cer
    from sherpa_embed_asr.der import parse_rttm, score_diarization
    from sherpa_embed_asr.meeting_eval import _errors, apply_relabel, cp_errors
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    wav = Path(wav)
    cfg = AsrHarnessConfig.from_json(REPO / config).resolve(REPO)
    cfg.emit_partials = False
    finals: list[dict] = []
    turns_h: list[tuple[float, float, str]] = []
    relabel: list[dict] = []

    shown: list[str] = []      # the label each final currently shows (live)
    flips = [0, 0]             # label changes of shown finals, live relabel batches
    flipped: set[int] = set()
    flip_log: list[tuple[int, str, str]] = []
    snaps: list[tuple[float, list[str]]] = []  # (audio time, labels on screen) after each change

    def on(ev: dict) -> None:
        t = ev.get("type")
        if t == "final":
            finals.append(ev)
            shown.append(ev.get("spk_id") or "?")
            snaps.append((float(ev.get("speech_t1") or 0.0), list(shown)))
        elif t in ("speaker", "overlap") and ev.get("spk_id"):
            turns_h.append((ev["t0"], ev["t1"], ev["spk_id"]))
        elif t == "speaker_relabel":
            relabel[:] = ev["segments"]
            if not ev.get("final"):
                flips[1] += 1
                for i, f in enumerate(finals):
                    now = apply_relabel(f["speech_t0"], f["speech_t1"], f.get("spk_id") or "?", ev["segments"])
                    if now != shown[i]:
                        flips[0] += 1
                        flipped.add(i)
                        flip_log.append((i, shown[i], now))
                        shown[i] = now
                snaps.append((max((f["speech_t1"] for f in finals), default=0.0), list(shown)))

    if enroll_sec > 0:
        import tempfile

        store = Path(tempfile.mkdtemp()) / "vp.oedstor"
        opts = f"diarization_backend=native;voiceprint_store={store};{opts}"
    eng = NativeStreamingAsr(cfg, on_event=on, native_options=opts, seibunka=False, correction=False)
    pcm, _ = read_wav(wav)
    eng.init()
    try:
        if enroll_sec > 0:
            spks = sorted({t["spk"] for t in json.loads(wav.with_suffix(".json").read_text(encoding="utf-8"))})
            for sp in spks:
                eng.enroll_speaker(enroll_audio(wav, sp, enroll_sec, REPO / ".cache/eval/jvnv/manifest.json"), sp, sp)
        for i in range(0, pcm.size, 1600):
            eng.push_pcm(pcm[i: i + 1600])
        eng.flush()
    finally:
        eng.close()
    ref_turns = json.loads(wav.with_suffix(".json").read_text(encoding="utf-8"))
    ref_all = "".join(t["text"] for t in ref_turns)
    hyp_all = "".join(f.get("text") or "" for f in finals)
    ref_spk: dict[str, str] = {}
    for t in ref_turns:
        ref_spk[t["spk"]] = ref_spk.get(t["spk"], "") + t["text"]

    def per_spk(fn) -> dict[str, str]:
        out: dict[str, str] = {}
        for f in finals:
            k = fn(f)
            out[k] = out.get(k, "") + (f.get("text") or "")
        return out

    live_spk = per_spk(lambda f: f.get("spk_id") or "?")
    rel_spk = per_spk(lambda f: apply_relabel(f["speech_t0"], f["speech_t1"], f.get("spk_id") or "?", relabel))
    ref = parse_rttm(wav.with_suffix(".rttm"))
    rel_turns = [(a, b, apply_relabel(a, b, k, relabel)) for a, b, k in turns_h]
    # was a label change towards the right person? Judge with the reference
    # speaker of each final (most overlap) and the mapping of the shown labels
    # at the end of the meeting to reference speakers (majority by duration).
    def ref_of(a: float, b: float) -> str:
        best, ov = "?", 0.0
        for r0, r1, rs in ref:
            o = min(b, r1) - max(a, r0)
            if o > ov:
                best, ov = rs, o
        return best

    truth = [ref_of(f["speech_t0"], f["speech_t1"]) for f in finals]
    votes: dict[str, dict[str, float]] = {}
    for i, f in enumerate(finals):
        votes.setdefault(shown[i], {}).setdefault(truth[i], 0.0)
        votes[shown[i]][truth[i]] += f["speech_t1"] - f["speech_t0"]
    to_ref = {h: max(v, key=v.get) for h, v in votes.items()}
    # what the user saw: duration-weighted share of the lines on screen whose
    # label is the right person, averaged over the meeting time
    dur = [f["speech_t1"] - f["speech_t0"] for f in finals]
    seen_ok = seen_all = 0.0
    for k, (t, lab) in enumerate(snaps):
        t_next = snaps[k + 1][0] if k + 1 < len(snaps) else t + 5.0
        w = max(0.0, t_next - t)
        for i, l in enumerate(lab):
            seen_all += w * dur[i]
            seen_ok += w * dur[i] * (to_ref.get(l) == truth[i])
    good = sum(1 for i, a, b in flip_log if to_ref.get(b) == truth[i] and to_ref.get(a) != truth[i])
    bad = sum(1 for i, a, b in flip_log if to_ref.get(a) == truth[i] and to_ref.get(b) != truth[i])
    s_live = score_diarization(ref, turns_h)
    s_rel = score_diarization(ref, rel_turns)
    # speakers that carry text (what a user sees)
    n_live = len({k for k, v in live_spk.items() if normalize_for_cer(v)})
    n_rel = len({k for k, v in rel_spk.items() if normalize_for_cer(v)})
    return {
        "variant": vname, "set": wav.parent.name, "file": wav.stem,
        "ref_sec": s_live.reference_seconds, "ref_spk": len(ref_spk),
        "der": s_live.der, "conf": s_live.confusion, "miss": s_live.missed, "fa": s_live.false_alarm,
        "der_rel": s_rel.der, "conf_rel": s_rel.confusion,
        "spk_live": n_live, "spk_rel": n_rel,
        "chars": len(normalize_for_cer(ref_all)), "err": _errors(ref_all, hyp_all),
        "cp_err": cp_errors(ref_spk, live_spk), "cp_err_rel": cp_errors(ref_spk, rel_spk),
        "finals": len(finals),
        "flips": flips[0], "flipped": len(flipped), "live_batches": flips[1],
        "flips_good": good, "flips_bad": bad, "seen_ok": seen_ok, "seen_all": seen_all,
    }


def summarize(rows: list[dict]) -> dict:
    sec = sum(r["ref_sec"] for r in rows)
    ch = max(1, sum(r["chars"] for r in rows))  # sets without a transcript: DER only
    return {
        "files": len(rows),
        "der": sum(r["der"] * r["ref_sec"] for r in rows) / sec,
        "der_rel": sum(r["der_rel"] * r["ref_sec"] for r in rows) / sec,
        "conf": sum(r["conf"] for r in rows) / sec,
        "conf_rel": sum(r["conf_rel"] for r in rows) / sec,
        "miss": sum(r["miss"] for r in rows) / sec,
        "fa": sum(r["fa"] for r in rows) / sec,
        "spk_ref": sum(r["ref_spk"] for r in rows),
        "spk_live": sum(r["spk_live"] for r in rows),
        "spk_rel": sum(r["spk_rel"] for r in rows),
        "cer": sum(r["err"] for r in rows) / ch,
        "cpcer": sum(r["cp_err"] for r in rows) / ch,
        "cpcer_rel": sum(r["cp_err_rel"] for r in rows) / ch,
        "finals": sum(r["finals"] for r in rows),
        "flips_per_min": 60 * sum(r["flips"] for r in rows) / sum(r["ref_sec"] for r in rows),
        "flipped_share": sum(r["flipped"] for r in rows) / max(1, sum(r["finals"] for r in rows)),
        "flips": sum(r["flips"] for r in rows),
        "flips_good": sum(r["flips_good"] for r in rows), "flips_bad": sum(r["flips_bad"] for r in rows),
        "seen_acc": sum(r["seen_ok"] for r in rows) / max(1e-9, sum(r["seen_all"] for r in rows)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", action="append", type=Path, required=True)
    ap.add_argument("--variants", default="new=", help="name=k=v,k=v;name2=...")
    ap.add_argument("--config", default="configs/asr_diarization.json")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--enroll", type=float, default=0.0, help="enroll every speaker with this many seconds first")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    variants = []
    for part in a.variants.split(";"):
        name, _, opts = part.partition("=")
        variants.append((name.strip(), opts.replace(",", ";")))
    wavs = [w for d in a.dir for w in sorted(d.glob("meet*.wav"))]
    jobs = [(str(w), n, o, a.config, a.enroll) for n, o in variants for w in wavs]
    rows: list[dict] = []
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(run_one, jobs):
            rows.append(r)
    report: dict = {}
    for d in a.dir:
        print(f"\n== {d.name}")
        print("variant   DER live/relabel   confusion live/relabel  miss  FA   speakers ref/live/relabel   CER    cpCER live/relabel")
        for n, _ in variants:
            s = summarize([r for r in rows if r["variant"] == n and r["set"] == d.name])
            report.setdefault(d.name, {})[n] = s
            print(f"{n:9} {s['der']:.3f} / {s['der_rel']:.3f}      {s['conf']:.3f} / {s['conf_rel']:.3f}        "
                  f"{s['miss']:.3f} {s['fa']:.3f}  {s['spk_ref']:3d} / {s['spk_live']:3d} / {s['spk_rel']:3d}           "
                  f"{s['cer']:.4f} {s['cpcer']:.3f} / {s['cpcer_rel']:.3f}   label changes {s['flips_per_min']:.2f}/min, "
                  f"{100 * s['flipped_share']:.0f}% of lines (right {s['flips_good']} / wrong {s['flips_bad']} / other "
                  f"{s['flips'] - s['flips_good'] - s['flips_bad']}), seen right {100 * s['seen_acc']:.1f}%")
    if a.out:
        a.out.write_text(json.dumps({"summary": report, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
