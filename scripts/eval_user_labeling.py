#!/usr/bin/env python3
"""Real-time speaker labeling by a simulated user (docs/SPEAKER_HOTWORD_PLAN.md).

The meeting streams through the C++ engine; every ``--react`` seconds of
audio the "user" looks at the screen and acts like a person who knows who
spoke (the reference RTTM):

* a speaker id seen for the first time gets the name of the person most of
  its lines belong to (rename) — unless that person already has an id: then
  the new id is merged into it (``merge_speakers``);
* otherwise the newest line whose shown name is wrong is moved to the id that
  carries the right name (``move_segment``; a new id when the person has none);
* at most ``--budget`` actions per look.

Reported per variant: the share of line-time on screen with the right name
(over the meeting, like ``eval_native_meeting.py`` seen_acc), the same for
the last third of the meeting (does the engine learn from the corrections?),
the user's action count, and the share of lines right after the end-of-meeting
relabel. ``--user none`` gives the no-feedback baseline (names by majority at
the end, the best a user could map afterwards).

    python scripts/eval_user_labeling.py --dir .cache/eval/ja_meet_gate --dir .cache/eval/ja_meet \\
        --variants "default=" --user all --jobs 3
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))


def run_one(args) -> dict:
    wav, vname, opts, config, user, react, budget, enroll_sec = args
    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.der import parse_rttm
    from sherpa_embed_asr.meeting_eval import apply_relabel
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    wav = Path(wav)
    ref = parse_rttm(wav.with_suffix(".rttm"))

    def ref_of(a: float, b: float) -> str:
        best, ov = "?", 0.0
        for r0, r1, rs in ref:
            o = min(b, r1) - max(a, r0)
            if o > ov:
                best, ov = rs, o
        return best

    cfg = AsrHarnessConfig.from_json(REPO / config).resolve(REPO)
    cfg.emit_partials = False
    cfg.parallel_workers = 1  # the user looks at a settled screen
    finals: list[dict] = []
    shown: list[str] = []
    truth: list[str] = []
    final_rows: list[dict] = []
    snaps: list[tuple[float, list[str], dict[str, str]]] = []
    names: dict[str, str] = {}  # speaker id -> the name the user gave
    first: list[str] = []  # the id each line was emitted with
    flipped: list[bool] = []  # an automatic relabel changed the line
    move_log: list[dict] = []
    actions = {"rename": 0, "merge": 0, "move": 0, "move_last_third": 0, "failed": 0, "ask": 0}
    state = {"t": 0.0}

    def snap() -> None:
        snaps.append((state["t"], list(shown), dict(names)))

    def on(ev: dict) -> None:
        t = ev.get("type")
        if t == "final":
            finals.append(ev)
            shown.append(ev.get("spk_id") or "?")
            truth.append(ref_of(ev["speech_t0"], ev["speech_t1"]))
            first.append(ev.get("spk_id") or "?")
            flipped.append(False)
            snap()
        elif t == "speaker_relabel":
            if ev.get("final"):
                final_rows[:] = ev["segments"]
                return
            for i, f in enumerate(finals):
                now = apply_relabel(f["speech_t0"], f["speech_t1"], f.get("spk_id") or "?", ev["segments"])
                if now != shown[i] and ev.get("kind", ev.get("text")) != "user":
                    flipped[i] = True
                shown[i] = now
            snap()

    if enroll_sec > 0:
        import tempfile

        store = Path(tempfile.mkdtemp()) / "vp.oedstor"
        opts = f"diarization_backend=native;voiceprint_store={store};{opts}"
    eng = NativeStreamingAsr(cfg, on_event=on, native_options=opts, seibunka=False, correction=False)
    pcm, sr = read_wav(wav)
    eng.init()
    if enroll_sec > 0:  # every participant enrolled beforehand (eval_native_meeting.py --enroll)
        sys.path.insert(0, str(REPO / "scripts"))
        from eval_native_meeting import enroll_audio

        for sp in sorted({t["spk"] for t in json.loads(wav.with_suffix(".json").read_text(encoding="utf-8"))}):
            eng.enroll_speaker(enroll_audio(wav, sp, enroll_sec, REPO / ".cache/eval/jvnv/manifest.json"), sp, sp)
            names[sp] = sp  # the user knows whom they enrolled: that id is that person

    def ask() -> None:
        # S3: the engine asks "who is this?" about up to `budget` pieces; the user answers
        for r in eng.label_requests(budget, 2.0):
            person = ref_of(r["t0"], r["t1"])
            target = next((k for k, v in names.items() if v == person), None)
            try:
                new_id = eng.move_segment(r["t0"], r["t1"], target)
            except RuntimeError:
                actions["failed"] += 1
                continue
            if target is None and new_id:
                names[new_id] = person
                eng.rename_speaker(new_id, person)
            actions["ask"] += 1
        snap()

    def look() -> None:
        if user == "ask":
            ask()
            return
        done = 0
        # 1) ids seen for the first time: name them or merge into the person's id
        by_id: dict[str, dict[str, float]] = {}
        for i, f in enumerate(finals):
            by_id.setdefault(shown[i], {}).setdefault(truth[i], 0.0)
            by_id[shown[i]][truth[i]] += f["speech_t1"] - f["speech_t0"]
        for sid, votes in by_id.items():
            if done >= budget:
                return
            if sid in names or sid == "?":
                continue
            person = max(votes, key=votes.get)
            owner = next((k for k, v in names.items() if v == person), None)
            if owner is not None and owner != sid:
                try:
                    eng.merge_speakers(sid, owner)
                except RuntimeError:
                    actions["failed"] += 1
                    names[sid] = person  # the user gives up and names it
                actions["merge"] += 1
            else:
                names[sid] = person
                eng.rename_speaker(sid, person)
                actions["rename"] += 1
            done += 1
        # 2) the newest wrongly named lines
        for i in range(len(finals) - 1, -1, -1):
            if done >= budget:
                return
            if names.get(shown[i]) == truth[i] or shown[i] not in names:
                continue
            target = next((k for k, v in names.items() if v == truth[i]), None)
            f = finals[i]
            move_log.append({"dur": f["speech_t1"] - f["speech_t0"], "first_wrong": names.get(first[i]) != truth[i],
                             "flipped": flipped[i], "to_new": target is None, "age": state["t"] - f["speech_t1"],
                             "same_gender": (shown[i] in names) and names[shown[i]][0] == truth[i][0]})
            try:
                new_id = eng.move_segment(f["speech_t0"], f["speech_t1"], target)
            except RuntimeError:
                actions["failed"] += 1
                new_id = ""
            if target is None and new_id:
                names[new_id] = truth[i]
                eng.rename_speaker(new_id, truth[i])
            actions["move"] += 1
            if state["t"] >= pcm.size / sr * 2 / 3:
                actions["move_last_third"] += 1
            done += 1
        snap()

    try:
        step = 1600
        next_look = react
        for i in range(0, pcm.size, step):
            eng.push_pcm(pcm[i: i + step])
            state["t"] = (i + step) / sr
            if user != "none" and state["t"] >= next_look:
                eng.drain() if hasattr(eng, "drain") else None
                look()
                next_look += react
        eng.flush()
    finally:
        eng.close()
    dur_total = pcm.size / sr
    # no user: the best names a user could give at the end (majority)
    if user == "none":
        votes: dict[str, dict[str, float]] = {}
        for i, f in enumerate(finals):
            votes.setdefault(shown[i], {}).setdefault(truth[i], 0.0)
            votes[shown[i]][truth[i]] += f["speech_t1"] - f["speech_t0"]
        best = {h: max(v, key=v.get) for h, v in votes.items()}
        snaps[:] = [(t, lab, best) for t, lab, _ in snaps]
    dur = [f["speech_t1"] - f["speech_t0"] for f in finals]
    ok = tot = ok3 = tot3 = 0.0
    for k, (t, lab, nm) in enumerate(snaps):
        t_next = snaps[k + 1][0] if k + 1 < len(snaps) else dur_total
        w = max(0.0, t_next - t)
        for i, l in enumerate(lab):
            good = nm.get(l) == truth[i]
            ok += w * dur[i] * good
            tot += w * dur[i]
            if finals[i]["speech_t0"] >= dur_total * 2 / 3:  # lines of the last third
                ok3 += w * dur[i] * good
                tot3 += w * dur[i]
    # the final transcript (end-of-meeting relabel, the user's names)
    final_names = dict(snaps[-1][2]) if snaps else {}
    fin_ok = sum(d for i, d in enumerate(dur)
                 if final_names.get(apply_relabel(finals[i]["speech_t0"], finals[i]["speech_t1"],
                                                  finals[i].get("spk_id") or "?", final_rows)) == truth[i])
    # lines whose first shown name was wrong (what the user had to notice)
    return {"variant": vname, "file": f"{wav.parent.name}/{wav.stem}", "sec": dur_total,
            "ok": ok, "tot": tot, "ok3": ok3, "tot3": tot3, "fin_ok": fin_ok, "fin_tot": sum(dur),
            "finals": len(finals), "move_log": move_log, **actions}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", action="append", type=Path, required=True)
    ap.add_argument("--variants", default="default=", help="name=k=v,k=v;name2=...")
    ap.add_argument("--config", default="configs/asr_diarization.json")
    ap.add_argument("--user", default="all", help="none | all | both | ask (diarization_deferred: answer the engine's questions)")
    ap.add_argument("--react", type=float, default=10.0, help="seconds of audio between two looks")
    ap.add_argument("--budget", type=int, default=1, help="actions per look")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--enroll", type=float, default=0.0, help="enroll every speaker with this many seconds first")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    variants = []
    for part in a.variants.split(";"):
        name, _, kv = part.partition("=")
        variants.append((name, ";".join(x for x in kv.split(",") if x)))
    users = ["none", "all"] if a.user == "both" else [a.user]
    wavs = sorted(w for d in a.dir for w in d.glob("meet*.wav"))
    jobs = [(str(w), f"{v}/{u}", o, a.config, u, a.react, a.budget, a.enroll) for v, o in variants for u in users for w in wavs]
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(run_one, jobs))
    out = {}
    for name in dict.fromkeys(r["variant"] for r in rows):
        rs = [r for r in rows if r["variant"] == name]
        mins = sum(r["sec"] for r in rs) / 60
        s = {
            "files": len(rs),
            "seen_acc": sum(r["ok"] for r in rs) / sum(r["tot"] for r in rs),
            "seen_acc_last_third": sum(r["ok3"] for r in rs) / max(1e-9, sum(r["tot3"] for r in rs)),
            "final_acc": sum(r["fin_ok"] for r in rs) / sum(r["fin_tot"] for r in rs),
            "actions_per_min": sum(r["rename"] + r["merge"] + r["move"] + r["ask"] for r in rs) / mins,
            "asks_per_min": sum(r["ask"] for r in rs) / mins,
            "moves_per_min": sum(r["move"] for r in rs) / mins,
            "renames": sum(r["rename"] for r in rs), "merges": sum(r["merge"] for r in rs),
            "moves": sum(r["move"] for r in rs), "failed": sum(r["failed"] for r in rs),
            "moves_per_min_last_third": sum(r["move_last_third"] for r in rs) / (mins / 3),
        }
        out[name] = s
        print(name, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()}), flush=True)
    if a.out:
        a.out.write_text(json.dumps({"summary": out, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
