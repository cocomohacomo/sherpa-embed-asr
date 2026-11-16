#!/usr/bin/env python3
"""Homophone choices with a simulated user (docs/HOMOPHONE.md).

The finals saved by ``scripts/eval_engine_correction.py --out`` (text before
正文化 + reference per utterance) go through the C++ text core
(``sherpa_embed_asr.textcore.TextCore``) as one session per corpus. After
each final the "user" answers its pending choices [a/b/other]: the option
that brings the final closest to the reference (the current text when none
is closer). The picks become evidence; the core estimates every pending
point again and decides the ones above the threshold itself.

Reported: questions per 1,000 characters, how many the user changed, how
many points the re-estimate decided and how many of those were right, the
CER after 正文化 alone / with the user's picks / with picks + re-estimate,
and the text core's time per final.

    python scripts/eval_engine_correction.py --corpus .cache/eval/jvnv --count 150 \\
        --options correction_suggest=0 --out .cache/eval_gate/sb_new_jvnv.json
    python scripts/eval_homophone_choices.py --rows .cache/eval_gate/sb_new_jvnv.json --rows .cache/eval_gate/sb_new_reazon.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", action="append", type=Path, default=[])
    ap.add_argument("--sessions", action="append", type=Path, default=[],
                    help="finals of whole sessions (scripts/eval_punct_replay.py collect): all sessions of a file "
                         "form one meeting; the user picks the spelling the session's reference uses there")
    ap.add_argument("--options", default="", help="text core options, e.g. homophone_confirm_prob=0.95")
    ap.add_argument("--no-user", action="store_true", help="nobody answers (正文化 alone)")
    ap.add_argument("--show", type=int, default=0, help="print this many answered questions")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer
    from sherpa_embed_asr.textcore import TextCore

    def err(ref: str, hyp: str) -> int:
        r, h = normalize_for_cer(ref), normalize_for_cer(hyp)
        return character_error_ops(r, h).distance if r != h else 0

    def in_ref(ref: str, text: str, at: int, opt: str, n: int) -> bool:
        """opt with a character of the final's context on a side stands in the reference."""
        r = normalize_for_cer(ref)
        left, right = normalize_for_cer(text[:at])[-1:], normalize_for_cer(text[at + n:])[:1]
        o = normalize_for_cer(opt)
        return bool(o) and ((left + o in r and left != "") or (o + right in r and right != ""))

    res = {}
    for path in [*a.rows, *a.sessions]:
        whole = path in a.sessions
        if whole:
            rows = [{"after": f["text"], "ref": ses["ref"], "normalized": ""}
                    for ses in json.loads(path.read_text(encoding="utf-8")) for f in ses["finals"]]
        else:
            rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        core = TextCore(REPO, a.options)
        ref_of: dict[int, str] = {}
        base: dict[int, str] = {}       # 正文化 alone
        user_only: dict[int, str] = {}  # + the user's picks (no re-estimate)
        st = {"questions": 0, "user_changed": 0, "auto": 0, "auto_right": 0, "auto_wrong": 0}
        shown = 0
        t_norm = 0.0
        for r in rows:
            t0 = time.perf_counter()
            n = core.normalize(r["after"])
            t_norm += time.perf_counter() - t0
            fid = n["final"]
            ref_of[fid] = r["ref"]
            base[fid] = user_only[fid] = n["text"]
            # points the session's evidence decided on arrival (base: what 正文化 alone gave)
            base[fid] = r["normalized"] if r.get("normalized") else n["text"]
            if a.no_user:
                continue
            for c in n["choices"]:
                cur = core.final(fid)
                # the choice's place may have moved: take it from the pending list
                live = next((p for p in core.pending() if p["id"] == c["id"]), None)
                if live is None:
                    continue  # decided meanwhile by the re-estimate
                st["questions"] += 1
                best, best_e = live["current"], err(r["ref"], cur) if not whole else 0
                if whole:
                    if not in_ref(r["ref"], cur, live["at"], live["current"], live["len"]):
                        best = next((o["text"] for o in live["options"]
                                     if in_ref(r["ref"], cur, live["at"], o["text"], live["len"])), live["current"])
                for o in live["options"] if not whole else []:
                    t = cur[: live["at"]] + o["text"] + cur[live["at"] + live["len"]:]
                    e = err(r["ref"], t)
                    if e < best_e:
                        best, best_e = o["text"], e
                st["user_changed"] += best != live["current"]
                if shown < a.show:
                    shown += 1
                    print("  Q", core.final(fid, True), "→", best)
                before_user = user_only[fid]
                for u in core.choose(live["id"], best):
                    if u["by"] == "user":
                        user_only[u["final"]] = u["text"] if u["final"] == fid and len(u["choices"]) == 1 else before_user
                        if u["final"] == fid and len(u["choices"]) > 1:  # the same final also got auto decisions
                            cur2 = before_user
                            user_only[fid] = cur2[: live["at"]] + best + cur2[live["at"] + live["len"]:]
                    n_auto = len(u["choices"]) - (1 if u["by"] == "user" else 0)
                    if n_auto and whole:
                        st["auto"] += n_auto
                        ok = all(any(in_ref(ref_of[u["final"]], u["text"], k, w, len(w)) for k in range(len(u["text"]))
                                     if u["text"].startswith(w, k)) for w in [best])
                        st["auto_right"] += ok
                        st["auto_wrong"] += not ok
                        if shown < a.show + 8:
                            shown += 1
                            print("  auto", u["before"][:44], "→", u["text"][:44])
                    elif n_auto:
                        st["auto"] += n_auto
                        e0, e1 = err(ref_of[u["final"]], u["before"]), err(ref_of[u["final"]], u["text"])
                        if u["by"] == "user":  # the pick itself is in this update: compare with the pick alone
                            e0 = err(ref_of[u["final"]], user_only[fid])
                        st["auto_right"] += e1 < e0
                        st["auto_wrong"] += e1 > e0
                        if shown < a.show + 5:
                            print("  auto", u["before"][:40], "→", u["text"][:40])
        final = {fid: core.final(fid) for fid in ref_of}
        if whole:
            chars = sum(len(normalize_for_cer(t)) for t in final.values())
            s = {"finals": len(rows), **st, "questions_per_1k_chars": round(1000 * st["questions"] / chars, 2),
                 "still_pending": len(core.pending()), "ms_per_final": round(1000 * t_norm / len(rows), 3)}
        else:
            chars = sum(len(normalize_for_cer(r)) for r in ref_of.values())
            cer = lambda texts: sum(err(ref_of[f], texts[f]) for f in ref_of) / chars  # noqa: E731
            s = {"finals": len(rows), **st,
                 "questions_per_1k_chars": round(1000 * st["questions"] / chars, 2),
                 "cer_seibunka": round(cer(base), 4), "cer_user_picks": round(cer(user_only), 4),
                 "cer_dynamic": round(cer(final), 4), "still_pending": len(core.pending()),
                 "ms_per_final": round(1000 * t_norm / len(rows), 3)}
        res[path.stem] = s
        print(path.stem, json.dumps(s, ensure_ascii=False), flush=True)
        core.close()
    if a.out:
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
