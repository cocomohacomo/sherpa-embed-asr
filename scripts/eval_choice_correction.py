#!/usr/bin/env python3
"""Context correction of finals by choice, not generation (docs/LFM_CORRECTION.md).

The LLM never writes the sentence. Per final:

1. **detect** — the whole recognized text goes through LFM2.5 once (prefill);
   per-character LM surprisal + ASR token log-prob mark suspicious spans;
2. **propose** — at each span LFM's next-token distribution (given the left
   context) gives a few candidate words (mask-predict, no free generation);
   user dictionary terms are candidates too (not in this corpus);
3. **hear** — the final's audio is decoded again with the candidates as
   hotwords (sherpa-onnx contextual biasing); only what the recognizer then
   actually outputs, and only inside the flagged spans, becomes an option —
   the LLM cannot hear, the ASR can;
4. **choose** — a Kev-style choice question over the whole sentence
   (options = recognized / re-decoded variants), answered by LFM sentence
   log-likelihood → probabilities. ``p >= --auto`` replaces the final,
   ``p >= --suggest`` becomes a suggestion for the user, else nothing.

Reports CER before / after for a sweep of ``--auto`` thresholds and the
suggestion counts.

    python scripts/eval_choice_correction.py --corpus .cache/eval/jvnv --tag jvnv --count 150
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
LFM = REPO / "models" / "lfm" / "LFM2.5-230M-ja-Q8_0.gguf"


def _is_ja(s: str) -> bool:
    return bool(s) and all("぀" <= c <= "ヿ" or "一" <= c <= "鿿" or c == "ー" for c in s)


class Lm:
    def __init__(self, path: Path, threads: int) -> None:
        import llama_cpp
        from llama_cpp import Llama

        # no repacked / AMX buffers: an onnxruntime int8 decode on this thread
        # reloads the AMX tile config and ggml's AMX kernels then compute garbage
        if not getattr(llama_cpp, "_sea_no_extra", False):
            orig = llama_cpp.llama_model_default_params

            def params():  # noqa: ANN202
                p = orig()
                p.use_extra_bufts = False
                return p

            llama_cpp.llama_model_default_params = params
            llama_cpp.llama.llama_cpp.llama_model_default_params = params
            llama_cpp._sea_no_extra = True

        self.llm = Llama(model_path=str(path), n_ctx=1024, n_threads=threads, logits_all=True, verbose=False)
        self.bos = self.llm.tokenize(b"", add_bos=True)

    def tok(self, s: str) -> list[int]:
        return self.llm.tokenize(s.encode("utf-8"), add_bos=False)

    def _run(self, toks: list[int]) -> np.ndarray:
        self.llm.reset()
        self.llm.eval(self.bos + toks)
        sc = np.array(self.llm.scores[: len(self.bos) + len(toks)], dtype=np.float64)
        m = sc.max(axis=1, keepdims=True)
        return sc - (m + np.log(np.exp(sc - m).sum(axis=1, keepdims=True)))  # log-softmax rows

    def loglik(self, s: str) -> float:
        toks = self.tok(s)
        lp = self._run(toks)
        return float(sum(lp[len(self.bos) + k - 1, t] for k, t in enumerate(toks)))

    def surprisal(self, s: str) -> list[float]:
        toks = self.tok(s)
        lp = self._run(toks)
        out: list[float] = []
        pending = b""
        for k, t in enumerate(toks):
            pending += self.llm.detokenize([t])
            try:
                piece = pending.decode("utf-8")
            except UnicodeDecodeError:
                continue
            pending = b""
            out += [-float(lp[len(self.bos) + k - 1, t])] * len(piece)
        return out[: len(s)] + [0.0] * max(0, len(s) - len(out))

    def propose(self, left: str, span: str, k: int) -> list[str]:
        """Candidate words for ``span`` given the left context (top-k next tokens, short greedy completion)."""
        toks = self.tok(left)
        lp = self._run(toks)[-1]
        out = []
        for t in np.argsort(-lp)[: 4 * k]:
            piece = self.llm.detokenize([int(t)]).decode("utf-8", errors="ignore")
            if not _is_ja(piece) or span.startswith(piece[: len(span)]):
                continue
            cand, ext = piece, [int(t)]
            while len(cand) < len(span) and len(ext) < 4:
                nxt = int(np.argmax(self._run(toks + ext)[-1]))
                p = self.llm.detokenize([nxt]).decode("utf-8", errors="ignore")
                if not _is_ja(p):
                    break
                ext.append(nxt)
                cand += p
            cand = cand[: len(span) + 1]
            if cand != span and cand not in out:
                out.append(cand)
            if len(out) >= k:
                break
        return out


def spans_of(flags: list[bool], max_len: int = 4) -> list[tuple[int, int]]:
    out, i = [], 0
    while i < len(flags):
        if flags[i]:
            j = i
            while j < len(flags) and flags[j] and j - i < max_len:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def diff_regions(a: str, b: str) -> list[tuple[int, int]]:
    """Regions of ``a`` (char ranges) that differ from ``b``."""
    import difflib

    return [(i1, i2) for tag, i1, i2, _j1, _j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
            if tag != "equal"]


def main() -> int:
    import sherpa_onnx as so

    from eval_context_correction import decode_corpus
    from eval_noise_robustness import ZIP, load_corpus
    from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer
    from sherpa_embed_asr.textpost import convert_numerals

    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--model", type=Path, default=LFM)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--flag-share", type=float, default=0.10)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--hotword-score", type=float, default=2.0)
    ap.add_argument("--slack", type=int, default=1, help="chars a change may reach outside a flagged span")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    rows = decode_corpus(a.corpus, a.tag, a.count)
    utts = {u["id"]: u for u in load_corpus(a.corpus, a.count)[0]}
    lm = Lm(a.model, a.threads)
    rec = so.OfflineRecognizer.from_transducer(
        encoder=str(ZIP / "encoder-epoch-99-avg-1.int8.onnx"), decoder=str(ZIP / "decoder-epoch-99-avg-1.onnx"),
        joiner=str(ZIP / "joiner-epoch-99-avg-1.int8.onnx"), tokens=str(ZIP / "tokens.txt"), num_threads=a.threads,
        decoding_method="modified_beam_search", max_active_paths=4, hotwords_score=a.hotword_score)
    pad = np.zeros(4800, dtype=np.float32)

    # ---- detection on the whole corpus (rank threshold like eval_context_correction) ----
    det = []
    for r in rows:
        chars, lps = [], []
        for tok, lp in zip(r["tokens"], r["logprobs"]):
            for ch in tok:
                if normalize_for_cer(ch):
                    chars.append(normalize_for_cer(ch))
                    lps.append(lp)
        hyp = "".join(chars)
        det.append((hyp, np.array(lps), np.array(lm.surprisal(hyp) if hyp else [])))
    allasr = np.concatenate([-d[1] for d in det if len(d[1])])
    allsur = np.concatenate([d[2] for d in det if len(d[2])])
    q = 1 - a.flag_share
    th_asr, th_sur = np.quantile(allasr, q), np.quantile(allsur, q)

    t_lm = t_asr = 0.0
    items = []
    for r, (hyp, lps, sur) in zip(rows, det):
        ref = normalize_for_cer(r["ref"])
        if not hyp or r["id"] not in utts:
            continue
        flags = list((-lps >= th_asr) | ((sur >= th_sur) & (-lps >= np.quantile(allasr, 0.5))))
        spans = spans_of(flags)
        item = {"id": r["id"], "ref": ref, "hyp": hyp, "spans": spans, "options": [], "probs": []}
        if spans:
            t0 = time.perf_counter()
            cands = []
            for s, e in spans:
                cands += lm.propose(hyp[:s], hyp[s:e], a.topk)
            t_lm += time.perf_counter() - t0
            if cands:
                hot = "\n".join(f"{c} :{a.hotword_score}" for c in dict.fromkeys(cands))
                t0 = time.perf_counter()
                st = rec.create_stream(hotwords=hot)
                st.accept_waveform(16000, np.concatenate([pad, utts[r["id"]]["audio"], pad]))
                rec.decode_stream(st)
                t_asr += time.perf_counter() - t0
                alt = normalize_for_cer(convert_numerals(st.result.text, "digits"))
                regions = diff_regions(hyp, alt)
                inside = all(any(s - a.slack <= i1 and i2 <= e + a.slack for s, e in spans) for i1, i2 in regions)
                if alt and alt != hyp and inside:
                    t0 = time.perf_counter()
                    ll = np.array([lm.loglik(hyp), lm.loglik(alt)])
                    t_lm += time.perf_counter() - t0
                    p = np.exp(ll - ll.max())
                    item["options"], item["probs"] = [hyp, alt], list(p / p.sum())
        items.append(item)

    def cer(texts: list[str]) -> float:
        e = n = 0
        for it, h in zip(items, texts):
            o = character_error_ops(it["ref"], h)
            e += o.sub + o.ins + o.delete
            n += o.ref_chars
        return e / max(1, n)

    base = cer([it["hyp"] for it in items])
    oracle = cer([min(it["options"] or [it["hyp"]],
                      key=lambda h: (lambda o: o.sub + o.ins + o.delete)(character_error_ops(it["ref"], h)))
                  for it in items])
    audio = sum(r["audio_sec"] for r in rows)
    sweep = []
    for tau in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        out, fixed, broken, changed = [], 0, 0, 0
        for it in items:
            h = it["hyp"]
            if it["options"] and it["probs"][1] >= tau:
                h = it["options"][1]
                changed += 1
                d0 = character_error_ops(it["ref"], it["hyp"])
                d1 = character_error_ops(it["ref"], h)
                e0, e1 = d0.sub + d0.ins + d0.delete, d1.sub + d1.ins + d1.delete
                fixed += e1 < e0
                broken += e1 > e0
            out.append(h)
        sweep.append({"auto": tau, "cer": round(cer(out), 4), "changed": changed, "fixed": fixed, "broken": broken})
    report = {"tag": a.tag, "utterances": len(items), "flagged": sum(bool(it["spans"]) for it in items),
              "with_option": sum(bool(it["options"]) for it in items), "cer_base": round(base, 4),
              "cer_oracle": round(oracle, 4), "sweep": sweep,
              "lm_rtf": round(t_lm / audio, 4), "redecode_rtf": round(t_asr / audio, 4)}
    print(json.dumps(report, ensure_ascii=False, indent=1))
    out = a.out or (REPO / ".cache" / "ctxcorr" / f"choice_{a.tag}.json")
    out.write_text(json.dumps({"report": report, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
