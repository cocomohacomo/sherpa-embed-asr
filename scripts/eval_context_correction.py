#!/usr/bin/env python3
"""Post-hoc context correction with a small LLM (LFM2.5-230M), off the ASR path.

docs/CONTEXT_CORRECTION.md. The ASR (Zipformer, as in the product) decodes
each utterance first; a separate stage then

1. **detects** suspicious characters — ASR token log-prob, LM surprisal of the
   recognized text under LFM2.5 (one forward pass, no generation), or both;
2. **corrects** — LFM2.5 rewrites the sentence (``full``) or only the marked
   spans (``span``); a rewrite is kept only when its kana reading stays close
   to the recognized reading (it cannot hear the audio, so a reading that
   drifts is a hallucination) and the length is about the same.

Reports detection AUROC / precision / recall against the reference, the CER
before / after per method, how many utterances were changed (fixed / broken),
and the correction cost (wall per audio second, one thread) — it runs after
the final is out, so it does not add to the ASR RTF.

    python scripts/eval_context_correction.py --corpus .cache/eval/jvnv --tag jvnv --count 150
    python scripts/eval_context_correction.py --corpus .cache/reazon_gate --tag reazon --count 100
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
CACHE = REPO / ".cache" / "ctxcorr"
LFM = REPO / "models" / "lfm" / "LFM2.5-230M-Q8_0.gguf"  # --model overrides

SYSTEM = (
    "あなたは日本語音声認識の誤り訂正担当です。認識結果には同音異義語・聞き間違い・脱字が含まれます。"
    "読み（発音）が同じか近い語への置き換えだけを行い、意味の追加・言い換え・要約・文の省略はしません。"
    "誤りが無ければそのまま返します。訂正後の文だけを出力します。"
)
FEW_SHOT = [
    ("今日は会議で新しい機格を説明します", "今日は会議で新しい企画を説明します"),
    ("駅前の書店で雑誌を買いました", "駅前の書店で雑誌を買いました"),
    ("来週の天気は回復に向かう見混みです", "来週の天気は回復に向かう見込みです"),
]
SPAN_NOTE = "【】で囲んだ部分が聞き取りの怪しい箇所です。そこだけを直し、【】は外して出力します。"


# ------------------------------------------------------------------ ASR ----
def decode_corpus(corpus: Path, tag: str, count: int) -> list[dict]:
    import sherpa_onnx as so

    from eval_noise_robustness import ZIP, load_corpus
    from sherpa_embed_asr.textpost import convert_numerals

    path = CACHE / f"{tag}_asr.json"
    if path.exists():
        rows = json.loads(path.read_text(encoding="utf-8"))
        if len(rows) >= count:
            return rows[:count]
    utts, _ = load_corpus(corpus, count)
    rec = so.OfflineRecognizer.from_transducer(
        encoder=str(ZIP / "encoder-epoch-99-avg-1.int8.onnx"), decoder=str(ZIP / "decoder-epoch-99-avg-1.onnx"),
        joiner=str(ZIP / "joiner-epoch-99-avg-1.int8.onnx"), tokens=str(ZIP / "tokens.txt"), num_threads=2)
    rows = []
    pad = np.zeros(4800, dtype=np.float32)
    for u in utts:
        s = rec.create_stream()
        s.accept_waveform(16000, np.concatenate([pad, u["audio"], pad]))
        rec.decode_stream(s)
        r = s.result
        rows.append({"id": u["id"], "ref": u["text"], "hyp_raw": r.text,
                     "hyp": convert_numerals(r.text, "digits"),
                     "tokens": list(r.tokens), "logprobs": [float(x) for x in r.ys_log_probs],
                     "audio_sec": u["audio"].size / 16000})
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


# ------------------------------------------------------------- helpers -----
_KAKASI = None


def reading(text: str) -> str:
    global _KAKASI
    if _KAKASI is None:
        import pykakasi

        _KAKASI = pykakasi.kakasi()
    return "".join(x["hira"] for x in _KAKASI.convert(text))


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_errors(ref: str, hyp: str) -> list[int]:
    """1 per hyp char that is not an exact match in an edit alignment."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    err = [1] * m
    i, j = n, m
    while i > 0 and j > 0:
        if d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            err[j - 1] = 0 if ref[i - 1] == hyp[j - 1] else 1
            i, j = i - 1, j - 1
        elif d[i, j] == d[i, j - 1] + 1:
            j -= 1
        else:
            i -= 1
    return err


def auroc(score: np.ndarray, pos: np.ndarray) -> float:
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(len(score))
    p = pos.sum()
    n = len(pos) - p
    return float((ranks[pos].sum() - p * (p - 1) / 2) / max(1, p * n))


# ----------------------------------------------------------------- LLM -----
class Lfm:
    def __init__(self, threads: int, model: Path = LFM) -> None:
        from llama_cpp import Llama

        self.llm = Llama(model_path=str(model), n_ctx=2048, n_threads=threads, logits_all=True, verbose=False)

    def surprisal(self, text: str) -> list[float]:
        """-log p of every character's LM token (prefix-conditioned), per char of text."""
        bos = self.llm.tokenize(b"", add_bos=True)
        toks = self.llm.tokenize(text.encode("utf-8"), add_bos=False)
        self.llm.reset()
        self.llm.eval(bos + toks)
        logits = np.array(self.llm.scores[: len(bos) + len(toks)])
        per_char: list[float] = []
        pending = b""
        for k, t in enumerate(toks):
            row = logits[len(bos) + k - 1]
            m = row.max()
            lp = row[t] - (m + math.log(np.exp(row - m).sum()))
            pending += self.llm.detokenize([t])
            try:
                piece = pending.decode("utf-8")
            except UnicodeDecodeError:
                continue  # multi-byte char split across tokens: wait for the rest
            pending = b""
            per_char += [-float(lp)] * len(piece)
        return per_char[: len(text)] + [0.0] * max(0, len(text) - len(per_char))

    def correct(self, text: str, marked: str | None) -> str:
        msgs = [{"role": "system", "content": SYSTEM + (SPAN_NOTE if marked else "")}]
        for a, b in FEW_SHOT:
            msgs.append({"role": "user", "content": a})
            msgs.append({"role": "assistant", "content": b})
        msgs.append({"role": "user", "content": marked or text})
        r = self.llm.create_chat_completion(messages=msgs, max_tokens=max(32, 2 * len(text)), temperature=0.0)
        out = (r["choices"][0]["message"]["content"] or "").strip().splitlines()
        return (out[0] if out else "").replace("【", "").replace("】", "").strip()


def accept(hyp: str, cand: str, max_read: float, max_len: float) -> bool:
    """Keep a rewrite only when it sounds like what was recognized."""
    if not cand or cand == hyp:
        return False
    if abs(len(cand) - len(hyp)) > max_len * max(1, len(hyp)):
        return False
    rh, rc = reading(hyp), reading(cand)
    return edit_distance(rh, rc) <= max_read * max(1, len(rh))


# ---------------------------------------------------------------- main -----
def main() -> int:
    from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer

    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--model", type=Path, default=LFM, help="GGUF of the corrector LLM")
    ap.add_argument("--flag-share", type=float, default=0.10, help="share of chars marked by the detector (span mode)")
    ap.add_argument("--max-read", type=float, default=0.25, help="max kana edit distance / reading length")
    ap.add_argument("--max-len", type=float, default=0.15)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    rows = decode_corpus(a.corpus, a.tag, a.count)
    lfm = Lfm(a.threads, a.model)
    audio = sum(r["audio_sec"] for r in rows)

    # ---- detection (chars of the normalized hypothesis) ----
    asr_s, lm_s, err = [], [], []
    t_det = 0.0
    for r in rows:
        chars, lps = [], []
        for tok, lp in zip(r["tokens"], r["logprobs"]):
            for ch in tok:
                if normalize_for_cer(ch):
                    chars.append(normalize_for_cer(ch))
                    lps.append(lp)
        hyp = "".join(chars)
        t0 = time.perf_counter()
        sur = lfm.surprisal(hyp) if hyp else []
        t_det += time.perf_counter() - t0
        r["_chars"], r["_lp"], r["_sur"] = hyp, lps, sur
        e = char_errors(normalize_for_cer(r["ref"]), hyp)
        asr_s += [-x for x in lps]
        lm_s += sur
        err += e
    asr_s, lm_s, err = np.array(asr_s), np.array(lm_s), np.array(err, dtype=bool)

    def ranks(x: np.ndarray) -> np.ndarray:
        o = np.argsort(x)
        r = np.empty(len(x))
        r[o] = np.arange(len(x))
        return r / max(1, len(x) - 1)

    comb = ranks(asr_s) + ranks(lm_s)
    det = {}
    for name, sc in (("asr_logprob", asr_s), ("lm_surprisal", lm_s), ("combined", comb)):
        th = np.quantile(sc, 1 - a.flag_share)
        f = sc >= th
        tp = int((f & err).sum())
        det[name] = {"auroc": round(auroc(sc, err), 3), "precision": round(tp / max(1, f.sum()), 3),
                     "recall": round(tp / max(1, err.sum()), 3)}
    th_comb = float(np.quantile(comb, 1 - a.flag_share))

    # ---- correction ----
    results = {"none": [r["hyp"] for r in rows]}
    stats = {}
    k = 0
    for mode in ("full", "span"):
        outs, t_cor, calls = [], 0.0, 0
        k = 0
        for r in rows:
            hyp = r["hyp"]
            n = len(r["_chars"])
            mask = comb[k:k + n] >= th_comb
            k += n
            if mode == "span" and not mask.any():
                outs.append(hyp)
                continue
            marked = None
            if mode == "span":
                # The mask is on the normalized characters; put the marks on the
                # recognized text itself (normalization drops ー, punctuation, …).
                flags, ni = [], 0
                for c in hyp:
                    if normalize_for_cer(c):
                        flags.append(bool(mask[ni]) if ni < len(mask) else False)
                        ni += 1
                    else:
                        flags.append(False)
                marked = "".join(f"【{c}】" if f else c for c, f in zip(hyp, flags)).replace("】【", "")
            t0 = time.perf_counter()
            cand = lfm.correct(hyp, marked)
            t_cor += time.perf_counter() - t0
            calls += 1
            outs.append(cand if accept(hyp, cand, a.max_read, a.max_len) else hyp)
        results[mode] = outs
        stats[mode] = {"llm_calls": calls, "rtf": round((t_cor + (t_det if mode == "span" else 0.0)) / audio, 4),
                       "sec_per_call": round(t_cor / max(1, calls), 3)}

    def cer(hyps: list[str]) -> float:
        e = c = 0
        for r, h in zip(rows, hyps):
            o = character_error_ops(r["ref"], h)
            e += o.sub + o.ins + o.delete
            c += o.ref_chars
        return e / max(1, c)

    report = {"tag": a.tag, "model": a.model.name, "utterances": len(rows), "audio_sec": round(audio, 1),
              "detection_flag_share": a.flag_share, "detection": det,
              "detection_rtf": round(t_det / audio, 4), "methods": {}}
    base = [character_error_ops(r["ref"], h) for r, h in zip(rows, results["none"])]
    for mode, hyps in results.items():
        changed = fixed = broken = 0
        for b0, r, h in zip(base, rows, hyps):
            if h == r["hyp"]:
                continue
            changed += 1
            o = character_error_ops(r["ref"], h)
            d = (o.sub + o.ins + o.delete) - (b0.sub + b0.ins + b0.delete)
            fixed += d < 0
            broken += d > 0
        report["methods"][mode] = {"cer": round(cer(hyps), 4), "changed": changed, "fixed": fixed,
                                   "broken": broken, **stats.get(mode, {})}
    examples = [{"ref": r["ref"], "asr": r["hyp"], "full": f, "span": s}
                for r, f, s in zip(rows, results["full"], results["span"]) if f != r["hyp"] or s != r["hyp"]][:12]
    report["examples"] = examples
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, ensure_ascii=False, indent=1))
    out = a.out or (REPO / ".cache" / "eval_gate" / f"ctxcorr_{a.tag}_{a.model.stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
