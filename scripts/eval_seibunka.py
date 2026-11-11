#!/usr/bin/env python3
"""正文化 (spoken -> written text) by LFM2.5, separate from the ASR (docs/SEIBUNKA.md).

Input: the engine's finals per utterance (eval_engine_correction.py rows,
punctuated, interjections and kana spellings as spoken). Target: the corpus
text, which is written style (JVNV omits interjections and uses standard
kanji; ReazonSpeech is broadcast subtitles). Per model and prompt:

* CER of the output against the reference (punctuation removed): lower =
  closer to the written text;
* rewrite rate: outputs changing > 30 % of the characters of the input, and
  outputs whose kana reading drifts > 25 % (a rewrite the speaker did not
  say — 正文化 must keep the content);
* guarded CER: the output is kept only when it passes both guards, else the
  input stays (what a product would ship);
* latency per sentence (generation, --threads).

    python scripts/eval_seibunka.py --models 230m-ja,350m,1.2b --threads 4
    python scripts/eval_seibunka.py --models 230m-ja,student --prompts narrow \
        --model-path student=models/lfm/LFM2.5-230M-distill-ja-Q8_0.gguf
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
MODELS = {
    "230m-ja": REPO / "models/lfm/LFM2.5-230M-ja-Q8_0.gguf",
    "350m": REPO / "models/lfm/LFM2.5-350M-Q4_K_M.gguf",
    "1.2b": REPO / "models/lfm/LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
}
SYSTEM = {
    # the product prompt (polish.py STAGE_NORMALIZE)
    "product": ("あなたは日本語音声認識の正文化担当です。話し言葉を読みやすい書き言葉に整え、句読点・漢字仮名遣い・"
                "敬体/常体の揺れを整えます。話者の意図と事実・固有名詞は変えず、正文化後の本文だけを出力し、"
                "説明は書かないでください。"),
    # narrower: what the written references differ in
    "narrow": ("あなたは日本語の書き起こしの整文担当です。次の3つだけを行います。"
               "1) 文頭の感動詞・フィラー（えっ、ああ、うわ、えー、あのー 等）を削除する。"
               "2) ひらがなで書かれた語を一般的な漢字表記にする（ほんとう→本当、きょう→今日）。"
               "3) 句読点を整える。それ以外の語は1文字も変えず、整えた文だけを出力します。"),
}
FEW_SHOT = [
    ("えっほんとうにきょう来るの？", "本当に今日来るの？"),
    ("うわ、このへやはすごくきれいだね。", "この部屋はすごくきれいだね。"),
    ("えーと、会議は、三時からです。", "会議は3時からです。"),
]


def main() -> int:
    from llama_cpp import Llama

    from eval_context_correction import edit_distance, reading
    from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="230m-ja,350m,1.2b")
    ap.add_argument("--prompts", default="product,narrow")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--count", type=int, default=0, help="first N utterances per corpus (0 = all)")
    ap.add_argument("--model-path", action="append", default=[], metavar="NAME=GGUF",
                    help="add a model (e.g. a distilled student, docs/COLAB_DISTILL.md); name it in --models")
    a = ap.parse_args()
    for spec in a.model_path:
        name, _, path = spec.partition("=")
        MODELS[name] = Path(path)
    corpora = {}
    for tag, path in (("jvnv", ".cache/ctxcorr/engine_jvnv.json"), ("reazon", ".cache/ctxcorr/engine_reazon_gate.json")):
        rows = [r for r in json.loads((REPO / path).read_text(encoding="utf-8"))["rows"] if r["before"].strip()]
        corpora[tag] = rows[: a.count] if a.count else rows

    def cer(refs, hyps) -> float:
        e = n = 0
        for r, h in zip(refs, hyps):
            o = character_error_ops(normalize_for_cer(r), normalize_for_cer(h))
            e += o.sub + o.ins + o.delete
            n += o.ref_chars
        return round(e / max(1, n), 4)

    report = {}
    for tag, rows in corpora.items():
        report[tag] = {"input": cer([r["ref"] for r in rows], [r["before"] for r in rows])}
    for mname in a.models.split(","):
        llm = Llama(model_path=str(MODELS[mname]), n_ctx=2048, n_threads=a.threads, n_threads_batch=a.threads,
                    verbose=False)
        for pname in a.prompts.split(","):
            for tag, rows in corpora.items():
                outs, wall, toks = [], 0.0, 0
                for r in rows:
                    msgs = [{"role": "system", "content": SYSTEM[pname]}]
                    for q, ans in FEW_SHOT:
                        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]
                    msgs.append({"role": "user", "content": r["before"]})
                    t0 = time.perf_counter()
                    res = llm.create_chat_completion(messages=msgs, temperature=0.0,
                                                     max_tokens=2 * len(r["before"]) + 16)
                    wall += time.perf_counter() - t0
                    toks += res["usage"]["completion_tokens"]
                    out = (res["choices"][0]["message"]["content"] or "").strip().split("\n")[0].strip()
                    outs.append(out)
                refs = [r["ref"] for r in rows]
                ins = [r["before"] for r in rows]
                big = drift = 0
                guarded = []
                for i, o in zip(ins, outs):
                    ni, no = normalize_for_cer(i), normalize_for_cer(o)
                    b = edit_distance(ni, no) > 0.30 * max(1, len(ni))
                    ri, ro = reading(ni), reading(no)
                    d = edit_distance(ri, ro) > 0.25 * max(1, len(ri))
                    big += b
                    drift += d
                    guarded.append(i if (b or d or not no) else o)
                key = f"{mname}/{pname}"
                report[tag][key] = {"cer": cer(refs, outs), "cer_guarded": cer(refs, guarded),
                                    "rewrite>30%": round(big / len(rows), 3), "reading_drift": round(drift / len(rows), 3),
                                    "sec_per_sentence": round(wall / len(rows), 3),
                                    "tok_per_sec": round(toks / max(1e-9, wall), 1),
                                    "examples": [[i, o] for i, o in zip(ins[:4], outs[:4])]}
                print(tag, key, json.dumps({k: v for k, v in report[tag][key].items() if k != "examples"},
                                           ensure_ascii=False), flush=True)
        del llm
    out = REPO / ".cache" / "ctxcorr" / "seibunka.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({t: report[t]["input"] for t in report}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
