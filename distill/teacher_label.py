#!/usr/bin/env python3
"""Teacher labels for 正文化 distillation (docs/COLAB_DISTILL.md).

Reads spoken-style sentences (ASR finals), asks a teacher for the constrained
正文化 (the "narrow" rules of scripts/eval_seibunka.py: drop leading fillers,
standard kanji spellings, punctuation; nothing else), checks every answer
with the eval's guard, and appends one JSON line per sentence:

    {"src": ..., "out": ..., "teacher": ..., "guard": null | "<reason>"}

Rows with ``guard`` set are kept for inspection; train_student.py skips them.
The output is append-only and resumable: sentences already in ``--out`` are
skipped, so a Colab disconnect costs at most one batch.

Teachers:
  claude-cli  ``claude -p`` (Claude Code CLI, API key or subscription token),
              ``--batch`` sentences per call as a JSON array.
  hf          a local transformers model on the GPU (``--hf-model``).

    python distill/teacher_label.py --input data.txt --out $DISTILL_DIR/labels.jsonl --teacher claude-cli
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import guard, prompt_parts, read_inputs, read_jsonl  # noqa: E402

TEACHER_RULES = (
    "あなたは日本語音声認識の書き起こしを整文する教師です。入力は JSON 配列の文字列です。"
    "各文に次の3つだけを行います。"
    "1) 文頭の感動詞・フィラー（えっ、ああ、うわ、えー、あのー 等）を削除する。"
    "2) ひらがなで書かれた語を一般的な漢字表記にする（ほんとう→本当、きょう→今日）。数は算用数字にしてよい。"
    "3) 句読点を整える。"
    "それ以外の語は1文字も変えません。語順を変えない、言っていない語を足さない、返事をしない。"
    "直す所がなければ入力をそのまま返します。"
    "出力は入力と同じ長さ・同じ順序の JSON 配列（文字列のみ）だけで、説明やコードブロックは書きません。"
)


def claude_batch(texts: list[str], model: str | None, timeout: int) -> list[str]:
    _, shots = prompt_parts()
    example = ("例: 入力 " + json.dumps([q for q, _ in shots], ensure_ascii=False)
               + " → 出力 " + json.dumps([a for _, a in shots], ensure_ascii=False))
    cmd = ["claude", "-p", json.dumps(texts, ensure_ascii=False),
           "--system-prompt", TEACHER_RULES + "\n" + example,
           "--output-format", "json", "--tools", "", "--strict-mcp-config",
           "--no-session-persistence"]
    if model:
        cmd += ["--model", model]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(f"claude exited {res.returncode}: {res.stderr.strip()[:500] or res.stdout[:500]}")
    env = json.loads(res.stdout)
    if env.get("is_error"):
        raise RuntimeError(f"claude error: {str(env.get('result'))[:500]}")
    body = env.get("result", "")
    m = re.search(r"\[.*\]", body, re.S)
    outs = json.loads(m.group(0)) if m else None
    if not isinstance(outs, list) or len(outs) != len(texts):
        raise RuntimeError(f"bad answer shape ({len(texts)} in): {body[:300]}")
    return [str(o).strip() for o in outs]


class HfTeacher:
    def __init__(self, name: str, load_4bit: bool):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"device_map": "auto", "torch_dtype": torch.float16}
        if load_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(name, **kw).eval()

    def __call__(self, texts: list[str]) -> list[str]:
        import torch

        system, shots = prompt_parts()
        chats = []
        for t in texts:
            msgs = [{"role": "system", "content": system}]
            for q, a in shots:
                msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
            msgs.append({"role": "user", "content": t})
            chats.append(self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        enc = self.tok(chats, return_tensors="pt", padding=True).to(self.model.device)
        with torch.no_grad():
            gen = self.model.generate(**enc, max_new_tokens=2 * max(len(t) for t in texts) + 16,
                                      do_sample=False, pad_token_id=self.tok.pad_token_id)
        outs = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return [(o.strip().split("\n") or [""])[0].strip() for o in outs]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, nargs="+", required=True, help=".txt / .jsonl / engine rows .json")
    ap.add_argument("--out", type=Path, required=True, help="append-only JSONL (put it on Drive)")
    ap.add_argument("--exclude", type=Path, nargs="*", default=[],
                    help="evaluation inputs to keep out of the training data (same formats)")
    ap.add_argument("--teacher", choices=["claude-cli", "hf"], default="claude-cli")
    ap.add_argument("--model", default=None, help="claude-cli: --model for claude (e.g. opus, sonnet)")
    ap.add_argument("--hf-model", default="LiquidAI/LFM2.5-2.6B")
    ap.add_argument("--hf-4bit", action="store_true")
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="stop after N new sentences (0 = all)")
    ap.add_argument("--timeout", type=int, default=300)
    a = ap.parse_args()

    excl = {t.strip() for p in a.exclude for t in read_inputs(p)}
    done = {r["src"] for r in read_jsonl(a.out)}
    todo, seen = [], set()
    for p in a.input:
        for t in read_inputs(p):
            t = t.strip()
            if t and t not in done and t not in excl and t not in seen:
                seen.add(t)
                todo.append(t)
    if a.limit:
        todo = todo[: a.limit]
    print(f"labelled already {len(done)}, excluded {len(excl)}, to do {len(todo)}", flush=True)
    if not todo:
        return 0

    if a.teacher == "hf":
        hf = HfTeacher(a.hf_model, a.hf_4bit)
        label, tag = hf, f"hf:{a.hf_model}"
    else:
        label, tag = (lambda xs: claude_batch(xs, a.model, a.timeout)), f"claude-cli:{a.model or 'default'}"

    a.out.parent.mkdir(parents=True, exist_ok=True)
    kept = n = 0
    t0 = time.time()
    with a.out.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), a.batch):
            chunk = todo[i: i + a.batch]
            for attempt in range(4):
                try:
                    outs = label(chunk)
                    break
                except Exception as e:  # rate limit, bad JSON, timeout: back off, then halve the batch
                    print(f"  batch {i}: {e}", file=sys.stderr, flush=True)
                    time.sleep(5 * 2 ** attempt)
                    if attempt == 2 and len(chunk) > 1:
                        chunk = chunk[: len(chunk) // 2]
            else:
                print(f"  batch {i}: skipped after retries", file=sys.stderr, flush=True)
                continue
            for src, out in zip(chunk, outs):
                g = guard(src, out)
                kept += g is None
                n += 1
                f.write(json.dumps({"src": src, "out": out, "teacher": tag, "guard": g}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{n}/{len(todo)} kept {kept} ({kept / max(1, n):.0%})  {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
