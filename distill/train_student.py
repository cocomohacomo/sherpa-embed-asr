#!/usr/bin/env python3
"""Distil the teacher labels into LFM2.5-230M (full fine-tune, docs/COLAB_DISTILL.md).

Each kept row of teacher_label.py becomes a prompt-completion pair: the
prompt is exactly what scripts/eval_seibunka.py sends (system + few-shot +
input), the completion is the teacher's sentence; loss is on the completion
only. 230M parameters train in fp32 on a free T4 (~4 GB with AdamW).

Checkpoints go to ``--out`` (put it on Drive); a rerun resumes from the last
one, so a runtime disconnect loses at most ``--save-steps`` steps. The final
model is saved to ``<out>/final`` for export_gguf.sh.

    python distill/train_student.py --labels $DISTILL_DIR/labels.jsonl --out $DISTILL_DIR/student
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_messages, read_jsonl  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", default="LiquidAI/LFM2.5-230M")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--keep-unchanged", type=float, default=1.0,
                    help="fraction of rows where the teacher changed nothing to keep (teaches 'leave it')")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    rng = random.Random(a.seed)
    rows, seen = [], set()
    for p in a.labels:
        for r in read_jsonl(p):
            if r.get("guard") is not None or r["src"] in seen:
                continue
            if r["out"] == r["src"] and rng.random() > a.keep_unchanged:
                continue
            seen.add(r["src"])
            rows.append({"prompt": build_messages(r["src"]),
                         "completion": [{"role": "assistant", "content": r["out"]}]})
    if len(rows) < 20:
        print(f"only {len(rows)} usable rows; label more first", file=sys.stderr)
        return 2
    rng.shuffle(rows)
    nval = max(1, int(len(rows) * a.val_frac))
    train, val = Dataset.from_list(rows[nval:]), Dataset.from_list(rows[:nval])
    print(f"train {len(train)}  val {len(val)}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()  # T4: no -> fp32
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16 if bf16 else torch.float32)

    a.out.mkdir(parents=True, exist_ok=True)
    cfg = SFTConfig(
        output_dir=str(a.out), num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum, lr_scheduler_type="cosine", warmup_ratio=0.03,
        logging_steps=20, eval_strategy="steps", eval_steps=a.save_steps,
        save_strategy="steps", save_steps=a.save_steps, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        bf16=bf16, max_length=1024, completion_only_loss=True, report_to="none", seed=a.seed,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train, eval_dataset=val, processing_class=tok)
    resume = any(a.out.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume or None)
    final = a.out / "final"
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))
    print(f"saved {final}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
