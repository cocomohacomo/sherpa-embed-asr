#!/usr/bin/env python3
"""Shrink an LFM2 GGUF to a Japanese vocabulary (docs/LFM_INT4_ONNX_STUDY.md §4).

The input of the corrector is always Japanese ASR text, so most of the
65,536-entry multilingual vocabulary (and its rows in the tied
embedding / LM head, ~29% of the weights) is never used. Kept:

* control and user-defined tokens (chat template, BOS/EOS, ...);
* the 256 single-byte tokens, so any text still tokenizes (byte fallback);
* tokens whose text is kana / kanji / CJK or full-width punctuation /
  digits, plus short ASCII pieces (``--ascii-max`` characters);
* fragments of multi-byte characters (byte-level BPE pieces, up to 3 bytes);
* closure under the BPE merges: the two parts of every kept token's merge.

Merges are kept only when both parts and the result survive, so the BPE
stops at kept pieces. Rows of ``token_embd.weight`` are sliced (Q8_0 rows are
independent blocks); token ids are renumbered in their original order.

    python scripts/prune_lfm_vocab.py models/lfm/LFM2.5-230M-Q8_0.gguf models/lfm/LFM2.5-230M-ja-Q8_0.gguf
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

JA = re.compile(r"^[　-〿぀-ヿㇰ-ㇿ㐀-䶿一-鿿豈-﫿！-￯0-9０-９ー・…‥〜～]+$")
ASCII = re.compile(r"^[\x21-\x7e]+$")


def _byte_decoder() -> dict[str, int]:
    """GPT-2 byte-level BPE: printable stand-in character -> byte."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def keep_token(raw: bytes, ascii_max: int) -> bool:
    if len(raw) == 1:
        return True
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return len(raw) <= 3 and all(b >= 0x80 for b in raw)  # piece of a multi-byte char
    body = text[1:] if text.startswith(" ") else text
    if not body:
        return True
    if JA.match(body):
        return True
    return bool(ASCII.match(body)) and len(body) <= ascii_max


def main() -> int:
    import gguf

    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--ascii-max", type=int, default=3)
    a = ap.parse_args()

    r = gguf.GGUFReader(str(a.src))
    arch = r.fields["general.architecture"].contents()
    toks: list[str] = r.fields["tokenizer.ggml.tokens"].contents()
    types: list[int] = r.fields["tokenizer.ggml.token_type"].contents()
    merges: list[str] = r.fields["tokenizer.ggml.merges"].contents()
    dec = _byte_decoder()
    raw = [bytes(dec.get(c, 0) for c in t) if ty == 1 else t.encode() for t, ty in zip(toks, types)]
    index = {t: i for i, t in enumerate(toks)}

    keep = np.zeros(len(toks), dtype=bool)
    for i, ty in enumerate(types):
        if ty in (3, 4):           # control, user-defined
            keep[i] = True
        elif ty == 1:              # normal
            keep[i] = keep_token(raw[i], a.ascii_max)
    parts: dict[int, tuple[int, int]] = {}
    for m in merges:
        x, y = m.split(" ", 1)
        res = index.get(x + y)
        if res is not None and res not in parts and x in index and y in index:
            parts[res] = (index[x], index[y])
    changed = True
    while changed:             # closure: a kept token must be reachable by merges
        changed = False
        for res, (x, y) in parts.items():
            if keep[res] and not (keep[x] and keep[y]):
                keep[x] = keep[y] = True
                changed = True
    old_ids = np.flatnonzero(keep)
    new_id = {int(o): n for n, o in enumerate(old_ids)}
    kept_merges = [m for m in merges
                   if all(keep[index[p]] for p in m.split(" ", 1) if p in index)
                   and index.get(m.replace(" ", "", 1)) is not None and keep[index[m.replace(" ", "", 1)]]]

    w = gguf.GGUFWriter(str(a.dst), arch)
    skip = {"general.architecture", "tokenizer.ggml.tokens", "tokenizer.ggml.token_type",
            "tokenizer.ggml.merges", f"{arch}.vocab_size", "general.name"}
    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k in skip:
            continue
        v = f.contents()
        vt = f.types[0]
        if k.endswith("_token_id"):
            v = new_id[int(v)]
        if vt == gguf.GGUFValueType.ARRAY:
            w.add_key_value(k, v, vt, sub_type=f.types[-1])
        else:
            w.add_key_value(k, v, vt)
    w.add_uint32(f"{arch}.vocab_size", len(old_ids))
    w.add_token_list([toks[i] for i in old_ids])
    w.add_token_types([types[i] for i in old_ids])
    w.add_token_merges(kept_merges)
    w.add_string("general.name", "LFM2.5-230M-ja (vocabulary pruned for Japanese ASR text)")
    for t in r.tensors:
        data = t.data[old_ids] if t.name == "token_embd.weight" else t.data
        w.add_tensor(t.name, np.ascontiguousarray(data), raw_shape=data.shape, raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"vocab {len(toks)} -> {len(old_ids)}, merges {len(merges)} -> {len(kept_merges)}, "
          f"{a.src.stat().st_size / 1e6:.1f} MB -> {a.dst.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
