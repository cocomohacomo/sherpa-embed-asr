#!/usr/bin/env python3
"""CPU cost of a non-autoregressive (BERT-type) corrector, per final (docs/CONTEXT_CORRECTION.md).

Weights do not change the cost of a transformer encoder, so this builds
(DeBERTa's relative-position attention adds roughly 1.3–1.5x to these numbers;
a real fill-mask only projects the masked positions to the vocabulary, which
is cheaper than the full projection timed here.)
encoders with random weights (ONNX, standard ops) at the sizes of public
Japanese masked LMs and times onnxruntime on 1 thread. The cost is turned
into an RTF for one final of typical length (``--audio-sec``, chars at
``--chars-per-sec``, plus ``--context`` characters of preceding text), with
``--iterations`` forward passes (Mask-Predict style: 1–2).

    python scripts/eval_nar_correction_cost.py
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

SIZES = {
    # name: (layers, hidden, heads, ffn, vocab) — public Japanese MLM shapes
    "ku-nlp/deberta-v2-tiny-japanese-char-wwm shape (3L/192)": (3, 192, 3, 768, 22012),
    "tiny (3L/320)": (3, 320, 4, 1280, 22000),
    "small (6L/512)": (6, 512, 8, 2048, 22000),
    "base (≈bert-base-japanese-char, 12L/768)": (12, 768, 12, 3072, 7000),
}


def build(layers: int, hidden: int, heads: int, ffn: int, vocab: int, seq: int):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    inits, nodes = [], []

    def w(name, *shape):
        inits.append(numpy_helper.from_array((rng.standard_normal(shape) * 0.02).astype(np.float32), name))
        return name

    def op(t, ins, out, **kw):
        nodes.append(helper.make_node(t, ins, [out], **kw))
        return out

    dh = hidden // heads
    inits.append(numpy_helper.from_array(np.array([1, seq, heads, dh], dtype=np.int64), "shape_split"))
    inits.append(numpy_helper.from_array(np.array([1, seq, hidden], dtype=np.int64), "shape_merge"))
    inits.append(numpy_helper.from_array(np.array(1.0 / np.sqrt(dh), dtype=np.float32), "scale"))
    x = op("Gather", [w("emb", vocab, hidden), "ids"], "x0", axis=0)
    for i in range(layers):
        g, b = w(f"g{i}", hidden), w(f"b{i}", hidden)
        h = op("LayerNormalization", [x, g, b], f"ln{i}", axis=-1)
        qkv = []
        for n in "qkv":
            t = op("MatMul", [h, w(f"{n}{i}", hidden, hidden)], f"{n}m{i}")
            t = op("Reshape", [t, "shape_split"], f"{n}r{i}")
            qkv.append(op("Transpose", [t], f"{n}t{i}", perm=[0, 2, 1, 3]))
        kt = op("Transpose", [qkv[1]], f"kT{i}", perm=[0, 1, 3, 2])
        s = op("Mul", [op("MatMul", [qkv[0], kt], f"s{i}"), "scale"], f"ss{i}")
        p = op("Softmax", [s], f"p{i}", axis=-1)
        a = op("Transpose", [op("MatMul", [p, qkv[2]], f"a{i}")], f"at{i}", perm=[0, 2, 1, 3])
        a = op("Reshape", [a, "shape_merge"], f"ar{i}")
        x = op("Add", [x, op("MatMul", [a, w(f"o{i}", hidden, hidden)], f"o_{i}")], f"x{i}a")
        g2, b2 = w(f"g2{i}", hidden), w(f"b2{i}", hidden)
        h = op("LayerNormalization", [x, g2, b2], f"ln2{i}", axis=-1)
        f = op("MatMul", [h, w(f"f1{i}", hidden, ffn)], f"f1_{i}")
        f = op("Mul", [f, op("Sigmoid", [op("Mul", [f, "gelu_k"], f"fk{i}")], f"fs{i}")], f"fg{i}")
        x = op("Add", [x, op("MatMul", [f, w(f"f2{i}", ffn, hidden)], f"f2_{i}")], f"x{i}b")
    inits.append(numpy_helper.from_array(np.array(1.702, dtype=np.float32), "gelu_k"))
    logits = op("MatMul", [x, w("out", hidden, vocab)], "logits")
    graph = helper.make_graph(
        nodes, "enc",
        [helper.make_tensor_value_info("ids", TensorProto.INT64, [1, seq])],
        [helper.make_tensor_value_info(logits, TensorProto.FLOAT, [1, seq, vocab])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model.SerializeToString()


def time_model(blob: bytes, seq: int, vocab: int, runs: int, threads: int) -> float:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(blob, so, providers=["CPUExecutionProvider"])
    ids = np.random.default_rng(1).integers(0, vocab, size=(1, seq), dtype=np.int64)
    for _ in range(3):
        sess.run(None, {"ids": ids})
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {"ids": ids})
    return (time.perf_counter() - t0) / runs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-sec", type=float, default=3.75, help="mean final length (JVNV meetings: 267 finals / 1000 s)")
    ap.add_argument("--chars-per-sec", type=float, default=7.0)
    ap.add_argument("--context", type=int, default=32, help="preceding characters fed as context")
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    seq = int(a.audio_sec * a.chars_per_sec) + a.context + 2
    seq = 1 << (seq - 1).bit_length()  # padded bucket
    rows = []
    for name, (L, H, NH, F, V) in SIZES.items():
        blob = build(L, H, NH, F, V, seq)
        dt = time_model(blob, seq, V, a.runs, a.threads)
        rtf = dt * a.iterations / a.audio_sec
        rows.append({"model": name, "seq": seq, "ms_per_pass": round(dt * 1000, 2),
                     "iterations": a.iterations, "rtf": round(rtf, 5)})
        print(f"{name:42s} seq={seq} {dt * 1000:7.2f} ms/pass  ×{a.iterations} → RTF {rtf:.4f}", flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
