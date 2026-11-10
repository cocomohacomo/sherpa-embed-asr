#!/usr/bin/env python3
"""Export the BiGRU punctuation model (scripts/train_punct_nn.py ONNX) to the
library format read by src/punct_loglinear.cpp (docs/PUNCT_NN.md).

``PUNCTGR1`` little endian: uint32 V, E, H; uint32 code point[V] (0 for
<pad>/<unk>); float64 decision parameters[7] (comma_threshold,
period_threshold, pause_weight, period_pause_weight, question_bias,
final_cont_threshold, final_question_threshold; from ``tune``); float16:
embedding[V][E], W[2][3H][E], R[2][3H][H], B[2][6H] (ONNX GRU: gates z, r, h,
linear_before_reset; direction 0 forward, 1 backward), inner weight[2H][4],
inner bias[4], end weight[H][3], end bias[3].

``GruPunctNumpy`` is the numpy reference of the C++ forward pass.

    python scripts/export_punct_gru.py .cache/punct_nn/gru128.onnx configs/punct_ja_gru.bin
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MAGIC = b"PUNCTGR1"
PARAM_KEYS = ("ct", "pt", "pw", "ppw", "qb", "fc", "fq")


def export(onnx_path: Path, out: Path, params: dict) -> int:
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(onnx_path))
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    gru = next(n for n in m.graph.node if n.op_type == "GRU")
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in gru.attribute}
    assert attrs.get("linear_before_reset") == 1 and attrs.get("direction") == b"bidirectional"
    W, R, B = init[gru.input[1]], init[gru.input[2]], init[gru.input[3]]
    emb = init["emb.weight"]
    mm = [n.input[1] for n in m.graph.node if n.op_type == "MatMul"]
    inner_w = next(init[x] for x in mm if init[x].shape[1] == 4)
    end_w = next(init[x] for x in mm if init[x].shape[1] == 3)
    V, E = emb.shape
    H = R.shape[2]
    meta = json.loads(Path(str(onnx_path) + ".vocab.json").read_text(encoding="utf-8"))
    cps = [0 if c.startswith("<") and c.endswith(">") and len(c) > 1 else ord(c) for c in meta["chars"]]
    parts = [MAGIC, np.array([V, E, H], "<u4").tobytes(), np.array(cps, "<u4").tobytes(),
             np.array([float(params[k]) for k in PARAM_KEYS], "<f8").tobytes()]
    for a in (emb, W, R, B, inner_w, init["inner.bias"], end_w, init["end.bias"]):
        parts.append(np.ascontiguousarray(a, np.float32).astype("<f2").tobytes())
    data = b"".join(parts)
    out.write_bytes(data)
    return len(data)


class GruPunctNumpy:
    """inner [T, 4] / end [T, 3] log-probs, float32 like the C++."""

    def __init__(self, path: Path) -> None:
        raw = Path(path).read_bytes()
        assert raw[:8] == MAGIC
        V, E, H = (int(x) for x in np.frombuffer(raw, "<u4", 3, 8))
        off = 20
        cps = np.frombuffer(raw, "<u4", V, off)
        off += 4 * V
        self.params = dict(zip(PARAM_KEYS, np.frombuffer(raw, "<f8", 7, off)))
        off += 56
        self.stoi = {int(c): i for i, c in enumerate(cps) if c}

        def take(*shape):
            nonlocal off
            n = int(np.prod(shape))
            a = np.frombuffer(raw, "<f2", n, off).astype(np.float32).reshape(shape)
            off += 2 * n
            return a

        self.emb, self.W, self.R, self.B = take(V, E), take(2, 3 * H, E), take(2, 3 * H, H), take(2, 6 * H)
        self.iw, self.ib, self.ew, self.eb = take(2 * H, 4), take(4), take(H, 3), take(3)
        self.H = H

    def _dir(self, x: np.ndarray, d: int) -> np.ndarray:
        H = self.H
        W, R, Wb, Rb = self.W[d], self.R[d], self.B[d, : 3 * H], self.B[d, 3 * H :]
        h = np.zeros(H, np.float32)
        out = np.zeros((len(x), H), np.float32)
        order = range(len(x)) if d == 0 else range(len(x) - 1, -1, -1)
        for t in order:
            gx = W @ x[t] + Wb
            gh = R @ h + Rb
            z = 1 / (1 + np.exp(-(gx[:H] + gh[:H])))
            r = 1 / (1 + np.exp(-(gx[H : 2 * H] + gh[H : 2 * H])))
            n = np.tanh(gx[2 * H :] + r * gh[2 * H :])
            h = ((1 - z) * n + z * h).astype(np.float32)
            out[t] = h
        return out

    def run(self, s: str) -> tuple[np.ndarray, np.ndarray]:
        x = self.emb[[self.stoi.get(ord(c), 1) for c in s]]
        fw, bw = self._dir(x, 0), self._dir(x, 1)
        bw_next = np.vstack([bw[1:], np.zeros((1, self.H), np.float32)])
        inner = np.hstack([fw, bw_next]) @ self.iw + self.ib
        end = fw @ self.ew + self.eb

        def lsm(z):
            m = z.max(-1, keepdims=True)
            return z - m - np.log(np.exp(z - m).sum(-1, keepdims=True))

        return lsm(inner), lsm(end)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("onnx", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--params", type=Path, default=None, help="tune output (default: <onnx>.params.json)")
    a = ap.parse_args()
    params = json.loads((a.params or Path(str(a.onnx) + ".params.json")).read_text())
    n = export(a.onnx, a.out, params)
    print(f"{a.out}: {n / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
