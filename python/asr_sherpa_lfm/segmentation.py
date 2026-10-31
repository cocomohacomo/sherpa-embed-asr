"""pyannote segmentation-3.0 in pure NumPy (overlap / local-speaker frames).

Why NumPy and not onnxruntime: sherpa-onnx already carries its own ORT and
a second pip ``onnxruntime`` in the same process is exactly the suite's
Windows DLL failure class (see :mod:`native_runtime`). The model is tiny
(1.47 M params: SincNet + 4×BiLSTM(128) + 3 linear), so a direct NumPy
forward pass costs ~RTF 0.02–0.04 on a laptop CPU and adds **no**
dependency. Weights are read straight from the sherpa-onnx release file
``sherpa-onnx-pyannote-segmentation-3-0/model.onnx`` (MIT, © CNRS) by a
minimal protobuf reader — no ``onnx`` package either.

Output: per-frame log-probabilities over the 7 powerset classes
``{}, {0}, {1}, {2}, {0,1}, {0,2}, {1,2}`` (local speakers of the chunk),
one frame every 270 samples (≈16.9 ms).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

SAMPLE_RATE = 16000
FRAME_SHIFT = 270  # receptive_field_shift (model metadata)
FRAME_SIZE = 991  # receptive_field_size
WINDOW_SAMPLES = 160000  # 10 s training window
# Powerset class → set of local speakers.
POWERSET: tuple[tuple[int, ...], ...] = ((), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2))
DEFAULT_MODEL = "models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx"

_LEAKY = 0.01
_EPS = 1e-5


# ----------------------------------------------------------------------
# minimal ONNX (protobuf) initializer reader
# ----------------------------------------------------------------------
def _varint(buf: memoryview, pos: int) -> tuple[int, int]:
    out = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        out |= (b & 0x7F) << shift
        if b < 0x80:
            return out, pos
        shift += 7


def _fields(buf: memoryview):
    pos, end = 0, len(buf)
    while pos < end:
        key, pos = _varint(buf, pos)
        num, wire = key >> 3, key & 7
        if wire == 0:
            val, pos = _varint(buf, pos)
            yield num, wire, val
        elif wire == 1:
            yield num, wire, buf[pos : pos + 8]
            pos += 8
        elif wire == 2:
            ln, pos = _varint(buf, pos)
            yield num, wire, buf[pos : pos + ln]
            pos += ln
        elif wire == 5:
            yield num, wire, buf[pos : pos + 4]
            pos += 4
        else:  # groups are not used by ONNX
            raise ValueError(f"unsupported protobuf wire type {wire}")


def _tensor(buf: memoryview) -> tuple[str, np.ndarray]:
    dims: list[int] = []
    name = ""
    dtype = 1
    raw: Optional[bytes] = None
    floats: list[float] = []
    for num, wire, val in _fields(buf):
        if num == 1:  # dims (packed or not)
            if wire == 2:
                p = 0
                while p < len(val):
                    d, p = _varint(val, p)
                    dims.append(d)
            else:
                dims.append(int(val))
        elif num == 2:
            dtype = int(val)
        elif num == 4:  # float_data
            if wire == 2:
                floats.extend(struct.unpack(f"<{len(val) // 4}f", bytes(val)))
            else:
                floats.append(struct.unpack("<f", bytes(val))[0])
        elif num == 8:
            name = bytes(val).decode("utf-8")
        elif num == 9:
            raw = bytes(val)
    if dtype != 1:  # only float32 weights are needed
        return name, np.zeros(0, dtype=np.float32)
    arr = (
        np.frombuffer(raw, dtype="<f4").copy()
        if raw is not None
        else np.asarray(floats, dtype=np.float32)
    )
    return name, arr.reshape(dims) if dims else arr


def read_onnx_initializers(path: str | Path) -> dict[str, np.ndarray]:
    """float32 initializers of an ONNX file (graph-level only)."""
    data = memoryview(Path(path).read_bytes())
    out: dict[str, np.ndarray] = {}
    for num, _w, graph in _fields(data):
        if num != 7:  # ModelProto.graph
            continue
        for gnum, _gw, val in _fields(graph):
            if gnum == 5:  # GraphProto.initializer
                name, arr = _tensor(val)
                if arr.size:
                    out[name] = arr
    return out


# ----------------------------------------------------------------------
# forward pass
# ----------------------------------------------------------------------
def _instance_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """x: (C, T); per-channel normalisation over time."""
    mean = x.mean(axis=1, keepdims=True)
    var = x.var(axis=1, keepdims=True)
    return (x - mean) / np.sqrt(var + _EPS) * w[:, None] + b[:, None]


def _leaky(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, x, _LEAKY * x)


def _maxpool3(x: np.ndarray) -> np.ndarray:
    t = x.shape[1] // 3
    return x[:, : 3 * t].reshape(x.shape[0], t, 3).max(axis=2)


def _conv1d(x: np.ndarray, w: np.ndarray, b: Optional[np.ndarray], stride: int = 1) -> np.ndarray:
    """x: (Cin, T), w: (Cout, Cin, K) → (Cout, T')."""
    cout, cin, k = w.shape
    view = np.lib.stride_tricks.sliding_window_view(x, k, axis=1)[:, ::stride]
    # view: (Cin, T', K) → (T', Cin*K)
    cols = view.transpose(1, 0, 2).reshape(view.shape[1], cin * k)
    out = cols @ w.reshape(cout, cin * k).T
    if b is not None:
        out += b
    return out.T


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _lstm_dir(xw: np.ndarray, r: np.ndarray, reverse: bool) -> np.ndarray:
    """One LSTM direction. xw: (T, 4H) input projection incl. biases."""
    steps, four_h = xw.shape
    hid = four_h // 4
    h = np.zeros(hid, dtype=np.float32)
    c = np.zeros(hid, dtype=np.float32)
    out = np.empty((steps, hid), dtype=np.float32)
    rt = r.T.copy()
    order = range(steps - 1, -1, -1) if reverse else range(steps)
    for t in order:
        g = xw[t] + h @ rt
        # ONNX gate order: input, output, forget, cell.
        i = _sigmoid(g[:hid])
        o = _sigmoid(g[hid : 2 * hid])
        f = _sigmoid(g[2 * hid : 3 * hid])
        cand = np.tanh(g[3 * hid :])
        c = f * c + i * cand
        h = o * np.tanh(c)
        out[t] = h
    return out


@dataclass
class _LstmLayer:
    w: np.ndarray  # (2, 4H, In)
    r: np.ndarray  # (2, 4H, H)
    b: np.ndarray  # (2, 8H)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        outs = []
        four_h = self.w.shape[1]
        for d in range(2):
            bias = self.b[d, :four_h] + self.b[d, four_h:]
            xw = x @ self.w[d].T + bias
            outs.append(_lstm_dir(xw, self.r[d], reverse=(d == 1)))
        return np.concatenate(outs, axis=1)


class PyannoteSegmenter:
    """segmentation-3.0 forward pass (NumPy, float32, single thread)."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL) -> None:
        self.model_path = Path(model_path)
        init = read_onnx_initializers(self.model_path)
        g = init.get
        try:
            self._sinc = init["/sincnet/conv1d.0/Concat_2_output_0"]
            self._conv = [
                (init[f"sincnet.conv1d.{i}.weight"], init[f"sincnet.conv1d.{i}.bias"])
                for i in (1, 2)
            ]
            self._norm = [
                (init[f"sincnet.norm1d.{i}.weight"], init[f"sincnet.norm1d.{i}.bias"])
                for i in (0, 1, 2)
            ]
            lstm_keys = sorted(
                (k for k in init if k.startswith("onnx::LSTM_")),
                key=lambda k: int(k.rsplit("_", 1)[1]),
            )
            self._lstm = [
                # per layer: bias (2,1024), W (2,512,in), R (2,512,128)
                _LstmLayer(w=init[lstm_keys[i + 1]], r=init[lstm_keys[i + 2]], b=init[lstm_keys[i]])
                for i in range(0, len(lstm_keys), 3)
            ]
            mats = sorted(
                (k for k in init if k.startswith("onnx::MatMul_")),
                key=lambda k: int(k.rsplit("_", 1)[1]),
            )
            self._lin = [
                (init[mats[0]], init["linear.0.bias"]),
                (init[mats[1]], init["linear.1.bias"]),
            ]
            cls_bias = [v for k, v in init.items() if v.shape == (7,)]
            self._cls = (init[mats[2]], cls_bias[0])
        except (KeyError, IndexError) as exc:
            raise ValueError(
                f"{self.model_path}: not a sherpa-onnx pyannote segmentation-3.0 model"
            ) from exc
        if len(self._lstm) != 4:
            raise ValueError(f"{self.model_path}: expected 4 LSTM layers")
        # wav_norm1d affine (single channel) — shared scalars in the graph.
        scalars = [v for v in init.values() if v.shape == (1,)]
        self._wav_norm = (
            (scalars[0], scalars[1]) if len(scalars) >= 2 else (np.ones(1), np.zeros(1))
        )
        _ = g

    def log_probs(self, audio: np.ndarray) -> np.ndarray:
        """(frames, 7) powerset log-probabilities for one mono chunk."""
        x = np.asarray(audio, dtype=np.float32).reshape(1, -1)
        if x.shape[1] < FRAME_SIZE:
            x = np.pad(x, ((0, 0), (0, FRAME_SIZE - x.shape[1])))
        x = _instance_norm(x, *self._wav_norm)
        x = np.abs(_conv1d(x, self._sinc, None, stride=10))
        x = _leaky(_instance_norm(_maxpool3(x), *self._norm[0]))
        for (w, b), (nw, nb) in zip(self._conv, self._norm[1:]):
            x = _leaky(_instance_norm(_maxpool3(_conv1d(x, w, b)), nw, nb))
        h = x.T  # (T, 60)
        for layer in self._lstm:
            h = layer(h)
        for w, b in self._lin:
            h = _leaky(h @ w + b)
        logits = h @ self._cls[0] + self._cls[1]
        logits -= logits.max(axis=1, keepdims=True)
        return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))

    def frames(self, audio: np.ndarray) -> np.ndarray:
        """Powerset class per frame, sliding 10 s windows for long input."""
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size <= WINDOW_SAMPLES:
            return self.log_probs(audio).argmax(axis=1)
        # Long input: 10 s windows, 5 s hop, average log-probs per frame.
        n_frames = audio.size // FRAME_SHIFT + 1
        acc = np.zeros((n_frames, 7), dtype=np.float64)
        cnt = np.zeros(n_frames, dtype=np.float64)
        hop = WINDOW_SAMPLES // 2
        starts = list(range(0, audio.size - WINDOW_SAMPLES + 1, hop))
        if starts[-1] + WINDOW_SAMPLES < audio.size:
            starts.append(audio.size - WINDOW_SAMPLES)
        for s in starts:
            lp = self.log_probs(audio[s : s + WINDOW_SAMPLES])
            f0 = s // FRAME_SHIFT
            f1 = min(n_frames, f0 + lp.shape[0])
            acc[f0:f1] += np.exp(lp[: f1 - f0])
            cnt[f0:f1] += 1
        cnt[cnt == 0] = 1
        return (acc / cnt[:, None]).argmax(axis=1)


def frame_to_sample(frame: int) -> int:
    """Centre sample of a model output frame."""
    return frame * FRAME_SHIFT + FRAME_SIZE // 2
