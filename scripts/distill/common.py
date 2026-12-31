"""Shared pieces of the CAM++ distillation (docs/DIAR_DISTILL.md).

* ``fbank``: the product's speaker features (kaldi-native-fbank, the same
  options as ``src/campplus_trunk.cpp``: 80 bins, 20 Hz .. Nyquist-400 Hz,
  no dither, snip_edges=false, then the global mean over time removed).
* ``load_torch``: an ONNX speaker model (sherpa-onnx / 3D-Speaker export)
  as a trainable ``torch.nn.Module`` via onnx2torch. No model code from
  other repositories is needed, and the converted module reproduces the
  ONNX output (max |diff| ~1e-5).
* ``write_back``: copies the trained weights into the ORIGINAL ONNX graph,
  so the node names, the I/O, the metadata and the trunk split point
  (``scripts/split_campplus_trunk.py``) stay exactly as the engine expects.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

SR = 16000


def fbank(x: np.ndarray) -> np.ndarray:
    """float32 mono 16 kHz in [-1, 1] -> (T, 80) float32, mean removed."""
    import kaldi_native_fbank as knf

    o = knf.FbankOptions()
    o.frame_opts.samp_freq = SR
    o.frame_opts.dither = 0.0
    o.frame_opts.snip_edges = False
    o.mel_opts.num_bins = 80
    o.mel_opts.low_freq = 20.0
    o.mel_opts.high_freq = -400.0
    f = knf.OnlineFbank(o)
    f.accept_waveform(SR, np.asarray(x, dtype=np.float32).tolist())
    f.input_finished()
    n = f.num_frames_ready
    feats = np.stack([f.get_frame(i) for i in range(n)]).astype(np.float32) if n else np.zeros((0, 80), np.float32)
    if n:
        feats -= feats.mean(axis=0, keepdims=True)
    return feats


def _decoder():
    """sherpa_embed_asr.audio_io.decode_audio (the native library's decoder; no LGPL)."""
    import sys

    py = str(Path(__file__).resolve().parents[2] / "python")
    if py not in sys.path:
        sys.path.insert(0, py)
    from sherpa_embed_asr.audio_io import decode_audio

    return decode_audio


def read_audio(path: str | Path) -> np.ndarray:
    """Mono float32 at 16 kHz (resampled when needed).

    PCM WAV is read in Python, so a GPU runtime (Colab) and CI need no build of
    the native library for it; everything else goes through that library."""
    decode = _decoder()
    if str(path).lower().endswith(".wav"):
        from sherpa_embed_asr.audio_io import read_wav

        x, sr = read_wav(path)
    else:
        x, sr, _fmt = decode(path)
        x = x.mean(axis=1)
    if sr != SR:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def _infer(model):
    from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

    # onnx2torch needs the rank of every BatchNormalization input, which the
    # plain onnx shape inference cannot give for these traced graphs.
    return SymbolicShapeInference.infer_shapes(model, auto_merge=True)


def load_torch(onnx_path: str | Path):
    import logging

    import onnx
    from onnx2torch import convert

    logging.getLogger().setLevel(logging.ERROR)
    return convert(_infer(onnx.load(str(onnx_path))))


def safe_sqrt(module, eps: float = 1e-10) -> int:
    """Training only: every Sqrt of a converted model takes max(x, eps).

    CAM++ pools with sqrt(variance). A channel that does not vary over a piece
    has variance 0 (gradient 1/0 = inf) or a rounding error below 0 (NaN), and
    one such value in a batch makes the whole step unusable. The graph that is
    exported is the original one (``write_back`` copies weights only). Returns
    the number of nodes changed."""
    import types

    import torch

    n = 0
    for m in module.modules():
        if type(m).__name__ == "OnnxSqrt":
            m.forward = types.MethodType(lambda _self, x: torch.sqrt(torch.clamp(x, min=eps)), m)
            n += 1
    return n


def module_key(node_name: str) -> str:
    """onnx2torch names a node's module by its name without the leading '/'
    and with '.' replaced by '/'."""
    return node_name.lstrip("/").replace(".", "/")


def write_back(src_onnx: str | Path, module, dst_onnx: str | Path, *, comment: str = "") -> int:
    """Trained Conv / BatchNormalization / Gemm tensors -> the original graph.

    Returns the number of initializers replaced. Fails loudly when a tensor
    has a different shape or an initializer is shared by two nodes (it never
    is in the 3D-Speaker exports, but a silent mix-up would be worse).
    """
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(src_onnx))
    inits = {t.name: t for t in model.graph.initializer}
    users: dict[str, int] = {}
    for n in model.graph.node:
        for i in n.input:
            if i in inits:
                users[i] = users.get(i, 0) + 1
    mods = dict(module.named_modules())
    # Initializers onnx2torch did not fold into a module (e.g. the running
    # statistics of an affine-free BatchNorm) live as anonymous
    # ``initializers.onnx_initializer_N`` tensors; find which is which by value
    # in a fresh conversion of the same file.
    fresh = {k: v for k, v in list(load_torch(src_onnx).named_buffers()) + list(load_torch(src_onnx).named_parameters())
             if k.startswith("initializers.")}
    trained = dict(list(module.named_buffers()) + list(module.named_parameters()))
    anon: dict[str, str] = {}
    for iname, t in inits.items():
        arr = numpy_helper.to_array(t)
        hits = [k for k, v in fresh.items() if tuple(v.shape) == arr.shape and np.array_equal(v.detach().cpu().numpy(), arr)]
        if len(hits) == 1:
            anon[iname] = hits[0]
    roles = {
        "Conv": ["weight", "bias"],
        "Gemm": ["weight", "bias"],
        "BatchNormalization": ["weight", "bias", "running_mean", "running_var"],
    }
    done = 0
    for n in model.graph.node:
        if n.op_type not in roles:
            continue
        mod = mods.get(module_key(n.name))
        if mod is None:
            raise SystemExit(f"no module for node {n.name}")
        for attr, name in zip(roles[n.op_type], n.input[1:]):
            if name not in inits:
                continue
            if users.get(name, 0) != 1:
                raise SystemExit(f"initializer {name} is shared; refusing to write back")
            t = getattr(mod, attr, None)
            if t is None and name in anon:
                t = trained[anon[name]]
            if t is None:
                raise SystemExit(f"{n.name}: module has no {attr}")
            arr = t.detach().cpu().float().numpy()
            old = numpy_helper.to_array(inits[name])
            if n.op_type == "Gemm" and attr == "weight" and arr.shape != old.shape and arr.T.shape == old.shape:
                arr = arr.T
            if arr.shape != old.shape:
                raise SystemExit(f"{name}: shape {arr.shape} != {old.shape}")
            inits[name].CopyFrom(numpy_helper.from_array(arr.astype(old.dtype), name))
            done += 1
    if comment:
        meta = {p.key: p for p in model.metadata_props}
        if "comment" in meta:
            meta["comment"].value = comment
        else:
            p = model.metadata_props.add()
            p.key, p.value = "comment", comment
    onnx.save(model, str(dst_onnx))
    return done


def copy_module(module):
    return copy.deepcopy(module)


def l2n(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)
