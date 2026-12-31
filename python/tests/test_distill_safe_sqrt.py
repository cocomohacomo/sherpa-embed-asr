"""The distillation's sqrt guard (scripts/distill/common.py): a channel that does
not vary over a piece must not make the training step NaN."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch.fx")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "distill"))
from common import safe_sqrt  # noqa: E402


class OnnxSqrt(torch.nn.Module):  # the name onnx2torch gives the node
    def forward(self, x):
        return torch.sqrt(x)


def traced():
    """A graph with the node kept as a module, as onnx2torch makes it."""
    root = torch.nn.Module()
    root.sqrt = OnnxSqrt()
    g = torch.fx.Graph()
    g.output(g.call_module("sqrt", (g.placeholder("x"),)))
    return torch.fx.GraphModule(root, g)


def grad_of_std(guard: bool):
    pool = traced()
    if guard:
        assert safe_sqrt(pool) == 1
    x = torch.ones(1, 2, 50)
    x[0, 1] = torch.linspace(-1, 1, 50)  # channel 0 is constant, channel 1 varies
    x.requires_grad_(True)
    pool(x.var(dim=-1)).sum().backward()
    return x.grad


def test_constant_channel_breaks_plain_sqrt():
    assert not torch.isfinite(grad_of_std(False)).all()


def test_guard_keeps_gradients_finite_and_unchanged_elsewhere():
    g = grad_of_std(True)
    assert torch.isfinite(g).all()
    assert torch.equal(g[0, 1], grad_of_std(False)[0, 1])
