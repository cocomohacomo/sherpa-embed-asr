"""The distillation's sqrt guard (scripts/distill/common.py): a channel that does
not vary over a piece must not make the training step NaN."""

import sys
import unittest
from pathlib import Path

try:
    import torch
    import torch.fx
except ImportError:  # only the training machine has it
    torch = None

DISTILL = str(Path(__file__).resolve().parents[2] / "scripts" / "distill")


@unittest.skipIf(torch is None, "torch not installed")
class SafeSqrtTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, DISTILL)
        self.addCleanup(sys.path.remove, DISTILL)
        from common import safe_sqrt

        self.safe_sqrt = safe_sqrt

    def grad_of_std(self, guard: bool):
        class OnnxSqrt(torch.nn.Module):  # the name onnx2torch gives the node
            def forward(self, x):
                return torch.sqrt(x)

        # A graph with the node kept as a module, as onnx2torch makes it.
        root = torch.nn.Module()
        root.sqrt = OnnxSqrt()
        g = torch.fx.Graph()
        g.output(g.call_module("sqrt", (g.placeholder("x"),)))
        pool = torch.fx.GraphModule(root, g)
        if guard:
            self.assertEqual(self.safe_sqrt(pool), 1)
        x = torch.ones(1, 2, 50)
        x[0, 1] = torch.linspace(-1, 1, 50)  # channel 0 is constant, channel 1 varies
        x.requires_grad_(True)
        pool(x.var(dim=-1)).sum().backward()
        return x.grad

    def test_constant_channel_breaks_plain_sqrt(self):
        self.assertFalse(torch.isfinite(self.grad_of_std(False)).all())

    def test_guard_keeps_gradients_finite_and_unchanged_elsewhere(self):
        g = self.grad_of_std(True)
        self.assertTrue(torch.isfinite(g).all())
        self.assertTrue(torch.equal(g[0, 1], self.grad_of_std(False)[0, 1]))


if __name__ == "__main__":
    unittest.main()
