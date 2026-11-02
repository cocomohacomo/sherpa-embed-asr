"""dll_guard / sherpa_openvino opt-in contracts (no OV DLL injection)."""

from __future__ import annotations

import os
import unittest
from unittest import mock

from sherpa_embed_asr import dll_guard, sherpa_openvino


class DllGuardOptInTests(unittest.TestCase):
    def test_isolation_records_ov_opt_in_flag(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SHERPA_ONNX_OPENVINO", None)
            status = dll_guard.ensure_native_isolation(force=True)
        self.assertIn("ov_opt_in", status)
        self.assertFalse(status["ov_opt_in"])

    def test_sherpa_openvino_skips_without_env(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SHERPA_ONNX_OPENVINO", None)
            result = sherpa_openvino.ensure_sherpa_openvino(force_env=False)
        self.assertTrue(result.get("ok"))
        self.assertIn("skipped", result)
        self.assertFalse(result.get("activated"))


if __name__ == "__main__":
    unittest.main()
