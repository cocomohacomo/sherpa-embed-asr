"""SpillBuffer under disk faults (S-01/S-02/S-05): a failed multi-part write
leaves nothing behind, silence for lost audio keeps its place in the FIFO
and holds no array, and a spill part cut short from outside reads as zeros
of the right length."""

from __future__ import annotations

import builtins
import os
import unittest
from unittest import mock

import numpy as np

from sherpa_embed_asr import spill
from sherpa_embed_asr.spill import SpillBuffer


def _drain(buf: SpillBuffer) -> np.ndarray:
    buf.close()
    out = []
    while (c := buf.pop(0)) is not None:
        out.append(c)
    return np.concatenate(out) if out else np.zeros(0, np.float32)


class SpillIntegrityTest(unittest.TestCase):
    def setUp(self) -> None:
        p = mock.patch.object(spill, "_PART_SAMPLES", 100)
        p.start()
        self.addCleanup(p.stop)

    def _buf(self) -> SpillBuffer:
        b = SpillBuffer(sample_rate=100, max_memory_seconds=0.5, max_spill_seconds=100)
        self.addCleanup(b.cleanup)
        return b

    def test_failed_multi_part_write_is_all_or_nothing(self) -> None:
        buf = self._buf()
        a = np.arange(1, 61, dtype=np.float32)  # memory
        b = np.arange(100, 180, dtype=np.float32)  # disk, part 1
        self.assertEqual(buf.push(a[:50]), "memory")
        self.assertEqual(buf.push(a[50:]), "spilled")
        self.assertEqual(buf.push(b), "spilled")
        real_open, calls = builtins.open, [0]

        def flaky(path, mode="r", *args, **kw):  # noqa: ANN001, ANN202
            if "+" in mode:
                calls[0] += 1
                if calls[0] == 2:  # second part of this chunk
                    raise OSError(28, "No space left on device")
            return real_open(path, mode, *args, **kw)

        c = np.full(150, 7.0, dtype=np.float32)  # spans 2+ parts
        with mock.patch("builtins.open", flaky):
            self.assertEqual(buf.push(c), "lost")
        d = np.full(30, 9.0, dtype=np.float32)
        self.assertEqual(buf.push(d), "spilled")
        out = _drain(buf)
        want = np.concatenate([a, b, np.zeros(150, np.float32), d])
        np.testing.assert_array_equal(out, want)
        self.assertEqual(buf.lost_samples, 150)
        self.assertEqual(buf.spilled_samples, 10 + 80 + 30)

    def test_short_write_rolls_back(self) -> None:
        buf = self._buf()
        buf.push(np.ones(50, np.float32))
        real_open = builtins.open

        class Short:
            def __init__(self, fh) -> None:  # noqa: ANN001
                self.fh = fh

            def __enter__(self):  # noqa: ANN204
                return self

            def __exit__(self, *a) -> None:  # noqa: ANN002
                self.fh.close()

            def seek(self, n: int) -> None:
                self.fh.seek(n)

            def write(self, b: bytes) -> int:
                return self.fh.write(b[:4])  # wrote one sample, no error

        def short(path, mode="r", *args, **kw):  # noqa: ANN001, ANN202
            fh = real_open(path, mode, *args, **kw)
            return Short(fh) if "+" in mode else fh

        with mock.patch("builtins.open", short):
            self.assertEqual(buf.push(np.full(20, 3.0, np.float32)), "lost")
        self.assertEqual(buf.push(np.full(20, 4.0, np.float32)), "spilled")
        out = _drain(buf)
        np.testing.assert_array_equal(out[50:70], 0.0)
        np.testing.assert_array_equal(out[70:], 4.0)
        self.assertEqual(buf.spilled_samples, 20)

    def test_silence_keeps_its_place_and_holds_no_array(self) -> None:
        buf = self._buf()
        buf.push(np.ones(50, np.float32))  # memory full
        buf.push(np.full(10, 2.0, np.float32))  # disk
        with mock.patch.object(SpillBuffer, "_write_disk", return_value=False):
            self.assertEqual(buf.push(np.full(10**6, 3.0, np.float32)), "lost")
        self.assertEqual(buf.push(np.full(10, 4.0, np.float32)), "spilled")
        self.assertFalse(any(isinstance(s[1], np.ndarray) and s[1].size == 10**6 for s in buf._order))
        self.assertEqual(buf.backlog_samples, 50 + 10 + 10**6 + 10)
        out = _drain(buf)
        self.assertEqual(out.size, 50 + 10 + 10**6 + 10)
        np.testing.assert_array_equal(out[50:60], 2.0)
        np.testing.assert_array_equal(out[60:60 + 10**6], 0.0)
        np.testing.assert_array_equal(out[-10:], 4.0)  # after the silence
        self.assertEqual(buf.backlog_samples, 0)

    def test_part_cut_short_reads_zeros_of_right_length(self) -> None:
        buf = self._buf()
        buf.push(np.ones(50, np.float32))
        buf.push(np.full(80, 5.0, np.float32))
        os.truncate(buf._parts[0][0], 30 * 4)
        out = _drain(buf)
        self.assertEqual(out.size, 130)
        np.testing.assert_array_equal(out[50:80], 5.0)
        np.testing.assert_array_equal(out[80:], 0.0)
        self.assertEqual(buf.lost_samples, 50)
        self.assertEqual(buf.disk_samples, 0)

    def test_held_chunks_refuses_a_part_cut_short(self) -> None:
        # the salvage copy must not pass zeros off as audio: it fails, and
        # nothing is consumed, so the spill stays for a retry
        buf = self._buf()
        buf.push(np.ones(50, np.float32))
        buf.push(np.full(80, 5.0, np.float32))
        path = buf._parts[0][0]
        os.truncate(path, 30 * 4)
        buf.close()
        with self.assertRaises(OSError):
            list(buf.held_chunks())
        self.assertTrue(os.path.exists(path))
        self.assertEqual(buf.disk_samples, 80)
        os.truncate(path, 0)
        with open(path, "r+b") as fh:  # restored from outside: the retry reads it all
            fh.write(np.full(80, 5.0, np.float32).tobytes())
        got = np.concatenate(list(buf.held_chunks()))
        np.testing.assert_array_equal(got, np.concatenate([np.ones(50), np.full(80, 5.0)]).astype(np.float32))


if __name__ == "__main__":
    unittest.main()
