"""Fast report-format checks. Run: python3 example/cifar10/test_vision_validation.py."""

import tempfile
from pathlib import Path
import unittest

from vision_validation import parse_log, quantile


class ReportTests(unittest.TestCase):
    def test_quantiles(self):
        self.assertEqual(quantile([3, 1, 2], 0.5), 2)
        self.assertAlmostEqual(quantile([1, 3], 0.95), 2.9)

    def parse(self, text, samples=1, phases=()):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.log"
            path.write_text(text)
            return parse_log(path, samples, phases)

    def test_report_fields(self):
        rows, memory, meta = self.parse(
            "sample,0,forward,0.5\nsample,0,total,1.3\n"
            "memory,torch_reserved_MiB,1024\nconv_backend,_ConvBackend.Cudnn\n",
            phases=("forward",),
        )
        self.assertEqual(rows, {0: {"forward": 0.5, "total": 1.3}})
        self.assertEqual(memory, {"torch_reserved_MiB": 1024.0})
        self.assertEqual(meta, {"conv_backend": "_ConvBackend.Cudnn"})

    def test_reject_bad_measurements(self):
        cases = (
            "sample,0,total,0\n",
            "sample,0,total,nan\n",
            "sample,0,total,inf\n",
            "sample,0,total,0.5\nsample,0,total,0.5\n",
            "sample,1,total,0.5\n",
            "sample,0,forward,0.5\n",
            "sample,0,total,0.5\n"
            "memory,cuda_pool_used_MiB,-13\n",
        )
        for content in cases:
            with self.subTest(content=content), self.assertRaises(ValueError):
                self.parse(content)

    def test_reject_phase_in_formal_measurement(self):
        with self.assertRaises(ValueError):
            self.parse("sample,0,total,0.5\nsample,0,forward,0.4\n")


if __name__ == "__main__":
    unittest.main()
