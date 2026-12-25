"""Check the independent verification of published tensor statistics."""

import csv
import io
import unittest
from .audit_results import COLUMNS, STATS, inspect_rows, verdict


class ResultsTest(unittest.TestCase):
    def setUp(self):
        self.item = dict.fromkeys(STATS, "0")
        self.item.update(
            model="resnet18",
            stage="step1",
            category="logits(cuda)",
            tensor="logits",
            passed="True",
        )

    def inspect(self, *rows):
        data = io.StringIO()
        writer = csv.DictWriter(data, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        inspect_rows(data.getvalue().encode(), "cuda")

    def test_both_cuda_limits(self):
        self.item.update(max_abs="1e-3", rel_l2="1e-4")
        self.inspect(self.item)
        for k, v in (("max_abs", "1.01e-3"), ("rel_l2", "1.01e-4")):
            with self.subTest(field=k), self.assertRaisesRegex(ValueError, "verdict"):
                self.inspect({**self.item, k: v})

    def test_reject_invalid_stats(self):
        for field in STATS:
            for v in ("-1", "nan", "inf"):
                with self.subTest(field=field, v=v), self.assertRaisesRegex(
                    ValueError, "statistics"
                ):
                    self.inspect({**self.item, field: v})
        with self.assertRaisesRegex(ValueError, "statistics"):
            self.inspect(dict(self.item, p50_abs="1e-5", max_abs="2e-5"))

    def test_reject_duplicate(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.inspect(self.item, self.item)

    def test_gradient_near_zero(self):
        self.item.update(tensor="grad.layer1.bias", rel_l2="0.0008", max_abs="1e-13")
        self.assertEqual(verdict(self.item, "cuda"), ("grad(cuda)", True))
        self.assertEqual(verdict(self.item, "cpu"), ("grad(cpu)", False))

    def test_trend_is_only_carried(self):
        self.item.update(stage="steps10", tensor="loss_trend_decreasing")
        self.assertEqual(verdict(self.item, "cpu"), ("multi_step_trend", None))
