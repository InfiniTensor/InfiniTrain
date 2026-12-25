"""Negative tests for the exported training and profiling records."""

from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import verify_evidence as verify

SOURCE = Path(__file__).resolve().parents[2] / "docs" / "stride_evidence"


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for name in ("runner.csv", "runner.json", "feedback.csv", "feedback.json"):
            (self.folder / name).write_bytes((SOURCE / name).read_bytes())
        self.meta = verify.load(self.folder, "runner.json")

    def save(self, name, value):
        (self.folder / name).write_text(json.dumps(value), encoding="utf-8")

    def reject_runner(self, reason):
        self.save("runner.json", self.meta)
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, reason):
            verify.runner(self.folder)

    def test_comparison_from_different_run(self):
        self.meta["comparison"]["run_ids"].reverse()
        self.reject_runner("comparison identity")

    def test_recursive_result_is_not_group_result(self):
        output = next(
            r
            for r in self.meta["comparison"]["comparisons"]
            if r["scope"] == "all" and r["metric"] == "tps"
        )
        output["reported_total"] = 28
        self.reject_runner("Comparator all/tps")

    def test_profile_cannot_replace_training(self):
        self.meta["counts"]["ordinary"] -= 1
        self.meta["counts"]["profile"] += 1
        self.reject_runner("case matrix")

    def test_reserved_peak_warnings_are_not_optional(self):
        self.meta["reserved_peak_increases"].pop()
        self.reject_runner("Reserved peak changes")

    def test_nonfinite_warmup_time(self):
        rows = verify.records(self.folder, "runner.csv")
        self.assertEqual(rows[0]["step"], "1")
        rows[0]["entry_ms"] = "NaN"
        with (self.folder / "runner.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        self.reject_runner("Invalid runner measurements")

    def test_different_feedback_input(self):
        feedback = verify.load(self.folder, "feedback.json")
        feedback["native"]["loss"] += 1.0
        self.save("feedback.json", feedback)
        with self.assertRaisesRegex(ValueError, "Feedback loss"):
            verify.feedback(self.folder)

    def test_reject_shared_profile_files(self):
        profiles = self.meta["entry"]["profiles"]
        a, b = list(profiles)[:2]
        profiles[b] = profiles[a]
        self.reject_runner("profile")


if __name__ == "__main__":
    unittest.main()
