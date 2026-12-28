"""Small synthetic tests for the standalone analysis utilities."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from analyze_trials import analyze
from profile_counts import summarize


class Trials(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.metadata = dict(
            config=dict(warmup="1", steps="1", bf16="1"),
            rounds=1,
            order=[["baseline", "candidate"]],
            binaries=dict(baseline="a", candidate="b"),
            end_utc="2026-12-24T00:00:00Z",
        )
        self.save()
        for label, loss, ms in (("baseline", 1, 10), ("candidate", 2, 8)):
            (self.folder / f"00-{label}.csv").write_text(
                "config,warmup=1,steps=1,bf16=1\n"
                f"step,-1,{loss},100,100,2,3\nstep,0,1,{ms},100,2,3\n"
            )

    def save(self):
        (self.folder / "metadata.json").write_text(json.dumps(self.metadata))

    def test_warmup_counts_for_loss_only(self):
        report = analyze(self.folder)
        entry = report["variants"]["candidate"]
        self.assertEqual(entry["timing"]["median_ms"], 8)
        self.assertEqual(entry["timing"]["samples"], 1)
        self.assertEqual(entry["first_update_outside_limit"], 1)
        self.assertEqual(entry["outside_limit"], 1)
        self.assertAlmostEqual(
            report["comparisons"][0]["median_time_reduction_pct"], 20
        )
        self.assertEqual(
            analyze(self.folder, 1)["variants"]["candidate"]["outside_limit"], 0
        )

    def test_reject_unfinished_or_duplicated_runs(self):
        self.metadata["order"] = [["candidate", "candidate"]]
        self.save()
        with self.assertRaises(ValueError):
            analyze(self.folder)
        self.metadata["order"] = [["baseline", "candidate"]]
        self.metadata.pop("end_utc")
        self.save()
        with self.assertRaises(ValueError):
            analyze(self.folder)

    def test_reject_corrupt_steps(self):
        path = self.folder / "00-candidate.csv"
        raw = path.read_text()
        for field in ("step,1,1,8", "step,0,nan,8", "step,0,1,0", ""):
            with self.subTest(field=field):
                path.write_text(raw.replace("step,0,1,8", field))
                with self.assertRaises(ValueError):
                    analyze(self.folder)

    def test_reject_invalid_limits(self):
        for limit in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                analyze(self.folder, limit)

    def test_reject_different_reference_binary(self):
        self.metadata["binaries"]["reference"] = "c"
        self.metadata["order"][0].append("reference")
        self.save()
        with self.assertRaisesRegex(ValueError, "candidate binary"):
            analyze(self.folder)


class Trace(unittest.TestCase):
    def setUp(self):
        self.db = self.enterContext(closing(sqlite3.connect(":memory:")))
        self.db.executescript("""
            CREATE TABLE NVTX_EVENTS(start, end, text);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, shortName);
            CREATE TABLE StringIds(id, value);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end, copyKind, bytes);
            INSERT INTO StringIds VALUES (1,'Neg'),(2,'CopyStrided'),(3,'BatchPointers');
            INSERT INTO NVTX_EVENTS VALUES (10,20,'views'),(30,50,'dense/neg'),
                                          (60,90,'measured_step');
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (32,44,1),(60,70,2),(74,82,3);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (14,16,8,16),(63,67,1,8);
            """)

    def test_distinguish_move_table_and_transfer(self):
        measured = summarize(self.db, "probe.sqlite", "measured_step")
        self.assertEqual(measured["summary"]["kernel_calls"], 2)
        self.assertEqual(measured["summary"]["move_calls"], 1)
        self.assertEqual(measured["summary"]["address_tables"], 1)
        self.assertEqual(measured["steps"][0]["transfers"]["H2D"]["bytes"], 8)
        views = summarize(self.db, "probe.sqlite", "views")["summary"]
        self.assertEqual(views["kernel_calls"], 0)
        self.assertEqual(views["dense_control_kernels"], 1)
        self.assertEqual(views["mean_d2d_calls"], 1)

    def test_missing_or_misplaced_positive_control(self):
        self.db.execute("UPDATE NVTX_EVENTS SET start=100,end=110 WHERE text='views'")
        with self.assertRaises(RuntimeError):
            summarize(self.db, "probe.sqlite", "views")
        self.db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL")
        with self.assertRaises(RuntimeError):
            summarize(self.db, "probe.sqlite", "measured_step")

    def test_incomplete_or_overlapping_intervals(self):
        for a, b in ((61, None), (55, 62), (99, 99), (92, 90)):
            with self.subTest(interval=(a, b)):
                self.db.execute(
                    "INSERT INTO NVTX_EVENTS VALUES (?,?,'measured_step')", (a, b)
                )
                with self.assertRaises(ValueError):
                    summarize(self.db, "probe.sqlite", "measured_step")
                self.db.rollback()


if __name__ == "__main__":
    unittest.main()
