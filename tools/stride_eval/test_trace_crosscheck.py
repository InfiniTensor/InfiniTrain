"""Regression tests for timestamp and runtime-launch attribution."""

from contextlib import closing
import sqlite3
import unittest

from trace_crosscheck import inspect


class Correlation(unittest.TestCase):
    def setUp(self):
        self.db = self.enterContext(closing(sqlite3.connect(":memory:")))
        self.db.executescript("""
            CREATE TABLE NVTX_EVENTS(start, end, text);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start, end, correlationId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, correlationId, globalPid);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end, correlationId);
            INSERT INTO NVTX_EVENTS VALUES (10,20,'views'), (30,50,'dense/neg');
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (30,31,1),(35,38,2);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (32,42,1,5),(40,51,2,5);
            """)

    def test_launch_straddling_range_end_is_explicit(self):
        report = inspect(self.db, "dense/neg", 1)[0]["kernel"]
        self.assertEqual(report["contained"], 1)
        self.assertEqual(report["launched"], 2)
        self.assertEqual(report["overlap"], 2)
        self.assertEqual(report["differences"][0]["gpu_end_minus_range_end_ns"], 1)
        self.assertEqual(report["differences"][0]["correlation_id"], 2)

    def test_missing_table_is_not_an_empty_result(self):
        event = inspect(self.db, "views", 1)[0]
        self.assertIsNone(event["memset"])
        self.assertEqual(event["memcpy"]["launched"], 0)

    def test_detect_launch_without_containment(self):
        self.db.executescript("""
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (13,15,3);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (21,25,3);
            """)
        event = inspect(self.db, "views", 1)[0]["memcpy"]
        self.assertEqual(
            (event["contained"], event["overlap"], event["launched"]), (0, 0, 1)
        )

    def test_duplicate_runtime_correlation(self):
        self.db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (12,13,1)")
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            inspect(self.db, "views", 1)

    def test_multiprocess_not_supported(self):
        self.db.execute(
            "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET globalPid=6 WHERE correlationId=2"
        )
        with self.assertRaisesRegex(ValueError, "one profiled"):
            inspect(self.db, "views", 1)

    def test_missing_interval(self):
        with self.assertRaisesRegex(ValueError, "ranges"):
            inspect(self.db, "views", 2)


if __name__ == "__main__":
    unittest.main()
