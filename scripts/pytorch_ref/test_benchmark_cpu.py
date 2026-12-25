"""CPU throughput report checks without running the benchmarks."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .benchmark_cpu import summarize


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.report = {
            "provenance": dict(
                seed=2026,
                warmup_steps=2,
                measure_steps=5,
                cpu_num_threads=4,
                allow_tf32=False,
            ),
            "benchmarks": [],
        }
        for m in ["resnet18", "mobilenetv2"]:
            for b in [32, 64, 128, 256]:
                self.report["benchmarks"].append(
                    dict(
                        model=m,
                        device="cpu",
                        batch_size=b,
                        mean_ms_per_step=b * 10,
                        images_per_sec=100,
                        peak_cuda_mem_mb=0,
                    )
                )
                (self.out / f"{m}_{b}.log").write_text(
                    f"[BENCHMARK] model={m} conv_backend=auto cudnn_available=false dtype=float32 batch_size={b} step_latency_ms={b*20} throughput=50 img/s peak_gpu_mem_mb=0.0\n",
                    encoding="utf-8",
                )

    def summary(self):
        (self.out / "torch.json").write_text(json.dumps(self.report), encoding="utf-8")
        return summarize(self.out)

    def test_ratio(self):
        rows = self.summary()["benchmarks"]
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(r["throughput_ratio"] == 0.5 for r in rows))

    def test_bad_timing(self):
        self.report["benchmarks"][0]["images_per_sec"] = 105
        with self.assertRaisesRegex(ValueError, "timing"):
            self.summary()

    def test_missing_or_duplicate(self):
        rows = self.report["benchmarks"]
        rows.pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.summary()
        rows.append(rows[0])
        with self.assertRaisesRegex(ValueError, "Invalid CPU"):
            self.summary()

    def test_reused_log(self):
        path = self.out / "resnet18_32.log"
        path.write_text(path.read_text() * 2, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.summary()

    def test_mismatched_threads(self):
        self.report["provenance"]["cpu_num_threads"] = 2
        with self.assertRaisesRegex(ValueError, "cpu_num_threads"):
            self.summary()
