"""验收结果检查器的正例与失败注入，不使用真实训练结果作夹具。"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CHECKER = Path(__file__).with_name("verify_run.py")


class VerifyRunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def run_checker(self, *args):
        return subprocess.run(
            [sys.executable, str(CHECKER), *map(str, args)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            env={**os.environ, "PYTHONOPTIMIZE": "1"},
        )

    def test_shards_cover_without_duplicates(self):
        (self.root / "epoch_1_rank_0.txt").write_text("0\n2\n", encoding="utf-8")
        second = self.root / "epoch_1_rank_1.txt"
        second.write_text("1\n3\n", encoding="utf-8")
        result = self.run_checker("shards", self.root, "--samples=4")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(json.loads(result.stdout)["passed"])
        second.write_text("1\n2\n", encoding="utf-8")
        result = self.run_checker("shards", self.root, "--samples=4")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertFalse(json.loads(result.stdout)["passed"])

    def test_accuracy_requires_twenty_full_epochs_and_threshold(self):
        log = self.root / "epochs.log"

        def write(scores, samples=50_000):
            log.write_text(
                "".join(
                    json.dumps(
                        {
                            "event": "epoch",
                            "epoch": index,
                            "test_accuracy": score,
                            "timed_samples": samples,
                        }
                    )
                    + "\n"
                    for index, score in enumerate(scores, 1)
                ),
                encoding="utf-8",
            )

        write([0.8] * 20)
        result = self.run_checker("accuracy", log, "--model=resnet18")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(json.loads(result.stdout)["passed"])
        for scores, samples in (
            ([0.8] * 19, 50_000),
            ([0.79] * 20, 50_000),
            ([0.8] * 20, 32),
        ):
            write(scores, samples)
            result = self.run_checker("accuracy", log, "--model=resnet18")
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertFalse(json.loads(result.stdout)["passed"])


if __name__ == "__main__":
    unittest.main()
