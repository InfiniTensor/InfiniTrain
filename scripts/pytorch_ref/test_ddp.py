"""Offline parser and bundle tests. No simulated result is a GPU measurement."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from .check_ddp import gradients, shards
from .check_train_resume import (
    REQUIRED_FILES,
    checkpoint_hashes,
    has_checkpoint_save_log,
    run as run_resume_check,
)
from .tensor_io import save_itbin_bundle


class DdpTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_shards(self):
        text = """[DDP-SHARD] epoch=0 rank=1/2 shard_samples=25000 dataset_size=50000 first_10=[...]
[DDP-SHARD] epoch=0 rank=0/2 shard_samples=25000 dataset_size=50000 first_10=[...]
[DDP-SHARD-VERIFIED] epoch=0 ranks=2 total_assigned=50000 intersection_count=0 unique_union=50000 expected_usable=50000 disjoint=true"""
        self.assertEqual(shards(text)["union"], 50000)
        for bad in (
            text.replace("rank=0", "rank=1"),
            text.replace("intersection_count=0", "intersection_count=1"),
            text.replace("25000", "24999"),
            text + text,
        ):
            with self.assertRaises(ValueError):
                shards(bad)

    def test_rank1_failure(self):
        ref = {f"grad.layer{i}": np.zeros((2,), dtype=np.float32) for i in range(62)}
        for mode in ("_eval", ""):
            if not mode:
                ref["avg_loss"] = np.array([1.25], dtype=np.float32)
            for name in ("ref" + mode, "actual" + mode, "actual" + mode + "_rank1"):
                values = ref.copy()
                if name == "actual_eval_rank1":
                    values["grad.layer1"] = np.array([2e-5, 0], dtype=np.float32)
                save_itbin_bundle(self.root / name, values)
        rows = gradients(self.root, "resnet18")
        json.dumps(rows, allow_nan=False)
        self.assertEqual(sum(map(len, rows.values())), 250)
        self.assertEqual(
            [
                (key, r["name"])
                for key, group in rows.items()
                for r in group
                if not r["passed"]
            ],
            [("eval_rank1", "grad.layer1")],
        )

    def test_missing_rank1_rng_and_bad_sample_count(self):
        for name in REQUIRED_FILES:
            file = self.root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"x")
        state = self.root / "trainer_state.json"
        with self.assertRaisesRegex(ValueError, "rng_state_rank_000001"):
            checkpoint_hashes(self.root, 2)
        (self.root / "rng_state_rank_000001.ckpt").write_bytes(b"y")
        saved = dict(
            ddp_size=2,
            global_step=8,
            epoch=1,
            step_in_epoch=4,
            base_seed=2026,
            consumed_train_samples=30,
        )
        state.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "trainer state"):
            checkpoint_hashes(self.root, 2)
        state.write_text(json.dumps(dict(saved, consumed_train_samples=60)))
        self.assertEqual(len(checkpoint_hashes(self.root, 2)), 7)

    def test_completed_resume_ignores_ckpt_load_info_only(self):
        load_lines = [
            "I1225 04:00:00.123456 140242 checkpoint.cc:969] [CKPT] Loaded metadata.json: 10 tensor shards",
            "I1225 04:00:00.234567 140242 checkpoint.cc:1002] [CKPT] Aggregated 10 tensor shards from rank manifests",
        ]
        self.assertFalse(has_checkpoint_save_log(load_lines))
        self.assertFalse(
            has_checkpoint_save_log(
                [
                    "I1225 04:00:00.123456 140242 checkpoint.cc:969] "
                    "[CKPT] Loaded metadata.json: 10 tensor shards"
                    "I20261225 05:06:14.968426 140242 checkpoint.cc:1002] "
                    "[CKPT] Aggregated 10 tensor shards from rank manifests"
                ]
            )
        )
        for bad_line in (
            "[CKPT] SaveLocalShard begin: dir=step_000008",
            "[CKPT] metadata.json written",
            "[CKPT] SaveLocalShard done: dir=step_000008",
            "[CKPT] FutureSaveEvent",
            "[CKPT] Loaded unknown",
            "[CKPT] Aggregated unexpected",
            "[CKPT] Loaded metadata.json: 10 tensor shards extra",
            "[CKPT] Aggregated 10 tensor shards from rank manifests written",
            "[CKPT] Loaded metadata.json: 10 tensor shardsI1234garbage",
            "[CKPT] Loaded metadata.json: 10 tensor shards [CKPT] SaveLocalShard begin: dir=x",
        ):
            self.assertTrue(has_checkpoint_save_log([*load_lines, bad_line]))

        data = self.root / "data"
        data.mkdir()
        for name in ["test_batch.bin"] + [f"data_batch_{i}.bin" for i in range(1, 6)]:
            (data / name).write_bytes(b"\x00" * (3 * 3073))

        def make_fake_subproc(extra_from8_line):
            def fake_run(command, stdout, stderr, env, check):
                save_dir = Path(
                    next(
                        a.split("=", 1)[1]
                        for a in command
                        if a.startswith("--save_dir=")
                    )
                )
                resume_arg = next(
                    (
                        a.split("=", 1)[1]
                        for a in command
                        if a.startswith("--resume_from=")
                    ),
                    None,
                )
                resume_step = (
                    int(Path(resume_arg).name.split("_")[1]) if resume_arg else 0
                )
                if resume_step:
                    stdout.write(f"[RESUME] from={resume_arg}\n")
                    for line in load_lines:
                        stdout.write(line + "\n")
                if resume_step == 8 and extra_from8_line:
                    stdout.write(extra_from8_line + "\n")
                for step in range(resume_step + 1, 9):
                    epoch = (step + 3) // 4
                    stdout.write(
                        f"[STEP] epoch={epoch} step={step} lr=0.1 train_loss=1.0\n"
                    )
                    if step % 4 == 0:
                        stdout.write(
                            f"[EPOCH] epoch={epoch}/2 step={step} lr=0.1 "
                            "train_loss=1.0 test_loss=1.0 test_accuracy=0.5\n"
                        )
                if resume_step != 8:
                    final = save_dir / "step_000008"
                    for name in REQUIRED_FILES:
                        f = final / name
                        f.parent.mkdir(parents=True, exist_ok=True)
                        f.write_bytes(b"ok")
                    (final / "trainer_state.json").write_text(
                        json.dumps(
                            dict(
                                ddp_size=1,
                                global_step=8,
                                step_in_epoch=4,
                                epoch=1,
                                consumed_train_samples=30,
                                base_seed=2026,
                            )
                        )
                    )
                return mock.Mock(returncode=0)

            return fake_run

        with mock.patch(
            "scripts.pytorch_ref.check_train_resume.subprocess.run",
            side_effect=make_fake_subproc(None),
        ):
            self.assertTrue(
                run_resume_check(
                    Path("cifar10"), "cpu", "resnet18", data, self.root / "ok"
                )
            )
        with mock.patch(
            "scripts.pytorch_ref.check_train_resume.subprocess.run",
            side_effect=make_fake_subproc(
                "I1225 04:00:01 checkpoint.cc:639] [CKPT] SaveLocalShard begin: dir=x"
            ),
        ):
            with self.assertRaisesRegex(
                ValueError, "Completed run wrote an extra checkpoint"
            ):
                run_resume_check(
                    Path("cifar10"), "cpu", "resnet18", data, self.root / "bad"
                )
