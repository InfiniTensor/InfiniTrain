"""Checksum and reuse checks for automatic offline cache restoration."""

import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from .restore_vision import check_milestone, restore


class MilestoneTest(unittest.TestCase):
    def test_periodic_and_final(self):
        periodic = dict(
            epoch=19,
            step_in_epoch=391,
            global_step=7820,
            base_seed=2026,
            ddp_size=1,
            consumed_train_samples=1000000,
        )
        check_milestone(periodic, 20)
        check_milestone(dict(periodic, epoch=20, step_in_epoch=0), 20)
        for key in periodic:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_milestone({**periodic, key: periodic[key] + 1}, 20)


class CacheTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "work"
        self.new = self.make_archive("new")
        self.old = self.make_archive("old")
        self.entries = {"ccache": {**self.new, "fallback": self.old}}

    def make_archive(self, name, member="ccache/value"):
        archive = self.root / (name + ".tgz")
        data = name.encode()
        with tarfile.open(archive, "w:gz") as t:
            info = tarfile.TarInfo(member)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        return {
            "target": "ccache",
            "archive": archive.name,
            "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        }

    def recover(self):
        restore(self.root, self.out, self.entries, ["ccache"])
        return (self.out / "ccache/value").read_text()

    def test_two_missing_versions(self):
        self.entries["ccache"] = {
            "archive": "missing-a.tgz",
            "fallback": {"archive": "missing-b.tgz", "fallback": self.old},
        }
        self.assertEqual(self.recover(), "old")

    def test_latest_and_preserve(self):
        self.assertEqual(self.recover(), "new")
        (self.out / "ccache/value").write_text("existing")
        self.assertEqual(self.recover(), "existing")

    def test_legacy_only(self):
        (self.root / self.new["archive"]).unlink()
        self.assertEqual(self.recover(), "old")

    def test_corruption_does_not_fall_back(self):
        (self.root / self.new["archive"]).write_bytes(b"truncated")
        with self.assertRaises(ValueError):
            self.recover()
        self.assertFalse((self.out / "ccache").exists())

    def test_reject_wrong_root(self):
        self.entries["ccache"] = self.make_archive("wrong", "unrelated/file")
        with self.assertRaises(ValueError):
            self.recover()
        self.assertFalse((self.out / "unrelated").exists())

    def make_ckpt(self, name, root="step_007820", target=None, step=7820):
        archive = self.root / (name + ".tgz")
        state = json.dumps(
            dict(
                epoch=20,
                step_in_epoch=0,
                global_step=step,
                base_seed=2026,
                ddp_size=1,
                consumed_train_samples=1000000,
            )
        ).encode()
        files = {
            f"{root}/trainer_state.json": state,
            f"{root}/rank_000000/model.ckpt": b"m",
            f"{root}/rank_000000/optimizer.ckpt": b"o",
            f"{root}/lr_scheduler.ckpt": b"l",
            f"{root}/rng_state_rank_000000.ckpt": b"r",
            f"{root}/metadata.json": b"{}",
        }
        with tarfile.open(archive, "w:gz") as t:
            for member, data in files.items():
                info = tarfile.TarInfo(member)
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
        return {
            "archive": archive.name,
            "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "archive_root": root,
            "target": target or f"train_ckpts/{name}/step_{step:06d}",
            "completed_epochs": 20,
        }

    def test_archive_root_and_joint_restore(self):
        manifest = {
            "rn": self.make_ckpt("rn", target="train_ckpts/rn/step_007820"),
            "mb": self.make_ckpt("mb", target="train_ckpts/mb/step_007820"),
        }
        restore(self.root, self.out, manifest, ["rn", "mb"])
        self.assertTrue(
            (self.out / "train_ckpts/rn/step_007820/metadata.json").is_file()
        )
        self.assertTrue(
            (self.out / "train_ckpts/mb/step_007820/metadata.json").is_file()
        )

    def test_reject_duplicate_target_collision(self):
        manifest = {
            "rn": self.make_ckpt("rn", target="step_007820"),
            "mb": self.make_ckpt("mb", target="step_007820"),
        }
        with self.assertRaisesRegex(ValueError, "Duplicate restore target"):
            restore(self.root, self.out, manifest, ["rn", "mb"])
        self.assertFalse((self.out / "step_007820").exists())

    def test_reject_bad_archive_root_and_target_step(self):
        bad_paths = {
            "abs": dict(self.make_ckpt("abs"), archive_root="/step_007820"),
            "dotdot": dict(self.make_ckpt("dotdot"), archive_root="../step_007820"),
            "dot_root": dict(
                self.make_ckpt("dot_root"), archive_root="a/./step_007820"
            ),
            "empty": dict(self.make_ckpt("empty"), archive_root=""),
            "esc_target": dict(self.make_ckpt("esc_target"), target="../step_007820"),
            "rooted_target": dict(
                self.make_ckpt("rooted_target"), target="/step_007820"
            ),
            "dot_target": dict(
                self.make_ckpt("dot_target"), target="train_ckpts/./step_007820"
            ),
        }
        for key in bad_paths:
            with self.subTest(key=key), self.assertRaisesRegex(
                ValueError, "Invalid (target|archive_root)"
            ):
                restore(self.root, self.out, bad_paths, [key])
        mismatch = {
            "mismatch": self.make_ckpt("mismatch", target="train_ckpts/m/step_000100")
        }
        with self.assertRaisesRegex(ValueError, "Mismatched checkpoint step"):
            restore(self.root, self.out, mismatch, ["mismatch"])

    def test_ccache_variant_archive_root(self):
        entry = self.make_archive("sm120", member="ccache/obj")
        entry["archive_root"] = "ccache"
        entry["target"] = "ccache_sm120"
        manifest = {"ccache_sm120": entry}
        restore(self.root, self.out, manifest, ["ccache_sm120"])
        self.assertEqual((self.out / "ccache_sm120/obj").read_text(), "sm120")

    def make_ddp_ckpt(
        self, name, ddp_size=2, step=3920, include_rank1_rng=True, state_ddp_size=2
    ):
        archive = self.root / (name + ".tgz")
        root = f"step_{step:06d}"
        state = json.dumps(
            dict(
                epoch=20,
                step_in_epoch=0,
                global_step=step,
                base_seed=2026,
                ddp_size=state_ddp_size,
                consumed_train_samples=1000000,
            )
        ).encode()
        files = {
            f"{root}/trainer_state.json": state,
            f"{root}/rank_000000/model.ckpt": b"m",
            f"{root}/rank_000000/optimizer.ckpt": b"o",
            f"{root}/lr_scheduler.ckpt": b"l",
            f"{root}/rng_state_rank_000000.ckpt": b"r0",
            f"{root}/metadata.json": b"{}",
        }
        if include_rank1_rng:
            files[f"{root}/rng_state_rank_000001.ckpt"] = b"r1"
        with tarfile.open(archive, "w:gz") as t:
            for member, data in files.items():
                info = tarfile.TarInfo(member)
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
        return {
            "archive": archive.name,
            "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "archive_root": root,
            "target": f"train_ckpts/{name}/{root}",
            "completed_epochs": 20,
            "ddp_size": ddp_size,
        }

    def test_ddp2_milestone_and_restore(self):
        ddp_periodic = dict(
            epoch=19,
            step_in_epoch=196,
            global_step=3920,
            base_seed=2026,
            ddp_size=2,
            consumed_train_samples=1000000,
        )
        check_milestone(ddp_periodic, 20, ddp_size=2)
        check_milestone(dict(ddp_periodic, epoch=20, step_in_epoch=0), 20, ddp_size=2)
        with self.assertRaisesRegex(ValueError, "ddp_size"):
            check_milestone(dict(ddp_periodic, ddp_size=1), 20, ddp_size=2)

        ok_manifest = {"ddp_ok": self.make_ddp_ckpt("ddp_ok")}
        restore(self.root, self.out, ok_manifest, ["ddp_ok"])
        self.assertTrue(
            (
                self.out / "train_ckpts/ddp_ok/step_003920/rng_state_rank_000001.ckpt"
            ).is_file()
        )
        missing_rng = {
            "ddp_no_r1": self.make_ddp_ckpt("ddp_no_r1", include_rank1_rng=False)
        }
        with self.assertRaisesRegex(ValueError, "rng_state_rank_000001.ckpt"):
            restore(self.root, self.out, missing_rng, ["ddp_no_r1"])
        bad_ddp = {"ddp_mismatch": self.make_ddp_ckpt("ddp_mismatch", state_ddp_size=1)}
        with self.assertRaisesRegex(ValueError, "ddp_size"):
            restore(self.root, self.out, bad_ddp, ["ddp_mismatch"])
