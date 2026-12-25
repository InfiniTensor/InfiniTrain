"""Regression checks for the file-based CIFAR-10 alignment gates."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .tensor_io import save_itbin_bundle
from .verify_alignment import ToleranceRule, evaluate_pair, verify_multi_step_trajectory
from .check_matrix import check, model_entries, validate_bundle


class AlignmentTest(unittest.TestCase):
    def test_invalid_or_empty(self):
        rule = ToleranceRule("loss", 1e-5, None)
        for value in (np.zeros(0), np.array([np.nan]), np.array([np.inf])):
            self.assertFalse(evaluate_pair("loss", value, value, rule).passed)

    def test_checkpoint_layout_and_integer_precision(self):
        rule = ToleranceRule("checkpoint_exact", 0, 0)
        ref = np.array([2**55], np.int64)
        for actual in [ref + 1, ref.reshape(()), ref.astype(np.float64)]:
            self.assertFalse(evaluate_pair("step", actual, ref, rule).passed)

    def test_trajectory(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ref = root / "ref"
            actual = root / "actual"
            save_itbin_bundle(ref, {"loss_curve": np.array([2.0, 1.0])})
            save_itbin_bundle(actual, {"loss_curve": np.array([2.0, 1.02])})
            rows = verify_multi_step_trajectory(ref, actual, "cpu")
            self.assertTrue(rows[0].passed)
            self.assertFalse(rows[1].passed)
            self.assertTrue(rows[2].passed)
            self.assertAlmostEqual(rows[2].max_abs, 0.02)
            self.assertAlmostEqual(rows[2].rel_l2, 0.02 / np.sqrt(5))

    def test_declared_outputs_only(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "actual"
            save_itbin_bundle(path, {"logits": np.ones(2), "loss": np.zeros(1)})
            manifest = path / "manifest.json"
            saved = json.loads(manifest.read_text())
            names = {"logits", "loss"}
            self.assertEqual(len(validate_bundle(path, names)), 2)
            # A stale payload still exists but the current manifest omits it.
            missing = saved["tensors"].pop("loss")
            manifest.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "Undeclared tensor"):
                validate_bundle(path, names)
            saved["tensors"]["loss"] = saved["tensors"]["logits"]
            manifest.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "Reused tensor"):
                validate_bundle(path, names)
            saved["tensors"]["loss"] = missing
            missing["file"] = "../foreign.bin"
            (path.parent / "foreign.bin").write_bytes(b"stale")
            manifest.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "misplaced tensor"):
                validate_bundle(path, names)

    def test_complete_parameters_and_bn_pairs(self):
        for model, params, pairs, checks in [
            ("resnet18", 62, 20, 166),
            ("mobilenetv2", 158, 52, 422),
        ]:
            initial = {f"param.{i}" for i in range(params)}
            for i in range(pairs):
                initial.update({f"buffer.{i}.running_mean", f"buffer.{i}.running_var"})
            self.assertEqual(len(model_entries(model, initial)), checks)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                model_entries(model, initial - {"buffer.0.running_var"})
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                model_entries(model, initial - {"param.0"})

    def test_missing_matrix_and_self_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertFalse(check(root / "ref", root / "actual", "cpu", root / "out"))
            with self.assertRaises(ValueError):
                check(root, root, "cpu", root / "out")
