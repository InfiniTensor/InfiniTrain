"""Validate CPU FP32 weight interchange without a dataset or accelerator."""

import io
from pathlib import Path
import tempfile
import unittest

import torch

from .convert_weights import convert, read_native, write_native


class WeightFileTest(unittest.TestCase):
    def setUp(self):
        self.state = {
            "conv.weight": torch.arange(12, dtype=torch.float32).view(3, 4).t(),
            "bn.running_var": torch.tensor([1.0, 0.5]),
            "bn.num_batches_tracked": torch.tensor(42),
        }
        file = io.BytesIO()
        write_native(file, self.state, self.state)
        self.valid = file.getvalue()

    def test_round_trip_noncontiguous_tensor(self):
        result = read_native(io.BytesIO(self.valid), self.state, 42)
        for key, value in self.state.items():
            self.assertTrue(torch.equal(result[key], value))
        self.assertNotIn(b"num_batches_tracked", self.valid)

    def test_damaged_file(self):
        for payload in [
            self.valid[:-1],
            self.valid + b"extra",
            self.valid[:7],
            b"ABCD" + self.valid[4:],
            self.valid.replace(b"conv.weight", b"fake.weight"),
        ]:
            with self.assertRaises(ValueError):
                read_native(io.BytesIO(payload), self.state, 42)

    def test_invalid_state(self):
        for key, value in [
            ("conv.weight", torch.zeros(4, 3, dtype=torch.float64)),
            ("conv.weight", torch.zeros(3, 4)),
            ("bn.running_var", torch.tensor([0.0, -1.0])),
            ("bn.running_var", torch.tensor([float("nan"), 1.0])),
            ("bn.num_batches_tracked", torch.tensor(-1)),
            ("extra", torch.ones(1)),
        ]:
            with self.assertRaises(ValueError):
                write_native(io.BytesIO(), {**self.state, key: value}, self.state)

    def test_existing_file_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "model.bin"
            source = Path(tmp) / "input.pt"
            dest.write_bytes(self.valid)
            torch.save(self.state, source)
            with self.assertRaises(FileExistsError):
                convert("mobilenetv2", source, dest, "to-native")
            self.assertEqual(dest.read_bytes(), self.valid)
            invalid = Path(tmp) / "invalid.bin"
            with self.assertRaises(ValueError):
                convert("mobilenetv2", source, invalid, "to-native")
            self.assertFalse(invalid.exists())
