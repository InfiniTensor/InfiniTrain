"""Fast report-format checks. Run: python3 example/cifar10/test_vision_validation.py."""

import json
import re
import tempfile
from pathlib import Path
import unittest

from vision_validation import parse_log, quantile


class ReportTests(unittest.TestCase):
    def test_quantiles(self):
        self.assertEqual(quantile([3, 1, 2], 0.5), 2)
        self.assertAlmostEqual(quantile([1, 3], 0.95), 2.9)

    def parse(self, text, samples=1, phases=()):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.log"
            path.write_text(text)
            return parse_log(path, samples, phases)

    def test_report_fields(self):
        rows, memory, meta = self.parse(
            "sample,0,forward,0.5\nsample,0,total,1.3\n"
            "memory,torch_reserved_MiB,1024\nconv_backend,_ConvBackend.Cudnn\n",
            phases=("forward",),
        )
        self.assertEqual(rows, {0: {"forward": 0.5, "total": 1.3}})
        self.assertEqual(memory, {"torch_reserved_MiB": 1024.0})
        self.assertEqual(meta, {"conv_backend": "_ConvBackend.Cudnn"})

    def test_reject_bad_measurements(self):
        cases = (
            "sample,0,total,0\n",
            "sample,0,total,nan\n",
            "sample,0,total,inf\n",
            "sample,0,total,0.5\nsample,0,total,0.5\n",
            "sample,1,total,0.5\n",
            "sample,0,forward,0.5\n",
            "sample,0,total,0.5\n" "memory,cuda_pool_used_MiB,-13\n",
        )
        for content in cases:
            with self.subTest(content=content), self.assertRaises(ValueError):
                self.parse(content)

    def test_reject_phase_in_formal_measurement(self):
        with self.assertRaises(ValueError):
            self.parse("sample,0,total,0.5\nsample,0,forward,0.4\n")

    def test_model_specs_match_cpp_header(self):
        root = Path(__file__).resolve().parent
        spec = json.loads((root / "model_specs.json").read_text())
        header = (root / "model_specs.h").read_text()

        def read_int(name):
            match = re.search(rf"constexpr int64_t {name}\s*=\s*(\d+);", header)
            self.assertIsNotNone(match, f"Missing {name} in model_specs.h")
            return int(match.group(1))

        self.assertEqual(read_int("kNumClasses"), spec["num_classes"])
        self.assertEqual(read_int("kInputChannels"), spec["input_channels"])
        self.assertEqual(
            read_int("kResNet18StemChannels"), spec["resnet18"]["stem_channels"]
        )
        self.assertEqual(
            read_int("kMobileNetV2StemChannels"), spec["mobilenetv2"]["stem_channels"]
        )
        self.assertEqual(
            read_int("kMobileNetV2LastChannels"), spec["mobilenetv2"]["last_channels"]
        )

        resnet_rows = [
            {
                "name": name,
                "out_channels": int(out_c),
                "blocks": int(blocks),
                "stride": int(stride),
            }
            for name, out_c, blocks, stride in re.findall(
                r'\{"(layer\d+)",\s*(\d+),\s*(\d+),\s*(\d+)\}', header
            )
        ]
        self.assertEqual(resnet_rows, spec["resnet18"]["stages"])

        mbv2_block = re.search(r"kMobileNetV2Stages\{\{(.*?)\}\};", header, re.DOTALL)
        self.assertIsNotNone(mbv2_block)
        mbv2_rows = [
            {
                "expansion": int(exp),
                "out_channels": int(out_c),
                "blocks": int(blocks),
                "stride": int(stride),
            }
            for exp, out_c, blocks, stride in re.findall(
                r"\{(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\}", mbv2_block.group(1)
            )
        ]
        self.assertEqual(mbv2_rows, spec["mobilenetv2"]["stages"])


if __name__ == "__main__":
    unittest.main()
