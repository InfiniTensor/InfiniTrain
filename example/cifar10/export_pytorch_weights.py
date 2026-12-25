#!/usr/bin/env python3
"""Export PyTorch CIFAR-10 ResNet-18 / MobileNetV2 weights to InfiniTrain formats.

Writes both:
  1. InfiniTrain native `CKPT` state-dict binary (`<model>.ckpt`, loadable via
     `infini_train::Checkpoint::LoadStateDictFile(...)`).
  2. Zero-dependency `.itbin` bundle (`<model>_itbin/`, loadable via
     `infini_train::cifar10::LoadItbinBundle(...)`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import sys
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

CKPT_MAGIC = 0x54504B43  # "CKPT" little-endian
CKPT_VERSION = 1
ITBIN_MAGIC = b"ITBN"
ITBIN_VERSION = 1

# InfiniTrain DataType enum values (infini_train/include/datatype.h)
INFINITRAIN_DTYPE_INT64 = 8
INFINITRAIN_DTYPE_BFLOAT16 = 9
INFINITRAIN_DTYPE_FLOAT16 = 10
INFINITRAIN_DTYPE_FLOAT32 = 11
INFINITRAIN_DTYPE_FLOAT64 = 12


def _make_divisible(v: float, divisor: int = 8) -> int:
    new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def build_pytorch_cifar_model(model_name: str, num_classes: int = 10) -> "nn.Module":
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is required to instantiate reference models.")

    if model_name == "resnet18":

        class BasicBlock(nn.Module):
            def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
                super().__init__()
                self.conv1 = nn.Conv2d(
                    in_planes, planes, 3, stride=stride, padding=1, bias=False
                )
                self.bn1 = nn.BatchNorm2d(planes)
                self.relu1 = nn.ReLU(inplace=False)
                self.conv2 = nn.Conv2d(
                    planes, planes, 3, stride=1, padding=1, bias=False
                )
                self.bn2 = nn.BatchNorm2d(planes)
                self.downsample = None
                if stride != 1 or in_planes != planes:
                    self.downsample = nn.Sequential(
                        nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                        nn.BatchNorm2d(planes),
                    )
                self.relu2 = nn.ReLU(inplace=False)

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                identity = x if self.downsample is None else self.downsample(x)
                out = self.relu1(self.bn1(self.conv1(x)))
                out = self.bn2(self.conv2(out))
                return self.relu2(out + identity)

        class ResNet18CIFAR(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.in_planes = 64
                self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(64)
                self.relu = nn.ReLU(inplace=False)
                self.layer1 = self._make_layer(64, 2, 1)
                self.layer2 = self._make_layer(128, 2, 2)
                self.layer3 = self._make_layer(256, 2, 2)
                self.layer4 = self._make_layer(512, 2, 2)
                self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
                self.flatten = nn.Flatten(1, -1)
                self.fc = nn.Linear(512, num_classes, bias=True)
                for m in self.modules():
                    if isinstance(m, nn.Conv2d):
                        nn.init.kaiming_normal_(
                            m.weight, mode="fan_out", nonlinearity="relu"
                        )
                    elif isinstance(m, nn.BatchNorm2d):
                        nn.init.ones_(m.weight)
                        nn.init.zeros_(m.bias)
                    elif isinstance(m, nn.Linear):
                        bound = 1.0 / math.sqrt(m.weight.size(1))
                        nn.init.uniform_(m.weight, -bound, bound)
                        if m.bias is not None:
                            nn.init.uniform_(m.bias, -bound, bound)

            def _make_layer(
                self, planes: int, blocks: int, stride: int
            ) -> nn.Sequential:
                layers: List[nn.Module] = []
                for s in [stride] + [1] * (blocks - 1):
                    layers.append(BasicBlock(self.in_planes, planes, s))
                    self.in_planes = planes
                return nn.Sequential(*layers)

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                out = self.relu(self.bn1(self.conv1(x)))
                out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
                return self.fc(self.flatten(self.avgpool(out)))

        return ResNet18CIFAR()

    if model_name == "mobilenetv2":

        class ConvBNReLU6(nn.Sequential):
            def __init__(
                self, in_p: int, out_p: int, k: int = 3, s: int = 1, g: int = 1
            ) -> None:
                super().__init__(
                    nn.Conv2d(
                        in_p,
                        out_p,
                        k,
                        stride=s,
                        padding=(k - 1) // 2,
                        groups=g,
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_p),
                    nn.ReLU6(inplace=False),
                )

        class InvertedResidual(nn.Module):
            def __init__(self, inp: int, oup: int, stride: int, expand: int) -> None:
                super().__init__()
                self.use_res_connect = stride == 1 and inp == oup
                hidden = int(round(inp * expand))
                layers: List[nn.Module] = []
                if expand != 1:
                    layers.append(ConvBNReLU6(inp, hidden, k=1, s=1, g=1))
                layers.extend(
                    [
                        ConvBNReLU6(hidden, hidden, k=3, s=stride, g=hidden),
                        nn.Conv2d(hidden, oup, 1, stride=1, padding=0, bias=False),
                        nn.BatchNorm2d(oup),
                    ]
                )
                self.conv = nn.Sequential(*layers)

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                out = self.conv(x)
                return x + out if self.use_res_connect else out

        class MobileNetV2CIFAR(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                in_c = _make_divisible(32)
                last_c = _make_divisible(1280)
                settings = [
                    (1, 16, 1, 1),
                    (6, 24, 2, 1),
                    (6, 32, 3, 2),
                    (6, 64, 4, 2),
                    (6, 96, 3, 1),
                    (6, 160, 3, 2),
                    (6, 320, 1, 1),
                ]
                feats: List[nn.Module] = [ConvBNReLU6(3, in_c, k=3, s=1, g=1)]
                for t, c, n, s in settings:
                    out_c = _make_divisible(c)
                    for i in range(n):
                        feats.append(
                            InvertedResidual(in_c, out_c, s if i == 0 else 1, t)
                        )
                        in_c = out_c
                feats.append(ConvBNReLU6(in_c, last_c, k=1, s=1, g=1))
                self.features = nn.Sequential(*feats)
                self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
                self.flatten = nn.Flatten(1, -1)
                self.classifier = nn.Linear(last_c, num_classes, bias=True)
                for m in self.modules():
                    if isinstance(m, nn.Conv2d):
                        nn.init.kaiming_normal_(
                            m.weight, mode="fan_out", nonlinearity="relu"
                        )
                    elif isinstance(m, nn.BatchNorm2d):
                        nn.init.ones_(m.weight)
                        nn.init.zeros_(m.bias)
                    elif isinstance(m, nn.Linear):
                        nn.init.normal_(m.weight, 0.0, 0.01)
                        if m.bias is not None:
                            nn.init.zeros_(m.bias)

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                return self.classifier(self.flatten(self.avgpool(self.features(x))))

        return MobileNetV2CIFAR()

    raise ValueError(f"Unsupported model: {model_name!r}")


def _numpy_to_ckpt_entry(arr: np.ndarray) -> Tuple[int, Tuple[int, ...], bytes]:
    contig = np.ascontiguousarray(arr)
    if contig.dtype == np.float32:
        dt = INFINITRAIN_DTYPE_FLOAT32
        payload = contig.astype("<f4", copy=False).tobytes()
    elif contig.dtype == np.float16:
        dt = INFINITRAIN_DTYPE_FLOAT16
        payload = contig.astype("<f2", copy=False).tobytes()
    elif contig.dtype == np.float64:
        dt = INFINITRAIN_DTYPE_FLOAT64
        payload = contig.astype("<f8", copy=False).tobytes()
    elif contig.dtype == np.int64:
        dt = INFINITRAIN_DTYPE_INT64
        payload = contig.astype("<i8", copy=False).tobytes()
    else:
        raise TypeError(f"Unsupported array dtype for CKPT export: {contig.dtype}")
    return dt, tuple(int(d) for d in contig.shape), payload


def save_infinitrain_ckpt(path: Path, state_dict: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(state_dict.keys())
    with path.open("wb") as f:
        f.write(struct.pack("<III", CKPT_MAGIC, CKPT_VERSION, len(keys)))
        for name in keys:
            name_bytes = name.encode("utf-8")
            dt, shape, payload = _numpy_to_ckpt_entry(state_dict[name])
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)
            f.write(struct.pack("<bI", dt, len(shape)))
            if shape:
                f.write(struct.pack(f"<{len(shape)}q", *shape))
            f.write(struct.pack("<Q", len(payload)))
            f.write(payload)


def save_itbin_bundle_minimal(
    bundle_dir: Path, state_dict: Mapping[str, np.ndarray]
) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    entries = {}
    for key in sorted(state_dict.keys()):
        arr = np.ascontiguousarray(state_dict[key], dtype="<f4")
        fname = f"{key.replace('/', '__')}.itbin"
        shape = tuple(int(d) for d in arr.shape)
        payload = arr.tobytes()
        with (bundle_dir / fname).open("wb") as f:
            f.write(struct.pack("<4sIII", ITBIN_MAGIC, ITBIN_VERSION, 0, len(shape)))
            if shape:
                f.write(struct.pack(f"<{len(shape)}q", *shape))
            f.write(payload)
        entries[key] = {"file": fname, "dtype": "float32", "shape": list(shape)}

    manifest = {"format": "itbin_bundle_v1", "metadata": {}, "tensors": entries}
    (bundle_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )


def export_one_model(
    model_name: str,
    out_dir: Path,
    seed: int = 42,
    pt_path: Optional[Path] = None,
) -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required to export model weights.")
    torch.manual_seed(seed)
    model = build_pytorch_cifar_model(model_name)
    if pt_path is not None:
        loaded = torch.load(pt_path, map_location="cpu")
        if isinstance(loaded, dict) and "state_dict" in loaded:
            loaded = loaded["state_dict"]
        model.load_state_dict(loaded, strict=False)

    np_sd: Dict[str, np.ndarray] = {}
    for key, val in model.state_dict().items():
        if key.endswith("num_batches_tracked"):
            continue
        np_sd[key] = val.detach().cpu().to(torch.float32).numpy()

    ckpt_file = out_dir / f"{model_name}_init.ckpt"
    itbin_dir = out_dir / f"{model_name}_init_itbin"
    save_infinitrain_ckpt(ckpt_file, np_sd)
    save_itbin_bundle_minimal(itbin_dir, np_sd)
    print(f"[OK] Exported {model_name} ({len(np_sd)} tensors) -> {ckpt_file}")


def run_self_test() -> None:
    import tempfile

    cfg_path = Path(__file__).resolve().parent / "arch_config.json"
    assert cfg_path.is_file(), f"Missing shared arch_config.json at {cfg_path}"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["resnet18_cifar"]["trainable_parameters"] == 11173962
    assert cfg["mobilenetv2_cifar"]["trainable_parameters"] == 2236682

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dummy = {
            "conv1.weight": np.ones((4, 3, 3, 3), dtype=np.float32),
            "bn1.running_mean": np.zeros((4,), dtype=np.float32),
        }
        ckpt_path = root / "dummy.ckpt"
        save_infinitrain_ckpt(ckpt_path, dummy)
        raw = ckpt_path.read_bytes()
        magic, ver, cnt = struct.unpack_from("<III", raw, 0)
        assert (magic, ver, cnt) == (CKPT_MAGIC, CKPT_VERSION, 2)
        save_itbin_bundle_minimal(root / "itbin", dummy)
        assert (root / "itbin" / "manifest.json").is_file()
    print("[PASS] export_pytorch_weights.py self-test passed.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export PyTorch CIFAR-10 weights to InfiniTrain .ckpt & .itbin."
    )
    parser.add_argument(
        "--model",
        choices=["resnet18", "mobilenetv2", "all"],
        default="all",
        help="Model architecture to export.",
    )
    parser.add_argument(
        "--pt-path",
        type=Path,
        default=None,
        help="Optional PyTorch .pt/.pth state_dict file to convert.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "weights",
        help="Output directory (default: example/cifar10/weights/).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Init RNG seed.")
    parser.add_argument(
        "--self-test", action="store_true", help="Run built-in format self-test."
    )
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    targets = ["resnet18", "mobilenetv2"] if args.model == "all" else [args.model]
    for name in targets:
        export_one_model(name, args.out_dir, seed=args.seed, pt_path=args.pt_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
