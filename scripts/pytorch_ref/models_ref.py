#!/usr/bin/env python3
"""Exact PyTorch CIFAR-10 reference models: `ResNet18CIFAR` and `MobileNetV2CIFAR`.

Architecture Summary (`3 x 32 x 32` CIFAR-10 Input)
===================================================
1. `ResNet18CIFAR` (~11.17M parameters):
   - Stem:
       conv1 : Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False) -> [N, 64, 32, 32]
       bn1   : BatchNorm2d(64, eps=1e-5, momentum=0.1)
       relu  : ReLU()
       (No 3x3 stride-2 MaxPool in CIFAR variant, preserving 32x32 feature map into layer1)
   - Stages (`BasicBlock` counts [2, 2, 2, 2], channels [64, 128, 256, 512]):
       layer1: 2 x BasicBlock(64 -> 64,  stride=1) -> [N, 64,  32, 32]
       layer2: BasicBlock(64 -> 128, stride=2) + BasicBlock(128 -> 128, stride=1) -> [N, 128, 16, 16]
       layer3: BasicBlock(128 -> 256, stride=2) + BasicBlock(256 -> 256, stride=1) -> [N, 256, 8, 8]
       layer4: BasicBlock(256 -> 512, stride=2) + BasicBlock(512 -> 512, stride=1) -> [N, 512, 4, 4]
     Projection shortcut (`downsample`) when `stride != 1` or `in_planes != planes`:
       Conv2d(in_planes, planes, kernel_size=1, stride=stride, padding=0, bias=False) + BatchNorm2d(planes)
   - Head:
       avgpool : AdaptiveAvgPool2d((1, 1)) -> [N, 512, 1, 1]
       flatten : Flatten(start_dim=1)      -> [N, 512]
       fc      : Linear(512, 10, bias=True)-> [N, 10]

2. `MobileNetV2CIFAR` (`width_mult=1.0`, ~2.24M parameters without dropout):
   - Stem (`features.0`):
       Conv2d(3, 32, kernel_size=3, stride=stem_stride(1), padding=1, bias=False)
       + BatchNorm2d(32) + ReLU6 -> [N, 32, 32, 32]
   - Inverted Residual Stages `(t, c, n, s)` for `3x32x32` CIFAR-10:
       Stage 1: t=1, c=16,  n=1, s=1              -> [N, 16,  32, 32] (no 1x1 expand conv when t=1)
       Stage 2: t=6, c=24,  n=2, s=stage2_stride(1)-> [N, 24,  32, 32] (stride 1 for CIFAR 32x32)
       Stage 3: t=6, c=32,  n=3, s=2              -> [N, 32,  16, 16]
       Stage 4: t=6, c=64,  n=4, s=2              -> [N, 64,  8,  8]
       Stage 5: t=6, c=96,  n=3, s=1              -> [N, 96,  8,  8]
       Stage 6: t=6, c=160, n=3, s=2              -> [N, 160, 4,  4]
       Stage 7: t=6, c=320, n=1, s=1              -> [N, 320, 4,  4]
   - Last 1x1 Conv (`features.18`):
       Conv2d(320, 1280, kernel_size=1, stride=1, padding=0, bias=False)
       + BatchNorm2d(1280) + ReLU6 -> [N, 1280, 4, 4]
   - Head:
       avgpool : AdaptiveAvgPool2d((1, 1)) -> [N, 1280, 1, 1]
       flatten : Flatten(start_dim=1)      -> [N, 1280]
       fc      : Linear(1280, 10, bias=True)-> [N, 10]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Dict, List, Sequence, Tuple

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore


CIFAR10_MEAN: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: Tuple[float, float, float] = (0.2023, 0.1994, 0.2010)

# Default MobileNetV2 inverted residual configuration (t, c, n, s) for CIFAR-10 (3x32x32)
MOBILENETV2_CIFAR_SETTINGS: List[Tuple[int, int, int, int]] = [
    # t,   c,  n,  s
    (1, 16, 1, 1),
    (
        6,
        24,
        2,
        1,
    ),  # s=1 on CIFAR-10 (vs s=2 on 224x224 ImageNet) to preserve 4x4 final feature map
    (6, 32, 3, 2),
    (6, 64, 4, 2),
    (6, 96, 3, 1),
    (6, 160, 3, 2),
    (6, 320, 1, 1),
]


def _make_divisible(v: float, divisor: int = 8, min_value: int | None = None) -> int:
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


if torch is not None:

    class BasicBlock(nn.Module):
        expansion: int = 1

        def __init__(
            self,
            in_planes: int,
            planes: int,
            stride: int = 1,
            bn_eps: float = 1e-5,
            bn_momentum: float = 0.1,
        ) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(
                in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
            )
            self.bn1 = nn.BatchNorm2d(planes, eps=bn_eps, momentum=bn_momentum)
            self.relu1 = nn.ReLU(inplace=False)
            self.conv2 = nn.Conv2d(
                planes, planes, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.bn2 = nn.BatchNorm2d(planes, eps=bn_eps, momentum=bn_momentum)
            self.downsample: nn.Module | None = None
            if stride != 1 or in_planes != planes * self.expansion:
                self.downsample = nn.Sequential(
                    nn.Conv2d(
                        in_planes,
                        planes * self.expansion,
                        kernel_size=1,
                        stride=stride,
                        padding=0,
                        bias=False,
                    ),
                    nn.BatchNorm2d(
                        planes * self.expansion, eps=bn_eps, momentum=bn_momentum
                    ),
                )
            self.relu2 = nn.ReLU(inplace=False)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            identity = x if self.downsample is None else self.downsample(x)
            out = self.relu1(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            out = out + identity
            out = self.relu2(out)
            return out

    class ResNet18CIFAR(nn.Module):
        """ResNet-18 CIFAR-10 variant (`3x3` stride-1 stem, no stem MaxPool, 4 stages -> GAP -> FC)."""

        def __init__(
            self,
            num_classes: int = 10,
            in_channels: int = 3,
            base_width: int = 64,
            bn_eps: float = 1e-5,
            bn_momentum: float = 0.1,
        ) -> None:
            super().__init__()
            self.in_planes = base_width
            self.bn_eps = bn_eps
            self.bn_momentum = bn_momentum

            self.conv1 = nn.Conv2d(
                in_channels, base_width, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.bn1 = nn.BatchNorm2d(base_width, eps=bn_eps, momentum=bn_momentum)
            self.relu = nn.ReLU(inplace=False)

            self.layer1 = self._make_layer(base_width, num_blocks=2, stride=1)
            self.layer2 = self._make_layer(base_width * 2, num_blocks=2, stride=2)
            self.layer3 = self._make_layer(base_width * 4, num_blocks=2, stride=2)
            self.layer4 = self._make_layer(base_width * 8, num_blocks=2, stride=2)

            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.flatten = nn.Flatten(start_dim=1, end_dim=-1)
            self.fc = nn.Linear(
                base_width * 8 * BasicBlock.expansion, num_classes, bias=True
            )
            self.reset_parameters_kaiming()

        def _make_layer(
            self, planes: int, num_blocks: int, stride: int
        ) -> nn.Sequential:
            strides = [stride] + [1] * (num_blocks - 1)
            blocks: List[nn.Module] = []
            for s in strides:
                blocks.append(
                    BasicBlock(
                        self.in_planes,
                        planes,
                        stride=s,
                        bn_eps=self.bn_eps,
                        bn_momentum=self.bn_momentum,
                    )
                )
                self.in_planes = planes * BasicBlock.expansion
            return nn.Sequential(*blocks)

        def reset_parameters_kaiming(self) -> None:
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

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.layer1(out)
            out = self.layer2(out)
            out = self.layer3(out)
            out = self.layer4(out)
            out = self.avgpool(out)
            out = self.flatten(out)
            out = self.fc(out)
            return out

    class ConvBNReLU6(nn.Sequential):
        def __init__(
            self,
            in_planes: int,
            out_planes: int,
            kernel_size: int = 3,
            stride: int = 1,
            groups: int = 1,
            bn_eps: float = 1e-5,
            bn_momentum: float = 0.1,
        ) -> None:
            padding = (kernel_size - 1) // 2
            super().__init__(
                nn.Conv2d(
                    in_planes,
                    out_planes,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    groups=groups,
                    bias=False,
                ),
                nn.BatchNorm2d(out_planes, eps=bn_eps, momentum=bn_momentum),
                nn.ReLU6(inplace=False),
            )

    class InvertedResidual(nn.Module):
        def __init__(
            self,
            inp: int,
            oup: int,
            stride: int,
            expand_ratio: int,
            bn_eps: float = 1e-5,
            bn_momentum: float = 0.1,
        ) -> None:
            super().__init__()
            if stride not in (1, 2):
                raise ValueError(
                    f"InvertedResidual stride must be 1 or 2, got {stride}"
                )
            self.stride = stride
            hidden_dim = int(round(inp * expand_ratio))
            self.use_res_connect = self.stride == 1 and inp == oup

            layers: List[nn.Module] = []
            if expand_ratio != 1:
                # 1x1 pointwise expansion
                layers.append(
                    ConvBNReLU6(
                        inp,
                        hidden_dim,
                        kernel_size=1,
                        stride=1,
                        groups=1,
                        bn_eps=bn_eps,
                        bn_momentum=bn_momentum,
                    )
                )
            # 3x3 depthwise convolution (groups = hidden_dim) + linear 1x1 projection
            layers.extend(
                [
                    ConvBNReLU6(
                        hidden_dim,
                        hidden_dim,
                        kernel_size=3,
                        stride=stride,
                        groups=hidden_dim,
                        bn_eps=bn_eps,
                        bn_momentum=bn_momentum,
                    ),
                    nn.Conv2d(
                        hidden_dim, oup, kernel_size=1, stride=1, padding=0, bias=False
                    ),
                    nn.BatchNorm2d(oup, eps=bn_eps, momentum=bn_momentum),
                ]
            )
            self.conv = nn.Sequential(*layers)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            out = self.conv(x)
            if self.use_res_connect:
                return x + out
            return out

    class MobileNetV2CIFAR(nn.Module):
        """MobileNetV2 (`width_mult=1.0`) adapted for `3x32x32` CIFAR-10 without Dropout."""

        def __init__(
            self,
            num_classes: int = 10,
            width_mult: float = 1.0,
            stem_stride: int = 1,
            stage2_stride: int = 1,
            dropout: float = 0.0,
            bn_eps: float = 1e-5,
            bn_momentum: float = 0.1,
        ) -> None:
            super().__init__()
            input_channel = _make_divisible(32 * width_mult, 8)
            last_channel = _make_divisible(1280 * max(1.0, width_mult), 8)

            inverted_residual_setting = [
                (1, 16, 1, 1),
                (6, 24, 2, stage2_stride),
                (6, 32, 3, 2),
                (6, 64, 4, 2),
                (6, 96, 3, 1),
                (6, 160, 3, 2),
                (6, 320, 1, 1),
            ]

            features: List[nn.Module] = [
                ConvBNReLU6(
                    3,
                    input_channel,
                    kernel_size=3,
                    stride=stem_stride,
                    groups=1,
                    bn_eps=bn_eps,
                    bn_momentum=bn_momentum,
                )
            ]
            for t, c, n, s in inverted_residual_setting:
                output_channel = _make_divisible(c * width_mult, 8)
                for i in range(n):
                    stride = s if i == 0 else 1
                    features.append(
                        InvertedResidual(
                            input_channel,
                            output_channel,
                            stride=stride,
                            expand_ratio=t,
                            bn_eps=bn_eps,
                            bn_momentum=bn_momentum,
                        )
                    )
                    input_channel = output_channel

            features.append(
                ConvBNReLU6(
                    input_channel,
                    last_channel,
                    kernel_size=1,
                    stride=1,
                    groups=1,
                    bn_eps=bn_eps,
                    bn_momentum=bn_momentum,
                )
            )
            self.features = nn.Sequential(*features)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.flatten = nn.Flatten(start_dim=1, end_dim=-1)
            self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else None
            self.classifier = nn.Linear(last_channel, num_classes, bias=True)
            self.reset_parameters_kaiming()

        def reset_parameters_kaiming(self) -> None:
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
            out = self.features(x)
            out = self.avgpool(out)
            out = self.flatten(out)
            if self.dropout is not None:
                out = self.dropout(out)
            out = self.classifier(out)
            return out


def build_model(name: str, num_classes: int = 10, **kwargs: Any) -> "nn.Module":
    if torch is None:
        raise RuntimeError(
            "PyTorch is required to instantiate `ResNet18CIFAR` or `MobileNetV2CIFAR`."
        )
    key = name.lower().replace("-", "").replace("_", "")
    if key in ("resnet18", "resnet18cifar"):
        return ResNet18CIFAR(num_classes=num_classes, **kwargs)
    if key in ("mobilenetv2", "mobilenetv2cifar"):
        return MobileNetV2CIFAR(num_classes=num_classes, **kwargs)
    raise ValueError(f"Unknown model name: {name!r}")


def get_static_architecture_spec() -> Dict[str, Any]:
    """Pure-Python analytical parameter count & shape summary (runs even without PyTorch)."""
    # Analytical parameter calculation for ResNet-18 CIFAR
    rn_params = 3 * 64 * 3 * 3 + 2 * 64  # stem conv1 + bn1
    in_c = 64
    for out_c, n_blocks, s0 in [(64, 2, 1), (128, 2, 2), (256, 2, 2), (512, 2, 2)]:
        for i in range(n_blocks):
            c_in = in_c if i == 0 else out_c
            rn_params += c_in * out_c * 9 + 2 * out_c  # conv1 + bn1
            rn_params += out_c * out_c * 9 + 2 * out_c  # conv2 + bn2
            if (i == 0) and (s0 != 1 or c_in != out_c):
                rn_params += c_in * out_c * 1 + 2 * out_c  # 1x1 shortcut + bn
        in_c = out_c
    rn_params += 512 * 10 + 10  # fc weight + bias

    # Analytical parameter calculation for MobileNetV2 (width_mult=1.0, num_classes=10)
    mv_params = 3 * 32 * 9 + 2 * 32  # stem 3x3 + bn
    c_prev = 32
    for t, c_out, n_rep, _s in MOBILENETV2_CIFAR_SETTINGS:
        for _ in range(n_rep):
            hid = c_prev * t
            if t != 1:
                mv_params += c_prev * hid * 1 + 2 * hid  # 1x1 expand + bn
            mv_params += hid * 1 * 9 + 2 * hid  # 3x3 depthwise (groups=hid) + bn
            mv_params += hid * c_out * 1 + 2 * c_out  # 1x1 project + bn
            c_prev = c_out
    mv_params += 320 * 1280 * 1 + 2 * 1280  # last 1x1 conv + bn
    mv_params += 1280 * 10 + 10  # classifier linear

    return {
        "cifar10_normalization": {"mean": list(CIFAR10_MEAN), "std": list(CIFAR10_STD)},
        "resnet18_cifar": {
            "input_shape": [1, 3, 32, 32],
            "stem": "Conv2d(3, 64, k=3, s=1, p=1, bias=False) + BN(64) + ReLU (no MaxPool)",
            "stages": [
                {
                    "name": "layer1",
                    "blocks": 2,
                    "channels": 64,
                    "stride": 1,
                    "out_hw": [32, 32],
                },
                {
                    "name": "layer2",
                    "blocks": 2,
                    "channels": 128,
                    "stride": 2,
                    "out_hw": [16, 16],
                },
                {
                    "name": "layer3",
                    "blocks": 2,
                    "channels": 256,
                    "stride": 2,
                    "out_hw": [8, 8],
                },
                {
                    "name": "layer4",
                    "blocks": 2,
                    "channels": 512,
                    "stride": 2,
                    "out_hw": [4, 4],
                },
            ],
            "head": "AdaptiveAvgPool2d(1,1) -> Flatten(1) -> Linear(512, 10, bias=True)",
            "trainable_parameters": rn_params,
        },
        "mobilenetv2_cifar": {
            "input_shape": [1, 3, 32, 32],
            "width_mult": 1.0,
            "stem": "Conv2d(3, 32, k=3, s=1, p=1, bias=False) + BN(32) + ReLU6",
            "inverted_residual_settings_t_c_n_s": [
                list(x) for x in MOBILENETV2_CIFAR_SETTINGS
            ],
            "last_conv": "Conv2d(320, 1280, k=1, s=1, p=0, bias=False) + BN(1280) + ReLU6",
            "head": "AdaptiveAvgPool2d(1,1) -> Flatten(1) -> Linear(1280, 10, bias=True)",
            "trainable_parameters": mv_params,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect or smoke-test ResNet18CIFAR & MobileNetV2CIFAR."
    )
    parser.add_argument(
        "--describe", action="store_true", help="Print JSON architecture specification."
    )
    parser.add_argument(
        "--export-config",
        type=str,
        default=None,
        help="Export shared JSON architecture config.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run analytical (and PyTorch if installed) checks.",
    )
    args = parser.parse_args(argv)

    spec = get_static_architecture_spec()
    if args.export_config is not None:
        from pathlib import Path

        out_p = Path(args.export_config)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Exported shared model architecture config to {out_p}")
        return 0
    if args.describe:
        print(json.dumps(spec, indent=2))
        return 0

    if args.self_test:
        assert spec["resnet18_cifar"]["trainable_parameters"] == 11_173_962
        assert spec["mobilenetv2_cifar"]["trainable_parameters"] == 2_236_682
        if torch is not None:
            torch.manual_seed(2026)
            x = torch.randn(2, 3, 32, 32)
            for mname, expected_p in [
                ("resnet18", 11_173_962),
                ("mobilenetv2", 2_236_682),
            ]:
                m = build_model(mname)
                actual_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
                assert (
                    actual_p == expected_p
                ), f"{mname}: got {actual_p}, expected {expected_p}"
                y = m(x)
                assert tuple(y.shape) == (2, 10)
            print(
                "[PASS] models_ref.py self-test passed (analytical + PyTorch forward verified)."
            )
        else:
            print(
                "[PASS] models_ref.py analytical self-test passed "
                "(ResNet18CIFAR=11,173,962 params; MobileNetV2CIFAR=2,236,682 params)."
            )
        return 0

    print(json.dumps(spec, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
