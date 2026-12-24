"""PyTorch reference models parsed from the shared example/cifar10/model_config.json.

Architecture, layer shapes, initialization, and state_dict key names match
example/cifar10/models.{h,cc} 1-to-1.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "model_config.json"


def load_model_configs(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def make_divisible(v: float, divisor: int, min_value: int | None = None) -> int:
    """Matches torchvision.models._utils._make_divisible and C++ MakeDivisible."""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class BasicBlock(nn.Module):
    """CIFAR-10 ResNet-18 residual BasicBlock."""

    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        stride: int = 1,
        bn_eps: float = 1e-5,
        bn_momentum: float = 0.1,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_planes, eps=bn_eps, momentum=bn_momentum)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(
            out_planes,
            out_planes,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_planes, eps=bn_eps, momentum=bn_momentum)

        self.downsample: nn.Module | None = None
        if stride != 1 or in_planes != out_planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    out_planes,
                    kernel_size=1,
                    stride=stride,
                    padding=0,
                    bias=False,
                ),
                nn.BatchNorm2d(out_planes, eps=bn_eps, momentum=bn_momentum),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        out = self.relu(out)
        return out


class ResNet18(nn.Module):
    """CIFAR-10 ResNet-18 matching example/cifar10/models.cc."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        stem = cfg["stem"]
        bn_eps = float(cfg["bn_eps"])
        bn_momentum = float(cfg["bn_momentum"])

        self.conv1 = nn.Conv2d(
            int(cfg["in_channels"]),
            int(stem["out_channels"]),
            kernel_size=int(stem["kernel_size"]),
            stride=int(stem["stride"]),
            padding=int(stem["padding"]),
            bias=bool(stem["bias"]),
        )
        self.bn1 = nn.BatchNorm2d(
            int(stem["out_channels"]), eps=bn_eps, momentum=bn_momentum
        )
        self.relu = nn.ReLU(inplace=False)

        in_planes = int(stem["out_channels"])
        self._stage_names: list[str] = []
        for stage in cfg["stages"]:
            name = str(stage["name"])
            out_channels = int(stage["out_channels"])
            num_blocks = int(stage["blocks"])
            first_stride = int(stage["stride"])
            blocks: list[nn.Module] = []
            for b in range(num_blocks):
                stride = first_stride if b == 0 else 1
                blocks.append(
                    BasicBlock(
                        in_planes,
                        out_channels,
                        stride=stride,
                        bn_eps=bn_eps,
                        bn_momentum=bn_momentum,
                    )
                )
                in_planes = out_channels
            setattr(self, name, nn.Sequential(*blocks))
            self._stage_names.append(name)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten(1)
        self.fc = nn.Linear(in_planes, int(cfg["num_classes"]), bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                bound = 1.0 / math.sqrt(m.in_features)
                nn.init.uniform_(m.weight, -bound, bound)
                if m.bias is not None:
                    nn.init.uniform_(m.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        for name in self._stage_names:
            x = getattr(self, name)(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


def _make_conv_bn_relu6(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    stride: int = 1,
    groups: int = 1,
    bn_eps: float = 1e-5,
    bn_momentum: float = 0.1,
) -> nn.Sequential:
    padding = (kernel_size - 1) // 2
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels, eps=bn_eps, momentum=bn_momentum),
        nn.ReLU6(inplace=False),
    )


class InvertedResidual(nn.Module):
    """MobileNetV2 inverted residual bottleneck block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        expand_ratio: int,
        bn_eps: float = 1e-5,
        bn_momentum: float = 0.1,
    ) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {stride}")
        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.append(
                _make_conv_bn_relu6(
                    in_channels,
                    hidden_dim,
                    kernel_size=1,
                    stride=1,
                    groups=1,
                    bn_eps=bn_eps,
                    bn_momentum=bn_momentum,
                )
            )
        layers.extend(
            [
                _make_conv_bn_relu6(
                    hidden_dim,
                    hidden_dim,
                    kernel_size=3,
                    stride=stride,
                    groups=hidden_dim,
                    bn_eps=bn_eps,
                    bn_momentum=bn_momentum,
                ),
                nn.Conv2d(
                    hidden_dim,
                    out_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels, eps=bn_eps, momentum=bn_momentum),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2(nn.Module):
    """CIFAR-10 MobileNetV2 matching example/cifar10/models.cc.

    Differs from ImageNet torchvision MobileNetV2 in two documented ways:
      1. Stem stride=1 and stage-2 stride=1 to preserve spatial resolution on
         32x32 CIFAR-10 images.
      2. Classifier head omits Dropout(0.2) (no Dropout op in InfiniTrain;
         keeps forward/backward numerical alignment deterministic).
    """

    def __init__(self, cfg: dict[str, Any], width_mult: float | None = None) -> None:
        super().__init__()
        wm = float(cfg["width_mult"] if width_mult is None else width_mult)
        round_nearest = int(cfg["round_nearest"])
        stem = cfg["stem"]
        bn_eps = float(cfg["bn_eps"])
        bn_momentum = float(cfg["bn_momentum"])

        if wm <= 0.0:
            raise ValueError(f"MobileNetV2 width_mult must be > 0, got {wm}")
        if float(cfg.get("dropout", 0.0)) != 0.0:
            raise ValueError(
                "MobileNetV2 classifier omits Dropout (expected dropout == 0.0)"
            )
        stem_ks = int(stem["kernel_size"])
        if int(stem["padding"]) != (stem_ks - 1) // 2:
            raise ValueError(
                "MobileNetV2 stem expects same-padding (kernel_size - 1) // 2"
            )
        if bool(stem["bias"]):
            raise ValueError("MobileNetV2 stem conv expects bias == false")

        input_channel = make_divisible(int(stem["out_channels"]) * wm, round_nearest)
        last_channel = make_divisible(
            int(cfg["last_channel"]) * max(1.0, wm), round_nearest
        )

        features: list[nn.Module] = [
            _make_conv_bn_relu6(
                int(cfg["in_channels"]),
                input_channel,
                kernel_size=int(stem["kernel_size"]),
                stride=int(stem["stride"]),
                groups=1,
                bn_eps=bn_eps,
                bn_momentum=bn_momentum,
            )
        ]

        for t, c, n, s in cfg["inverted_residual_setting"]:
            output_channel = make_divisible(int(c) * wm, round_nearest)
            for i in range(int(n)):
                stride = int(s) if i == 0 else 1
                features.append(
                    InvertedResidual(
                        input_channel,
                        output_channel,
                        stride=stride,
                        expand_ratio=int(t),
                        bn_eps=bn_eps,
                        bn_momentum=bn_momentum,
                    )
                )
                input_channel = output_channel

        features.append(
            _make_conv_bn_relu6(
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
        self.flatten = nn.Flatten(1)
        self.classifier = nn.Linear(last_channel, int(cfg["num_classes"]), bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.classifier(x)
        return x


def build_model(
    model_name: str,
    config_path: str | Path | None = None,
    width_mult: float | None = None,
) -> nn.Module:
    configs = load_model_configs(config_path)
    if model_name == "resnet18":
        return ResNet18(configs["resnet18"])
    if model_name == "mobilenet_v2":
        return MobileNetV2(configs["mobilenet_v2"], width_mult=width_mult)
    raise ValueError(
        f"Unsupported model '{model_name}'; expected 'resnet18' or 'mobilenet_v2'"
    )
