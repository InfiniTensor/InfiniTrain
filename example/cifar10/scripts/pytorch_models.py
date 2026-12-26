"""PyTorch reference models matching InfiniTrain CIFAR-10 ResNet-18 and MobileNetV2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "model_config.json"


def load_model_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _make_divisible(v: float, divisor: int = 8) -> int:
    new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class BasicBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        bn_eps: float = 1e-5,
        bn_momentum: float = 0.1,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels, eps=bn_eps, momentum=bn_momentum)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels, eps=bn_eps, momentum=bn_momentum)
        self.downsample: nn.Module | None = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    padding=0,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels, eps=bn_eps, momentum=bn_momentum),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out


class CifarResNet18(nn.Module):
    """CIFAR-10 ResNet-18 matching InfiniTrain key names 1-to-1."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        bn_eps = float(cfg["bn_eps"])
        bn_mom = float(cfg["bn_momentum"])
        stem_ch = int(cfg["stem_out_channels"])
        self.in_channels = stem_ch

        self.conv1 = nn.Conv2d(
            3,
            stem_ch,
            kernel_size=int(cfg["stem_kernel_size"]),
            stride=int(cfg["stem_stride"]),
            padding=int(cfg["stem_padding"]),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(stem_ch, eps=bn_eps, momentum=bn_mom)
        self.relu = nn.ReLU(inplace=False)

        stages = cfg["stages"]
        self.layer1 = self._make_layer(
            stages[0]["out_channels"],
            stages[0]["num_blocks"],
            stages[0]["stride"],
            bn_eps,
            bn_mom,
        )
        self.layer2 = self._make_layer(
            stages[1]["out_channels"],
            stages[1]["num_blocks"],
            stages[1]["stride"],
            bn_eps,
            bn_mom,
        )
        self.layer3 = self._make_layer(
            stages[2]["out_channels"],
            stages[2]["num_blocks"],
            stages[2]["stride"],
            bn_eps,
            bn_mom,
        )
        self.layer4 = self._make_layer(
            stages[3]["out_channels"],
            stages[3]["num_blocks"],
            stages[3]["stride"],
            bn_eps,
            bn_mom,
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten(1)
        self.fc = nn.Linear(int(stages[-1]["out_channels"]), int(cfg["num_classes"]))
        self._init_weights()

    def _make_layer(
        self,
        out_channels: int,
        num_blocks: int,
        stride: int,
        bn_eps: float,
        bn_mom: float,
    ) -> nn.Sequential:
        layers: List[nn.Module] = [
            BasicBlock(self.in_channels, out_channels, stride, bn_eps, bn_mom)
        ]
        self.in_channels = out_channels
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_channels, out_channels, 1, bn_eps, bn_mom))
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        return self.fc(x)


class InvertedResidual(nn.Module):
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
        self.use_res_connect = stride == 1 and in_channels == out_channels
        hidden_dim = int(round(in_channels * expand_ratio))
        layers: List[nn.Module] = []
        if expand_ratio != 1:
            layers.extend(
                [
                    nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(hidden_dim, eps=bn_eps, momentum=bn_momentum),
                    nn.ReLU6(inplace=False),
                ]
            )
        layers.extend(
            [
                nn.Conv2d(
                    hidden_dim,
                    hidden_dim,
                    3,
                    stride,
                    1,
                    groups=hidden_dim,
                    bias=False,
                ),
                nn.BatchNorm2d(hidden_dim, eps=bn_eps, momentum=bn_momentum),
                nn.ReLU6(inplace=False),
                nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
                nn.BatchNorm2d(out_channels, eps=bn_eps, momentum=bn_momentum),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.use_res_connect:
            return x + out
        return out


class CifarMobileNetV2(nn.Module):
    """CIFAR-10 MobileNetV2 matching InfiniTrain key names 1-to-1."""

    def __init__(self, cfg: Dict[str, Any], width_mult: float | None = None) -> None:
        super().__init__()
        wm = float(cfg["width_mult"] if width_mult is None else width_mult)
        bn_eps = float(cfg["bn_eps"])
        bn_mom = float(cfg["bn_momentum"])
        input_channel = _make_divisible(int(cfg["stem_out_channels"]) * wm, 8)
        last_channel = _make_divisible(int(cfg["last_channels"]) * max(1.0, wm), 8)

        features: List[nn.Module] = [
            nn.Sequential(
                nn.Conv2d(
                    3,
                    input_channel,
                    kernel_size=3,
                    stride=int(cfg["stem_stride"]),
                    padding=1,
                    bias=False,
                ),
                nn.BatchNorm2d(input_channel, eps=bn_eps, momentum=bn_mom),
                nn.ReLU6(inplace=False),
            )
        ]

        for t, c, n, s in cfg["inverted_residual_setting"]:
            output_channel = _make_divisible(c * wm, 8)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(
                    InvertedResidual(
                        input_channel,
                        output_channel,
                        stride=stride,
                        expand_ratio=t,
                        bn_eps=bn_eps,
                        bn_momentum=bn_mom,
                    )
                )
                input_channel = output_channel

        features.append(
            nn.Sequential(
                nn.Conv2d(input_channel, last_channel, 1, 1, 0, bias=False),
                nn.BatchNorm2d(last_channel, eps=bn_eps, momentum=bn_mom),
                nn.ReLU6(inplace=False),
            )
        )
        self.features = nn.Sequential(*features)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten(1)
        self.classifier = nn.Linear(last_channel, int(cfg["num_classes"]))
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        return self.classifier(x)


def build_model(
    model_name: str,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    width_mult: float | None = None,
) -> nn.Module:
    cfg = load_model_config(config_path)
    if model_name == "resnet18":
        return CifarResNet18(cfg["resnet18_cifar"])
    if model_name == "mobilenetv2":
        return CifarMobileNetV2(cfg["mobilenetv2_cifar"], width_mult=width_mult)
    raise ValueError(f"Unsupported model: {model_name}")
