"""Single-source vision model definitions and InfiniTrain CKPT I/O helpers.

This module loads structural hyperparameters from `example/cifar10/model_config.json`
so that PyTorch reference runs and InfiniTrain C++ models stay strictly aligned in
architecture, layer shapes, initialization, and state_dict key names.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

# Matches infini_train/src/checkpoint/checkpoint.cc (Checkpoint::SaveStateDict)
CKPT_MAGIC = 0x54504B43  # "CKPT"
CKPT_VERSION = 1

# Matches enum class DataType : int8_t in infini_train/include/datatype.h
DTYPE_TO_INFINI_CODE: dict[torch.dtype, int] = {
    torch.bool: 0,
    torch.uint8: 1,
    torch.int8: 2,
    torch.int16: 4,
    torch.int32: 6,
    torch.int64: 8,
    torch.bfloat16: 9,
    torch.float16: 10,
    torch.float32: 11,
    torch.float64: 12,
}

INFINI_CODE_TO_NUMPY_DTYPE: dict[int, np.dtype] = {
    0: np.dtype(np.bool_),
    1: np.dtype(np.uint8),
    2: np.dtype(np.int8),
    3: np.dtype(np.uint16),
    4: np.dtype(np.int16),
    5: np.dtype(np.uint32),
    6: np.dtype(np.int32),
    7: np.dtype(np.uint64),
    8: np.dtype(np.int64),
    10: np.dtype(np.float16),
    11: np.dtype(np.float32),
    12: np.dtype(np.float64),
}

INFINI_CODE_TO_TORCH_DTYPE: dict[int, torch.dtype] = {
    0: torch.bool,
    1: torch.uint8,
    2: torch.int8,
    4: torch.int16,
    6: torch.int32,
    8: torch.int64,
    9: torch.bfloat16,
    10: torch.float16,
    11: torch.float32,
    12: torch.float64,
}


def default_config_path() -> Path:
    """Return the path to the shared CIFAR-10 model configuration JSON."""
    return Path(__file__).resolve().parent.parent / "model_config.json"


def load_model_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load the shared model and training configuration JSON."""
    path = Path(config_path) if config_path is not None else default_config_path()
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _make_divisible(v: float, divisor: int, min_value: int | None = None) -> int:
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class BasicBlock(nn.Module):
    """Standard ResNet-18 BasicBlock with optional 1x1 projection shortcut."""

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
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes, eps=bn_eps, momentum=bn_momentum)

        self.downsample: nn.Sequential | None = None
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out


class CifarResNet18(nn.Module):
    """CIFAR-10 ResNet-18 matching InfiniTrain's C++ implementation."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        stem = cfg["stem"]
        bn_eps = float(cfg.get("bn_eps", 1e-5))
        bn_momentum = float(cfg.get("bn_momentum", 0.1))

        self.in_planes = int(stem["out_channels"])
        self.conv1 = nn.Conv2d(
            int(stem["in_channels"]),
            self.in_planes,
            kernel_size=int(stem["kernel_size"]),
            stride=int(stem["stride"]),
            padding=int(stem["padding"]),
            bias=bool(stem["bias"]),
        )
        self.bn1 = nn.BatchNorm2d(self.in_planes, eps=bn_eps, momentum=bn_momentum)
        self.relu = nn.ReLU(inplace=False)

        stages = cfg["stages"]
        if len(stages) != 4:
            raise ValueError(f"Expected 4 stages for ResNet-18, got {len(stages)}")
        self.layer1 = self._make_stage(stages[0], bn_eps, bn_momentum)
        self.layer2 = self._make_stage(stages[1], bn_eps, bn_momentum)
        self.layer3 = self._make_stage(stages[2], bn_eps, bn_momentum)
        self.layer4 = self._make_stage(stages[3], bn_eps, bn_momentum)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(int(stages[-1]["out_channels"]), int(cfg["num_classes"]))
        self._init_weights()

    def _make_stage(
        self, stage_cfg: dict[str, Any], bn_eps: float, bn_momentum: float
    ) -> nn.Sequential:
        out_channels = int(stage_cfg["out_channels"])
        num_blocks = int(stage_cfg["num_blocks"])
        first_stride = int(stage_cfg["stride"])
        layers = [
            BasicBlock(
                self.in_planes,
                out_channels,
                stride=first_stride,
                bn_eps=bn_eps,
                bn_momentum=bn_momentum,
            )
        ]
        self.in_planes = out_channels
        for _ in range(1, num_blocks):
            layers.append(
                BasicBlock(
                    self.in_planes,
                    out_channels,
                    stride=1,
                    bn_eps=bn_eps,
                    bn_momentum=bn_momentum,
                )
            )
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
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
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class ConvBNReLU6(nn.Sequential):
    """Conv2d + BatchNorm2d + ReLU6 block with torchvision-compatible keys (0, 1, 2)."""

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
    """MobileNetV2 InvertedResidual block (Expand 1x1 -> DW 3x3 -> Project 1x1)."""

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
            raise ValueError(f"Unsupported InvertedResidual stride: {stride}")
        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = stride == 1 and inp == oup

        layers: list[nn.Module] = []
        if expand_ratio != 1:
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
                    hidden_dim,
                    oup,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False,
                ),
                nn.BatchNorm2d(oup, eps=bn_eps, momentum=bn_momentum),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class CifarMobileNetV2(nn.Module):
    """CIFAR-10 MobileNetV2 (width_mult=1.0) matching InfiniTrain's C++ implementation."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        width_mult = float(cfg.get("width_mult", 1.0))
        round_nearest = int(cfg.get("round_nearest", 8))
        bn_eps = float(cfg.get("bn_eps", 1e-5))
        bn_momentum = float(cfg.get("bn_momentum", 0.1))
        stem = cfg["stem"]

        input_channel = _make_divisible(
            int(stem["out_channels"]) * width_mult, round_nearest
        )
        last_channel = _make_divisible(
            int(cfg["last_channel"]) * max(1.0, width_mult), round_nearest
        )

        features: list[nn.Module] = [
            ConvBNReLU6(
                int(stem["in_channels"]),
                input_channel,
                kernel_size=int(stem["kernel_size"]),
                stride=int(stem["stride"]),
                groups=1,
                bn_eps=bn_eps,
                bn_momentum=bn_momentum,
            )
        ]

        for t, c, n, s in cfg["inverted_residual_setting"]:
            output_channel = _make_divisible(int(c) * width_mult, round_nearest)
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
        self.classifier = nn.Linear(last_channel, int(cfg["num_classes"]))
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
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def build_model(model_name: str, config: dict[str, Any] | None = None) -> nn.Module:
    """Build a CIFAR-10 vision model from the shared configuration."""
    cfg = config if config is not None else load_model_config()
    models_cfg = cfg["models"]
    if model_name == "resnet18":
        return CifarResNet18(models_cfg["resnet18"])
    if model_name == "mobilenetv2":
        return CifarMobileNetV2(models_cfg["mobilenetv2"])
    raise ValueError(
        f"Unsupported model {model_name!r}; expected one of {sorted(models_cfg)}"
    )


def describe_state_dict(model: nn.Module) -> list[dict[str, Any]]:
    """Return ordered key/shape/dtype metadata for state_dict contract checking."""
    summary: list[dict[str, Any]] = []
    param_names = {name for name, _ in model.named_parameters()}
    for name, tensor in model.state_dict().items():
        summary.append(
            {
                "key": name,
                "kind": "parameter" if name in param_names else "buffer",
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype).replace("torch.", ""),
                "numel": int(tensor.numel()),
            }
        )
    return summary


def save_infinitrain_state_dict(
    path: Path | str, state_dict: dict[str, torch.Tensor]
) -> None:
    """Serialize tensors to InfiniTrain's native Checkpoint::SaveStateDictFile format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = list(state_dict.items())
    with out_path.open("wb") as f:
        f.write(struct.pack("<III", CKPT_MAGIC, CKPT_VERSION, len(items)))
        for name, tensor in items:
            t = tensor.detach().cpu().contiguous()
            if t.dtype not in DTYPE_TO_INFINI_CODE:
                raise ValueError(
                    f"Unsupported dtype {t.dtype} for InfiniTrain CKPT key {name!r}"
                )
            dtype_code = DTYPE_TO_INFINI_CODE[t.dtype]
            name_bytes = name.encode("utf-8")
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)
            f.write(struct.pack("<b", dtype_code))
            dims = list(t.shape)
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<q", int(d)))
            if t.dtype == torch.bfloat16:
                raw = t.view(torch.uint16).numpy().tobytes()
            else:
                raw = t.numpy().tobytes()
            f.write(struct.pack("<Q", len(raw)))
            f.write(raw)


def load_infinitrain_state_dict(path: Path | str) -> dict[str, torch.Tensor]:
    """Read tensors from InfiniTrain's native Checkpoint::SaveStateDictFile format."""
    in_path = Path(path)
    result: dict[str, torch.Tensor] = {}
    with in_path.open("rb") as f:
        magic, version, count = struct.unpack("<III", f.read(12))
        if magic != CKPT_MAGIC:
            raise ValueError(f"Invalid CKPT magic {magic:#x} in {in_path}")
        if version != CKPT_VERSION:
            raise ValueError(f"Unsupported CKPT version {version} in {in_path}")
        for _ in range(count):
            (name_len,) = struct.unpack("<I", f.read(4))
            name = f.read(name_len).decode("utf-8")
            (dtype_code,) = struct.unpack("<b", f.read(1))
            (ndim,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack(f"<{ndim}q", f.read(8 * ndim))) if ndim else []
            (nbytes,) = struct.unpack("<Q", f.read(8))
            raw = f.read(nbytes)
            if len(raw) != nbytes:
                raise EOFError(
                    f"Unexpected EOF reading tensor {name!r} ({len(raw)}/{nbytes} B)"
                )
            if dtype_code == 9:  # kBFLOAT16
                arr = np.frombuffer(raw, dtype=np.uint16).copy().reshape(dims)
                tensor = torch.from_numpy(arr).view(torch.bfloat16)
            elif dtype_code in INFINI_CODE_TO_NUMPY_DTYPE:
                np_dtype = INFINI_CODE_TO_NUMPY_DTYPE[dtype_code]
                arr = np.frombuffer(raw, dtype=np_dtype).copy().reshape(dims)
                tensor = torch.from_numpy(arr)
                if dtype_code in INFINI_CODE_TO_TORCH_DTYPE:
                    tensor = tensor.to(INFINI_CODE_TO_TORCH_DTYPE[dtype_code])
            else:
                raise ValueError(
                    f"Unsupported InfiniTrain DataType code {dtype_code} for {name!r}"
                )
            result[name] = tensor
    return result
