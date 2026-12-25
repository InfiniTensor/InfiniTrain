#!/usr/bin/env python3
"""Generate end-to-end PyTorch alignment references for T2-2-2.

验收项对应：forward logits / CrossEntropyLoss / Conv2d·BN·Linear 参数梯度 /
一次 Optimizer Step 后参数 / BN running statistics / 多 step loss 趋势 /
不同 batch size。所有量逐个存为 .bin（或 .npy），并由 manifest.json 记录
name / shape / dtype / file。

==========================================================================
与 example/cifar10/resnet18.cc 的结构对应关系（TinyResNet，缩小版）
==========================================================================
  C++ resnet18.cc                      | 本脚本 TinyResNet
  -------------------------------------+-------------------------------
  :101-104 conv1(3,64,3,s1,p1,no bias) | conv1(3,16,3,s1,p1,no bias)
           + bn1(64) + relu            | + bn1(16) + relu
  :27-77  BasicBlock (conv3x3+BN+ReLU | 同构 BasicBlock，通道数缩小，
          conv3x3+BN+Add+ReLU，       | `nn.Add` 用 `out + identity` 表达
          1x1 projection shortcut)    | （无参数、数值等价）
  :82-94  MakeStage(2 blocks)         | nn.Sequential(BasicBlock, BasicBlock)
  :107    layer1 64->64 s1           | layer1 16->16 s1
  :108    layer2 64->128 s2          | layer2 16->32 s2（含 projection）
  :112    AdaptiveAvgPool2d(1)       | nn.AdaptiveAvgPool2d(1)
  :113    Flatten                     | torch.flatten(x, 1)
  :114    Linear(512, 10)            | fc = nn.Linear(32, 10)

【未覆盖 / 明确标注的差异】
  * 未覆盖 C++ layer3(128->256)、layer4(256->512) 两个 stage，以及
    512->10 的全宽 fc；通道数 64/128/256/512 缩为 16/32，仅为让 CPU 上
    的标量参考生成足够轻量。
  * 未覆盖 train.cc 的 CIFAR-10 数据加载、归一化常数、pad=4 随机裁剪 /
    水平翻转增强、每 epoch Eval()、内联 cosine_lr（:127-131）；
    本脚本使用固定随机输入、固定 lr、无增强。
  * 【需与 C++ 端核对】C++ 目前**没有**任何读取本脚本 e2e `.bin` 的程序、
    也没有 e2e 输出文件名/目录约定；本脚本定义的文件名是**本侧约定**，
    需新增 C++ 端对标程序或用其他方式导出 C++ 侧同名张量后，
    才能由 check_alignment.py 比对。切勿假定这些文件已被 C++ 读取。
  * 【需与 C++ 端核对】PyTorch state_dict 名称（如 `layer1.0.conv1.weight`）
    与 C++ `modules_` / `NamedParameters()` 的名称映射；本脚本只做
    `.` -> `_` 的清洗，并提供 name_map（见 manifest.json）供人工核对。
  * 【需与 C++ 端核对】`example/cifar10/train.cc` 用内联 cosine_lr 且
    `SGD` 的 lr 每 epoch 由 `set_learning_rate` 更新；本脚本 loss 趋势用
    固定 lr，若需复现 C++ 趋势必须同步 lr 调度。
  * C++ 无 `num_batches_tracked` buffer（验收矩阵 §4b），故本脚本
    **不导出** PyTorch 的该 buffer。
  * SGD 公式与 infini_train/src/optimizer.cc:147-175 一致：
    g += wd*p；buf = momentum*buf + (1-dampening)*g；p -= lr*buf
    <=> PyTorch SGD(momentum=0.9, weight_decay=5e-4, dampening=0,
    nesterov=False)，第一步动量缓冲零初始化（optimizer.cc:89-95,104-109）。

二进制布局：与 dump_conv_ref.py 相同（无头、行主序、小端 float32），
详见同目录 FORMAT.md。CPU 即可运行，不依赖 CUDA。
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_OUT_DIR = (
    Path(__file__).resolve().parents[2] / "example" / "cifar10" / "weights"
)
LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
NUM_CLASSES = 10
INPUT_SHAPE = (3, 32, 32)


class BasicBlock(nn.Module):
    """对应 example/cifar10/resnet18.cc:27-77 的 BasicBlock。"""

    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut_conv = None
        self.shortcut_bn = None
        if stride != 1 or in_channels != out_channels:
            self.shortcut_conv = nn.Conv2d(
                in_channels, out_channels, 1, stride, 0, bias=False
            )
            self.shortcut_bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.shortcut_conv is not None:
            identity = self.shortcut_bn(self.shortcut_conv(x))
        else:
            identity = x
        return self.relu(out + identity)


class TinyResNet(nn.Module):
    """对应 example/cifar10/resnet18.cc:99-130 的缩小版结构。"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU()
        self.layer1 = nn.Sequential(BasicBlock(16, 16, 1), BasicBlock(16, 16, 1))
        self.layer2 = nn.Sequential(BasicBlock(16, 32, 2), BasicBlock(32, 32, 1))
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.layer2(self.layer1(out))
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return self.fc(out)


def safe(name: str) -> str:
    """Turn a state_dict key into a portable filename stem."""
    return name.replace(".", "_").replace("/", "_")


def write_bin(path: Path, tensor: torch.Tensor) -> None:
    """Write a raw, headerless, little-endian float32 C-order array."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = tensor.detach().cpu().numpy()
    np.ascontiguousarray(arr, dtype="<f4").tofile(path)


class Manifest:
    """Collect name / shape / dtype / file for every emitted tensor."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.items = []

    def add(
        self, rel: str, tensor: torch.Tensor, group: str, name: str | None = None
    ) -> None:
        write_bin(self.out_dir / rel, tensor)
        self.items.append(
            {
                "name": name or Path(rel).stem,
                "file": rel,
                "shape": list(tensor.shape),
                "dtype": "float32",
                "group": group,
                "numel": int(tensor.numel()),
            }
        )

    def dump(self, meta: dict) -> None:
        payload = {**meta, "items": self.items}
        (self.out_dir / "manifest.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def make_optimizer(model: nn.Module) -> torch.optim.SGD:
    """Same configuration as example/cifar10/train.cc:156."""
    return torch.optim.SGD(
        model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY
    )


def dump_init(model: nn.Module, man: Manifest) -> dict:
    """Export initial weights and BN buffers for InfiniTrain to read."""
    name_map = {}
    for name, tensor in model.state_dict().items():
        if name.endswith("num_batches_tracked"):
            continue  # C++ 侧无此 buffer，见验收矩阵 §4b
        stem = safe(name)
        rel = f"e2e_init/init_{stem}.bin"
        man.add(rel, tensor, "initial_state", name=name)
        name_map[name] = rel
    return name_map


def dump_single_step(
    model: nn.Module, x: torch.Tensor, labels: torch.Tensor, man: Manifest, bs_dir: str
) -> None:
    """Forward / loss / param grads / one SGD step / BN running stats."""
    opt = make_optimizer(model)
    opt.zero_grad(set_to_none=True)
    x = x.clone().requires_grad_(True)
    logits = model(x)
    loss = F.cross_entropy(logits, labels)
    loss.backward()

    def rel(stem: str) -> str:
        return f"{bs_dir}/{stem}.bin"

    man.add(rel("input"), x.detach(), "fixed_input")
    # 标签以 float32 存储整数类别值；C++ 侧需按 float32 读入再转 int64。
    man.add(rel("labels"), labels.float(), "fixed_input")
    man.add(rel("logits"), logits.detach(), "forward_logits")
    man.add(rel("loss"), loss.detach().reshape(1), "cross_entropy_loss")
    man.add(rel("grad_input"), x.grad.detach(), "param_grads")

    for name, param in model.named_parameters():
        assert param.grad is not None, f"missing grad for {name}"
        man.add(
            rel(f"grad_{safe(name)}"),
            param.grad.detach(),
            "param_grads",
            name=f"grad::{name}",
        )

    # BN running stats：本次 forward 之后的更新结果（train 模式）。
    for name, buf in model.named_buffers():
        if name.endswith("num_batches_tracked"):
            continue
        man.add(
            rel(f"bn_{safe(name)}"),
            buf.detach(),
            "bn_running_stats",
            name=f"buffer::{name}",
        )

    # 一次 Optimizer Step 后参数（与上面 grads 来自同一个初始状态）。
    opt.step()
    for name, param in model.named_parameters():
        man.add(
            rel(f"step1_{safe(name)}"),
            param.detach(),
            "after_one_step",
            name=f"step1::{name}",
        )


def dump_loss_trend(
    model: nn.Module,
    x: torch.Tensor,
    labels: torch.Tensor,
    steps: int,
    man: Manifest,
    bs_dir: str,
) -> None:
    """llm.c 式逐 step loss 对齐：同种子、同固定 batch、记录 step 前 loss。"""
    trend_model = copy.deepcopy(model)  # 与初始权重完全一致的新副本
    trend_model.train()
    opt = make_optimizer(trend_model)
    trend = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(trend_model(x), labels)
        trend.append(float(loss.item()))
        loss.backward()
        opt.step()
    man.add(
        f"{bs_dir}/loss_trend.bin",
        torch.tensor(trend, dtype=torch.float32),
        "multi_step_loss_trend",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dump end-to-end PyTorch references (T2-2-2)"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Reference directory (default: example/cifar10/weights/)",
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 8],
        help="Batch sizes to cover (default: 1 8)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=10,
        help="Number of steps in the loss trend (default: 10)",
    )
    parser.add_argument(
        "--seed", type=int, default=1234, help="Base seed (default: 1234)"
    )
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    base_model = TinyResNet()
    man = Manifest(out_dir)

    name_map = dump_init(base_model, man)
    for bs in args.batch_sizes:
        bs_dir = f"e2e_bs{bs}"
        g = torch.Generator(device="cpu")
        g.manual_seed(args.seed * 1000 + bs)
        x = torch.randn((bs, *INPUT_SHAPE), generator=g, dtype=torch.float32)
        labels = torch.randint(0, NUM_CLASSES, (bs,), generator=g)

        model = copy.deepcopy(base_model)  # 与导出的初始权重完全一致
        model.train()
        dump_loss_trend(base_model, x, labels, args.steps, man, bs_dir)
        dump_single_step(model, x, labels, man, bs_dir)
        print(f"[e2e] bs={bs}: input={tuple(x.shape)} steps={args.steps}")

    man.dump(
        {
            "schema": "infini-train-precision-check/manifest/1",
            "generated_by": "dump_e2e_ref.py",
            "dtype": "float32",
            "layout": "raw little-endian float32, C-order, no header (see FORMAT.md)",
            "model": "TinyResNet (downscaled structure of example/cifar10/resnet18.cc)",
            "uncovered_cpp_layers": [
                "layer3(128->256)",
                "layer4(256->512)",
                "fc(512,10)",
                "cosine_lr",
                "CIFAR-10 augment",
            ],
            "optimizer": {
                "type": "SGD",
                "lr": LR,
                "momentum": MOMENTUM,
                "weight_decay": WEIGHT_DECAY,
                "dampening": 0,
                "nesterov": False,
            },
            "loss": "torch.nn.functional.cross_entropy (mean reduction)",
            "batch_sizes": args.batch_sizes,
            "loss_trend_convention": "loss recorded BEFORE each optimizer.step(), "
            "same fixed batch, no augmentation, constant lr",
            "name_map": name_map,
            "cpp_confirmation_required": [
                "C++ side has no reader for these e2e .bin files yet",
                "state_dict name <-> NamedParameters() name mapping",
                "loss trend must use the same lr schedule as train.cc:127-131",
            ],
        }
    )
    print(f"\nDone: {len(man.items)} tensors -> {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
