"""Report CIFAR-10 reference layer shapes and verify native step1 state layouts."""

import argparse
import json
from math import prod
import operator
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.fx import symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp

from .models_ref import build_model
from .tensor_io import load_itbin


def verify_state(model, path):
    spec = {"param." + k: v for k, v in model.named_parameters()}
    spec.update(
        {
            "buffer." + k: v
            for k, v in model.named_buffers()
            if not k.endswith("num_batches_tracked")
        }
    )
    entries = json.loads((path / "manifest.json").read_text())["tensors"]
    if {k for k in entries if k.startswith(("param.", "buffer."))} != set(spec):
        raise ValueError(f"Native state keys differ in {path}")
    for k, v in spec.items():
        data = load_itbin(path / entries[k]["file"], as_torch=False)
        if data.shape != tuple(v.shape) or data.dtype != np.float32:
            raise ValueError(f"Native state layout differs: {k}")
    return len(spec)


def describe(name, root):
    net = build_model(name).eval()
    checked = verify_state(net, root / name / "step1")
    graph = symbolic_trace(net)
    nodes = [n for n in graph.graph.nodes if n.op not in ("placeholder", "output")]
    shapes = {}
    with torch.no_grad():
        for side in (32, 64):
            ShapeProp(graph).propagate(torch.zeros(1, 3, side, side))
            shapes[side] = {
                n: tuple(n.meta["tensor_meta"].shape)[1:] for n in graph.graph.nodes
            }
    rows = []
    total = 0
    macs = [0, 0]
    for n in nodes:
        params = 0
        fan_in = 0
        if n.op == "call_module":
            layer = graph.get_submodule(str(n.target))
            params = sum(p.numel() for p in layer.parameters(recurse=False))
            label = str(n.target)
            desc = type(layer).__name__
            if isinstance(layer, nn.Conv2d):
                desc = f"Conv {layer.kernel_size[0]}×{layer.kernel_size[1]} s{layer.stride[0]} g{layer.groups}"
                fan_in = prod(layer.weight.shape[1:])
            if isinstance(layer, nn.Linear):
                fan_in = layer.in_features
        elif n.op == "call_function" and n.target == operator.add:
            label = n.name
            desc = "残差相加"
            for dims in shapes.values():
                if any(dims[a] != dims[n] for a in n.all_input_nodes):
                    raise ValueError(f"Unexpected residual broadcast in {name}")
        else:
            raise ValueError(str(n))
        total += params
        sizes = []
        for j, dims in enumerate(shapes.values()):
            macs[j] += prod(dims[n]) * fan_in
            sizes.append("×".join(map(str, dims[n])))
        rows.append(f"| `{label}` | {desc} | {sizes[0]} | {sizes[1]} | {params:,} |")
    if total != sum(p.numel() for p in net.parameters()) or sizes != ["10", "10"]:
        raise ValueError(name)
    print(name, checked, len(rows), total, macs)
    return [
        f"## {name}",
        "",
        f"核对 {checked} 个状态张量。可训练参数共 {total:,} 个。32 和 64 两种边长的单图卷积与全连接乘加次数分别为 {macs[0]:,}、{macs[1]:,}。",
        "",
        "| 模块或节点 | 操作 | 输入边长 32 时的输出 | 输入边长 64 时的输出 | 可训练参数 |",
        "|---|---|---|---|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--actual",
        required=True,
        type=Path,
        help="Directory containing both native <model>/step1 bundles",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    lines = [
        "# CIFAR-10 逐层结构",
        "",
        "通过 PyTorch FX 在 CPU 上执行评估态参考图并记录输出形状，省略批维 1。按名称核对 InfiniTrain 单步导出的每个 FP32 参数和 BN 运行统计的形状。中间激活来自参考图，未逐层测量原生内核。",
        "",
        "卷积标记 s 表示步长，g 表示分组数。每个卷积输出元素计入每组输入通道数乘以卷积核面积次乘加。全连接层按输入维度乘输出维度计数。不含归一化、激活、相加和反向传播。",
        "",
    ]
    for name in ("resnet18", "mobilenetv2"):
        lines.extend(describe(name, args.actual))
    args.out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
