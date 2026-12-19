"""PyTorch reference for the single-operator alignment matrix.

Generates deterministic data matching align_ops_infini.cc, runs one operator
forward/backward, and exports output/input gradients/parameter gradients and
batch-norm running statistics for compare_ops.py.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_data(count, offset, scale):
    idx = np.arange(count, dtype=np.uint64) + np.uint64(offset)
    hashed = (idx * np.uint64(2654435761)) & np.uint64(0xFFFFFF)
    raw = (hashed.astype(np.float32) / np.float32(16777215.0) - np.float32(0.5)).astype(
        np.float32
    )
    return (raw * np.float32(scale)).astype(np.float32)


def tensor(data, dims, device, requires_grad=False):
    t = torch.from_numpy(np.ascontiguousarray(data).reshape(dims)).to(device)
    if requires_grad:
        t.requires_grad_(True)
    return t


def flat_named(items):
    items = sorted(items, key=lambda item: item[0])
    names = [name for name, _ in items]
    if not items:
        return names, np.zeros((0,), dtype=np.float32)
    flat = np.concatenate(
        [value.detach().cpu().float().numpy().reshape(-1) for _, value in items]
    )
    return names, flat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--op",
        choices=(
            "conv",
            "bn",
            "relu",
            "relu6",
            "maxpool",
            "gap",
            "linear",
            "ce",
            "flatten",
        ),
        required=True,
    )
    parser.add_argument("--n", type=int, default=2)
    parser.add_argument("--c", type=int, default=2)
    parser.add_argument("--h", type=int, default=4)
    parser.add_argument("--w", type=int, default=4)
    parser.add_argument("--out-channels", type=int, default=3)
    parser.add_argument("--kernel", type=int, default=3)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--padding", type=int, default=1)
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--bias", type=int, choices=(0, 1), default=1)
    parser.add_argument("--train", type=int, choices=(0, 1), default=1)
    parser.add_argument("--in-features", type=int, default=8)
    parser.add_argument("--out-features", type=int, default=4)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if args.device == "cuda" else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bias = bool(args.bias)

    param_names = []
    param_grads = np.zeros((0,), dtype=np.float32)
    buffer_names = []
    buffers = np.zeros((0,), dtype=np.float32)

    if args.op == "conv":
        x = tensor(
            make_data(args.n * args.c * args.h * args.w, 0, 3.0),
            (args.n, args.c, args.h, args.w),
            device,
            True,
        )
        w = tensor(
            make_data(
                args.out_channels * (args.c // args.groups) * args.kernel * args.kernel,
                12345,
                0.5,
            ),
            (args.out_channels, args.c // args.groups, args.kernel, args.kernel),
            device,
            True,
        )
        b = (
            tensor(
                make_data(args.out_channels, 54321, 0.5),
                (args.out_channels,),
                device,
                True,
            )
            if bias
            else None
        )
        y = F.conv2d(
            x, w, b, stride=args.stride, padding=args.padding, groups=args.groups
        )
        oh = (args.h + 2 * args.padding - args.kernel) // args.stride + 1
        ow = (args.w + 2 * args.padding - args.kernel) // args.stride + 1
        dy = tensor(
            make_data(args.n * args.out_channels * oh * ow, 99991, 1.0),
            (args.n, args.out_channels, oh, ow),
            device,
        )
        y.backward(dy)
        items = [("weight", w.grad)] + ([("bias", b.grad)] if bias else [])
        param_names, param_grads = flat_named(items)

    elif args.op == "bn":
        bn = nn.BatchNorm2d(
            args.c, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True
        ).to(device)
        weights = np.float32(1.0) + make_data(args.c, 300, 0.2)
        var = np.float32(0.5) + np.abs(make_data(args.c, 200, 0.5))
        with torch.no_grad():
            bn.weight.copy_(torch.from_numpy(weights).to(device))
            bn.bias.copy_(torch.from_numpy(make_data(args.c, 400, 0.2)).to(device))
            bn.running_mean.copy_(
                torch.from_numpy(make_data(args.c, 100, 1.0)).to(device)
            )
            bn.running_var.copy_(torch.from_numpy(var).to(device))
        bn.train(bool(args.train))
        count = args.n * args.c * args.h * args.w
        x = tensor(
            make_data(count, 0, 3.0), (args.n, args.c, args.h, args.w), device, True
        )
        y = bn(x)
        dy = tensor(
            make_data(count, 99991, 1.0), (args.n, args.c, args.h, args.w), device
        )
        y.backward(dy)
        param_names, param_grads = flat_named(
            [("weight", bn.weight.grad), ("bias", bn.bias.grad)]
        )
        buffer_names, buffers = flat_named(
            [("running_mean", bn.running_mean), ("running_var", bn.running_var)]
        )

    elif args.op == "linear":
        x = tensor(
            make_data(args.n * args.in_features, 0, 3.0),
            (args.n, args.in_features),
            device,
            True,
        )
        w = tensor(
            make_data(args.out_features * args.in_features, 12345, 0.5),
            (args.out_features, args.in_features),
            device,
            True,
        )
        b = (
            tensor(
                make_data(args.out_features, 54321, 0.5),
                (args.out_features,),
                device,
                True,
            )
            if bias
            else None
        )
        y = F.linear(x, w, b)
        dy = tensor(
            make_data(args.n * args.out_features, 99991, 1.0),
            (args.n, args.out_features),
            device,
        )
        y.backward(dy)
        items = [("weight", w.grad)] + ([("bias", b.grad)] if bias else [])
        param_names, param_grads = flat_named(items)

    elif args.op in ("relu", "relu6", "maxpool", "gap", "flatten"):
        count = args.n * args.c * args.h * args.w
        x = tensor(
            make_data(count, 0, 3.0), (args.n, args.c, args.h, args.w), device, True
        )
        if args.op == "relu":
            y = F.relu(x)
            dy_shape = (args.n, args.c, args.h, args.w)
            dy_count = count
        elif args.op == "relu6":
            y = F.relu6(x)
            dy_shape = (args.n, args.c, args.h, args.w)
            dy_count = count
        elif args.op == "maxpool":
            y = F.max_pool2d(x, args.kernel, args.stride, args.padding)
            oh = (args.h + 2 * args.padding - args.kernel) // args.stride + 1
            ow = (args.w + 2 * args.padding - args.kernel) // args.stride + 1
            dy_shape = (args.n, args.c, oh, ow)
            dy_count = args.n * args.c * oh * ow
        elif args.op == "gap":
            y = F.adaptive_avg_pool2d(x, (1, 1))
            dy_shape = (args.n, args.c, 1, 1)
            dy_count = args.n * args.c
        else:
            y = x.flatten(1)
            dy_shape = (args.n, args.c * args.h * args.w)
            dy_count = count
        dy = tensor(make_data(dy_count, 99991, 1.0), dy_shape, device)
        y.backward(dy)

    elif args.op == "ce":
        logits = tensor(make_data(args.n * 10, 0, 3.0), (args.n, 10), device, True)
        labels = np.array([(i * 7 + 3) % 10 for i in range(args.n)], dtype=np.int64)
        target = torch.from_numpy(labels).to(device)
        y = nn.CrossEntropyLoss()(logits, target)
        y.backward()
        x = logits
    else:
        raise ValueError(args.op)

    np.savez(
        args.output_dir / "torch.npz",
        output=y.detach().cpu().float().numpy().reshape(-1),
        input_grad=x.grad.detach().cpu().float().numpy().reshape(-1),
        param_names=np.array(param_names),
        param_grads=param_grads,
        buffer_names=np.array(buffer_names),
        buffers=buffers,
    )
    print(
        f"wrote {args.output_dir / 'torch.npz'} output_numel={y.numel()} "
        f"params={len(param_names)} buffers={len(buffer_names)}"
    )


if __name__ == "__main__":
    main()
