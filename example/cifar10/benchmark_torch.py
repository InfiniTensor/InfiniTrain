"""Benchmark the same resident input and initial state as InfiniTrain."""

import argparse
import csv
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from torch_parity import MobileNetV2, ResNet18, read_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--model", choices=("resnet18", "mobilenet_v2"), default="resnet18"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--check-loss", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.steps, args.repeats) <= 0 or args.warmup < 0:
        parser.error(
            "threads, steps and repeats must be positive; warmup must be nonnegative"
        )
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = ResNet18() if args.model == "resnet18" else MobileNetV2()
    state = read_checkpoint(args.directory / "before.bin")
    expected = {k for k in model.state_dict() if not k.endswith(".num_batches_tracked")}
    if state.keys() != expected:
        raise ValueError("Exported state does not match model")
    model.load_state_dict(state, strict=False)
    model.to(args.device).train()
    batch = read_checkpoint(args.directory / "batch.bin")
    images = batch["images"].to(args.device)
    labels = batch["labels"].flatten().to(args.device, dtype=torch.long)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        foreach=False,
    )
    criterion = nn.CrossEntropyLoss()

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        return loss

    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()

    for _ in range(args.warmup):
        step()
    synchronize()
    results = []
    reference_trace = []
    for repeat in range(args.repeats):
        step_losses = []
        start = time.perf_counter()
        for _ in range(args.steps):
            loss = step()
            if args.check_loss:
                step_losses.append(loss.detach())
        synchronize()
        seconds = time.perf_counter() - start
        if not torch.isfinite(loss).item():
            raise ValueError("Non-finite benchmark loss")
        throughput = len(images) * args.steps / seconds
        results.append(throughput)
        reference_trace.extend(
            (repeat, index, value.item()) for index, value in enumerate(step_losses, 1)
        )
        print(f"repeat={repeat} samples_per_second={throughput:.3f}", flush=True)
    with (args.directory / "infinitrain.csv").open() as stream:
        actual = [float(row["samples_per_second"]) for row in csv.DictReader(stream)]
    if len(actual) != args.repeats:
        raise ValueError("InfiniTrain repeat count differs")
    report = {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "arch_list": torch.cuda.get_arch_list() if args.device == "cuda" else [],
        "tf32": False,
        "cudnn_benchmark": False,
        "threads": args.threads,
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "infinitrain_gemm": os.environ.get("INFINI_TRAIN_CUDA_CONV2D_GEMM"),
        "infinitrain_cpu_eigen": os.environ.get("INFINI_TRAIN_CPU_CONV2D_EIGEN", "0"),
        "infinitrain_cpu_bn": os.environ.get("INFINI_TRAIN_CPU_BATCHNORM_FUSED", "0"),
        "depthwise_reduce": os.environ.get("INFINI_TRAIN_CUDA_DEPTHWISE_REDUCE", "0"),
        "merged_gemm": os.environ.get("INFINI_TRAIN_CUDA_MERGE_GEMM", "0"),
        "median_step_ms": {
            "infinitrain": len(images) * 1000 / statistics.median(actual),
            "torch": len(images) * 1000 / statistics.median(results),
        },
        "infinitrain_workspace_mib": os.environ.get(
            "INFINI_TRAIN_CUDA_CONV2D_WORKSPACE_MIB", "16"
        ),
        "infinitrain_batch_wgrad": os.environ.get(
            "INFINI_TRAIN_CUDA_CONV2D_BATCH_WGRAD", "1"
        ),
        "infinitrain_direct_wgrad_pack": os.environ.get(
            "INFINI_TRAIN_CUDA_CONV2D_DIRECT_WGRAD_PACK", "0"
        ),
        "infinitrain_batchnorm_channel_mean": os.environ.get(
            "INFINI_TRAIN_CUDA_BATCHNORM_CHANNEL_MEAN", "0"
        ),
        "infinitrain_columns3x3_requested": os.environ.get(
            "INFINI_TRAIN_CUDA_CONV2D_COLUMNS3X3", "0"
        ),
        "infinitrain_batchnorm_fused_requested": os.environ.get(
            "INFINI_TRAIN_CUDA_BATCHNORM_FUSED", "0"
        ),
        "infinitrain_cudnn_conv2d": os.environ.get(
            "INFINI_TRAIN_CUDA_CONV2D_CUDNN", "0"
        ),
        "infinitrain_cudnn_batchnorm": os.environ.get(
            "INFINI_TRAIN_CUDA_BATCHNORM_CUDNN", "0"
        ),
        "infinitrain_cudnn_workspace_mib": os.environ.get(
            "INFINI_TRAIN_CUDA_CUDNN_WORKSPACE_MIB", "512"
        ),
        "configuration": vars(args) | {"directory": str(args.directory)},
        "shape": list(images.shape),
        "torch_samples_per_second": results,
        "infinitrain_samples_per_second": actual,
        "median_ratio": statistics.median(actual) / statistics.median(results),
    }
    (args.directory / "performance.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(f"InfiniTrain/PyTorch median ratio = {report['median_ratio']:.2%}")
    if args.check_loss:
        with (args.directory / "infinitrain-loss.csv").open() as stream:
            trace = [
                (int(row["repeat"]), int(row["step"]), float(row["loss"]))
                for row in csv.DictReader(stream)
            ]
        if [row[:2] for row in trace] != [row[:2] for row in reference_trace]:
            raise ValueError("Loss trace steps do not match")
        rows = [
            {
                "repeat": repeat,
                "step": index,
                "infinitrain_loss": actual_loss,
                "pytorch_loss": reference_loss,
                "relative_error": abs(actual_loss - reference_loss)
                / max(abs(reference_loss), 1e-12),
            }
            for (repeat, index, actual_loss), (_, _, reference_loss) in zip(
                trace, reference_trace, strict=True
            )
        ]
        limit = 1e-2
        maximum = max(row["relative_error"] for row in rows)
        passed = all(
            math.isfinite(row["relative_error"]) and row["relative_error"] <= limit
            for row in rows
        )
        (args.directory / "loss-parity.json").write_text(
            json.dumps(
                {
                    "limit": limit,
                    "max_relative": maximum,
                    "passed": passed,
                    "steps": rows,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"Fixed-batch loss: {'PASS' if passed else 'FAIL'} max_relative={maximum:.6g}"
        )
        return 0 if passed else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
