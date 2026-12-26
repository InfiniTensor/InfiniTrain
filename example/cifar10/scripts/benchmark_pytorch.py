"""Reproducible PyTorch CIFAR-10 ResNet-18 / MobileNetV2 benchmark script."""

from __future__ import annotations

import argparse
import os
import platform
import time

import torch
import torch.nn as nn

from pytorch_models import build_model


def run_benchmark(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    amp_dtype = dtype_map[args.dtype]
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
        torch.backends.cudnn.allow_tf32 = args.allow_tf32
        torch.backends.cudnn.benchmark = args.cudnn_benchmark

    model = build_model(args.model).to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    x = torch.randn(args.batch_size, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (args.batch_size,), device=device)

    for _ in range(args.warmup):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            loss = criterion(model(x), y)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            loss = criterion(model(x), y)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    step_ms = (elapsed / args.steps) * 1000.0
    throughput = (args.batch_size * args.steps) / elapsed
    epoch_s = 50000.0 / throughput
    peak_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    hw_desc = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.processor() or f"CPU ({os.cpu_count()} cores)"
    )
    print(
        f"model={args.model} device={args.device} ({hw_desc}) dtype={args.dtype} "
        f"bs={args.batch_size} warmup={args.warmup} steps={args.steps} "
        f"threads={torch.get_num_threads()} torch={torch.__version__} "
        f"cuda={torch.version.cuda} cudnn={torch.backends.cudnn.version()}"
    )
    print(
        f"step_ms={step_ms:.3f} throughput={throughput:.1f} img/s "
        f"est_epoch_s={epoch_s:.2f} peak_mem_mb={peak_mb:.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="PyTorch CIFAR-10 Benchmark")
    parser.add_argument("--model", choices=["resnet18", "mobilenetv2"], required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument(
        "--dtype", choices=["float32", "bfloat16", "float16"], default="float32"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--cudnn_benchmark", action="store_true")
    run_benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
