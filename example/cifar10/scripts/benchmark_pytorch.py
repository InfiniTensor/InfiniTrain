"""PyTorch reference throughput & peak-memory benchmark matching `cifar10 --mode=bench`.

Outputs JSONL records with the exact schema emitted by InfiniTrain's C++ bench
mode so CPU/CUDA speedup tables can be compiled directly from container runs.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from model_configs import build_model, load_model_config


def parse_dtype(dtype_str: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if dtype_str not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_str}")
    return mapping[dtype_str]


def run_benchmark(
    model_name: str,
    device_str: str,
    dtype_str: str,
    batch_size: int,
    image_size: int,
    warmup_steps: int,
    bench_steps: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    allow_tf32: bool,
    cudnn_benchmark: bool = False,
) -> dict[str, Any]:
    if device_str == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.backends.cudnn.benchmark = cudnn_benchmark

    device = torch.device(device_str)
    amp_dtype = parse_dtype(dtype_str)
    use_amp = amp_dtype != torch.float32

    cfg = load_model_config()
    model = build_model(model_name, cfg).to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )

    x = torch.full(
        (batch_size, 3, image_size, image_size),
        0.25,
        dtype=torch.float32,
        device=device,
    )
    y = torch.ones((batch_size,), dtype=torch.int64, device=device)

    def step() -> None:
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast(device_type=device_str, dtype=amp_dtype):
                logits = model(x)
                loss = criterion(logits, y)
        else:
            logits = model(x)
            loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

    for _ in range(warmup_steps):
        step()

    if device_str == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for _ in range(bench_steps):
        step()
    if device_str == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    ms_per_step = elapsed_ms / bench_steps
    images_per_sec = batch_size / (ms_per_step / 1000.0)
    peak_used_mb = 0
    peak_reserved_mb = 0
    if device_str == "cuda":
        peak_used_mb = int(torch.cuda.max_memory_allocated(device) // (1024 * 1024))
        peak_reserved_mb = int(torch.cuda.max_memory_reserved(device) // (1024 * 1024))

    return {
        "framework": "pytorch",
        "mode": "bench",
        "model": model_name,
        "device": device_str,
        "dtype": dtype_str,
        "batch_size": batch_size,
        "world_size": 1,
        "image_size": image_size,
        "ms_per_step": round(ms_per_step, 4),
        "images_per_sec": round(images_per_sec, 2),
        "peak_used_mb": peak_used_mb,
        "peak_reserved_mb": peak_reserved_mb,
        "cudnn_benchmark": cudnn_benchmark,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PyTorch reference benchmark for CIFAR-10 vision models."
    )
    parser.add_argument(
        "--model", choices=("resnet18", "mobilenetv2"), default="resnet18"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--dtype", choices=("float32", "bfloat16", "float16"), default="float32"
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--bench-steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--cudnn-benchmark", action="store_true")
    parser.add_argument("--metrics-jsonl", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    record = run_benchmark(
        model_name=args.model,
        device_str=args.device,
        dtype_str=args.dtype,
        batch_size=args.batch_size,
        image_size=args.image_size,
        warmup_steps=args.warmup_steps,
        bench_steps=args.bench_steps,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        allow_tf32=args.allow_tf32,
        cudnn_benchmark=args.cudnn_benchmark,
    )
    print(
        f"[PYTORCH BENCH] model={record['model']} device={record['device']} "
        f"dtype={record['dtype']} bs={record['batch_size']} img={record['image_size']} | "
        f"{record['ms_per_step']:.2f} ms/step | {record['images_per_sec']:.1f} img/s | "
        f"peak used: {record['peak_used_mb']} MB | peak reserved: {record['peak_reserved_mb']} MB"
    )
    if args.metrics_jsonl is not None:
        args.metrics_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.metrics_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
