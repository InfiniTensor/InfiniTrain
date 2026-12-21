#!/usr/bin/env python3
"""Benchmark InfiniTrain CIFAR-10 models against same-config PyTorch."""

import argparse
import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2, resnet18

EPOCH_RE = re.compile(
    r"epoch\s+(\d+)/(\d+)\s+\|\s+step\s+(\d+)\s+\|.*?\|\s+"
    r"([0-9.]+)\s+samples/s\s+\|\s+([0-9.]+)\s+s\s+\|\s+"
    r"peak mem\s+(\d+)\s+MB\s+\(reserved\s+(\d+)\s+MB\)"
)


def make_torch_model(name):
    if name == "resnet18":
        model = resnet18(weights=None)
        model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(model.fc.in_features, 10)
        return model
    model = mobilenet_v2(weights=None)
    model.classifier[0] = nn.Identity()
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 10)
    return model


def bench_pytorch_cuda(model_name, batch_size, warmup, steps, allow_tf32):
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.backends.cudnn.benchmark = True

    model = make_torch_model(model_name).cuda().train()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
    )
    images = torch.randn(batch_size, 3, 32, 32, device="cuda")
    labels = torch.randint(0, 10, (batch_size,), device="cuda")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images), labels)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images), labels)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    samples_per_sec = (batch_size * steps) / elapsed
    step_ms = (elapsed / steps) * 1000.0
    est_epoch_s = 50000.0 / samples_per_sec
    return {
        "samples_per_sec": round(samples_per_sec, 2),
        "step_ms": round(step_ms, 3),
        "est_epoch_s": round(est_epoch_s, 2),
        "peak_mem_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1),
        "warmup_steps": warmup,
        "measure_steps": steps,
    }


def bench_pytorch_cpu(model_name, batch_size, warmup, steps, threads):
    torch.set_num_threads(threads)
    model = make_torch_model(model_name).train()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
    )
    images = torch.randn(batch_size, 3, 32, 32)
    labels = torch.randint(0, 10, (batch_size,))

    for _ in range(warmup):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images), labels)
        loss.backward()
        optimizer.step()

    start = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images), labels)
        loss.backward()
        optimizer.step()
    elapsed = time.perf_counter() - start

    samples_per_sec = (batch_size * steps) / elapsed
    step_ms = (elapsed / steps) * 1000.0
    return {
        "samples_per_sec": round(samples_per_sec, 2),
        "step_ms": round(step_ms, 2),
        "est_epoch_s": round(50000.0 / samples_per_sec, 2),
        "threads": threads,
        "warmup_steps": warmup,
        "measure_steps": steps,
    }


def bench_infinitrain(
    executable, dataset, model_name, device, batch_size, limit_batches, threads
):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    # Epoch 0 warms up allocators / cuBLAS plans; epoch 1 is reported.
    num_epochs = 2 if device == "cuda" else 1
    cmd = [
        executable,
        f"--dataset={dataset}",
        f"--device={device}",
        f"--model={model_name}",
        f"--bs={batch_size}",
        f"--num_epoch={num_epochs}",
        "--seed=0",
        f"--limit_batches={limit_batches}",
    ]
    proc = subprocess.run(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    matches = EPOCH_RE.findall(proc.stdout)
    if not matches:
        raise RuntimeError(f"Failed to parse InfiniTrain output:\n{proc.stdout}")
    last = matches[-1]
    samples_per_sec = float(last[3])
    seconds = float(last[4])
    peak_mb = int(last[5])
    reserved_mb = int(last[6])
    actual_steps = (
        limit_batches if limit_batches > 0 else (50000 + batch_size - 1) // batch_size
    )
    step_ms = (seconds / actual_steps) * 1000.0
    return {
        "samples_per_sec": round(samples_per_sec, 2),
        "step_ms": round(step_ms, 3),
        "est_epoch_s": round(50000.0 / samples_per_sec, 2),
        "measured_s": round(seconds, 3),
        "peak_mem_mb": peak_mb,
        "peak_reserved_mb": reserved_mb,
        "warmup_epochs": 1 if num_epochs == 2 else 0,
        "measure_steps": actual_steps,
        "threads": threads,
    }


def collect_hardware_info(threads):
    info = {
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "omp_threads": threads,
    }
    try:
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,compute_cap",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        info["gpu"] = gpu
    except Exception:
        info["gpu"] = "unavailable"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
    except Exception:
        info["cpu_model"] = platform.processor()
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-exe", default="build/cifar10")
    parser.add_argument("--cpu-exe", default="build/cifar-cpu/cifar10")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--cuda-steps", type=int, default=60)
    parser.add_argument("--cpu-steps", type=int, default=12)
    args = parser.parse_args()

    result = {
        "hardware": collect_hardware_info(args.threads),
        "cuda": {},
        "cpu": {},
    }

    cuda_configs = [
        ("resnet18", 32),
        ("resnet18", 64),
        ("resnet18", 128),
        ("resnet18", 256),
        ("mobilenetv2", 128),
    ]
    for model_name, bs in cuda_configs:
        key = f"{model_name}_bs{bs}"
        infini = bench_infinitrain(
            args.cuda_exe,
            args.dataset,
            model_name,
            "cuda",
            bs,
            args.cuda_steps,
            args.threads,
        )
        pt_fp32 = bench_pytorch_cuda(
            model_name, bs, warmup=10, steps=args.cuda_steps, allow_tf32=False
        )
        pt_tf32 = bench_pytorch_cuda(
            model_name, bs, warmup=10, steps=args.cuda_steps, allow_tf32=True
        )
        result["cuda"][key] = {
            "model": model_name,
            "batch_size": bs,
            "infinitrain": infini,
            "pytorch_fp32": pt_fp32,
            "pytorch_tf32": pt_tf32,
            "ratio_vs_pytorch_fp32": round(
                infini["samples_per_sec"] / pt_fp32["samples_per_sec"], 4
            ),
            "ratio_vs_pytorch_tf32": round(
                infini["samples_per_sec"] / pt_tf32["samples_per_sec"], 4
            ),
        }
        print(
            f"[CUDA] {key:18s} InfiniTrain={infini['samples_per_sec']:8.1f} sps "
            f"({infini['step_ms']:5.2f} ms, {infini['peak_mem_mb']} MB) | "
            f"PyTorch FP32={pt_fp32['samples_per_sec']:8.1f} sps "
            f"({result['cuda'][key]['ratio_vs_pytorch_fp32']*100:5.1f}%) | "
            f"PyTorch TF32={pt_tf32['samples_per_sec']:8.1f} sps "
            f"({result['cuda'][key]['ratio_vs_pytorch_tf32']*100:5.1f}%)",
            flush=True,
        )

    for model_name in ("resnet18", "mobilenetv2"):
        key = f"{model_name}_bs128"
        infini = bench_infinitrain(
            args.cpu_exe,
            args.dataset,
            model_name,
            "cpu",
            128,
            args.cpu_steps,
            args.threads,
        )
        pt_cpu = bench_pytorch_cpu(
            model_name, 128, warmup=2, steps=5, threads=args.threads
        )
        result["cpu"][key] = {
            "model": model_name,
            "batch_size": 128,
            "infinitrain": infini,
            "pytorch_cpu": pt_cpu,
            "ratio_vs_pytorch_cpu": round(
                infini["samples_per_sec"] / pt_cpu["samples_per_sec"], 4
            ),
        }
        print(
            f"[CPU ] {key:18s} InfiniTrain={infini['samples_per_sec']:7.1f} sps "
            f"({infini['step_ms']:6.1f} ms) | "
            f"PyTorch={pt_cpu['samples_per_sec']:7.1f} sps "
            f"({result['cpu'][key]['ratio_vs_pytorch_cpu']*100:5.1f}%)",
            flush=True,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved benchmark report to {out_path}")


if __name__ == "__main__":
    main()
