#!/usr/bin/env python3
"""Benchmark InfiniTrain CIFAR-10 models against PyTorch with resident synthetic inputs."""

import argparse
import json
import os
import platform
import re
import subprocess
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from cifar10_model_parity import make_model

EPOCH_RE = re.compile(
    r"epoch\s+(\d+)/(\d+)\s+\|\s+step\s+(\d+)\s+\|.*?\|\s+"
    r"([0-9.]+)\s+samples/s\s+\|\s+([0-9.]+)\s+s\s+\|\s+"
    r"peak mem\s+(\d+)\s+MB\s+\(reserved\s+(\d+)\s+MB\)"
)


def bench_pytorch_cuda(model_name, batch_size, warmup, steps, mode):
    allow_tf32 = mode == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.backends.cudnn.benchmark = True

    world_size = dist.get_world_size() if dist.is_initialized() else 1
    torch.manual_seed(0)
    model = make_model(model_name).cuda().train()
    if world_size > 1:
        model = DistributedDataParallel(model, device_ids=[torch.cuda.current_device()])
    scaler = torch.amp.GradScaler("cuda", enabled=mode == "fp16")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(mode)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
    )
    torch.manual_seed(17 + torch.cuda.current_device())
    images = torch.randn(batch_size, 3, 32, 32, device="cuda")
    labels = torch.randint(0, 10, (batch_size,), device="cuda")

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            loss = F.cross_entropy(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        step()
    if world_size > 1:
        dist.barrier()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(steps):
        step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    stats = torch.tensor(
        [elapsed, torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
        dtype=torch.float64,
        device="cuda",
    )
    if world_size > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    elapsed, allocated, reserved = stats.tolist()
    samples_per_sec = world_size * batch_size * steps / elapsed
    step_ms = (elapsed / steps) * 1000.0
    est_epoch_s = 50000.0 / samples_per_sec
    return {
        "samples_per_sec": round(samples_per_sec, 2),
        "step_ms": round(step_ms, 3),
        "est_epoch_s": round(est_epoch_s, 2),
        "peak_mem_mb": round(allocated / (1024 * 1024), 1),
        "peak_reserved_mb": round(reserved / (1024 * 1024), 1),
        "warmup_steps": warmup,
        "measure_steps": steps,
    }


def bench_pytorch_cpu(model_name, batch_size, warmup, steps, threads):
    torch.set_num_threads(threads)
    model = make_model(model_name).train()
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
    executable,
    dataset,
    model_name,
    device,
    batch_size,
    limit_batches,
    threads,
    mode="fp32",
    nproc=1,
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
        "--skip_eval",
        "--log_every=50",
        f"--dtype={mode}",
        f"--limit_batches={limit_batches}",
    ]
    if nproc == 2:
        launcher = Path(executable).with_name("infini_run")
        cmd = [str(launcher), "--nnodes=1", "--nproc_per_node=2", *cmd]
    proc = subprocess.run(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    matches = EPOCH_RE.findall(proc.stdout)
    if len(matches) != num_epochs or int(matches[-1][0]) != num_epochs - 1:
        raise RuntimeError(f"Failed to parse InfiniTrain output:\n{proc.stdout}")
    last = matches[-1]
    samples_per_sec = float(last[3])

    peak_mb = int(last[5])
    reserved_mb = int(last[6])
    actual_steps = int(last[2]) // num_epochs
    # The elapsed time in the log is rounded to two decimals.
    seconds = min(50000, actual_steps * batch_size * nproc) / samples_per_sec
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


def torch_ddp_worker(rank, directory, configs, steps, threads):
    torch.set_num_threads(threads)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=(directory / "rendezvous").as_uri(), rank=rank, world_size=2
    )
    try:
        results = {}
        for model, bs in configs:
            for mode in ("fp32", "tf32", "bf16", "fp16"):
                results[f"{model}_bs{bs}_{mode}"] = bench_pytorch_cuda(
                    model, bs, 10, steps, mode
                )
        if rank == 0:
            (directory / "results.json").write_text(json.dumps(results))
    finally:
        dist.destroy_process_group()


def full_cuda_benchmark(args, configs, baseline):
    ddp_configs = [
        (model, bs) for model in ("resnet18", "mobilenetv2") for bs in (64, 128, 256)
    ]
    torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp).resolve()
        torch.multiprocessing.spawn(
            torch_ddp_worker,
            args=(directory, ddp_configs, args.cuda_steps, args.threads),
            nprocs=2,
        )
        ddp_results = json.loads((directory / "results.json").read_text())

    results = {"infinitrain": {}, "pytorch": {}}
    for nproc, cases in [(1, configs), (2, ddp_configs)]:
        for model, bs in cases:
            key = f"{model}_bs{bs}"
            for mode in ("fp32", "tf32", "bf16", "fp16"):
                label = f"{nproc}gpu_{mode}_bs{bs}"
                if nproc == 2:
                    reference = ddp_results[f"{key}_{mode}"]
                elif mode in ("fp32", "tf32"):
                    reference = baseline[key][f"pytorch_{mode}"]
                else:
                    reference = bench_pytorch_cuda(model, bs, 10, args.cuda_steps, mode)
                results["pytorch"].setdefault(model, {})[label] = reference
                if mode == "tf32":
                    continue
                if nproc == 1 and mode == "fp32":
                    measured = baseline[key]["infinitrain"]
                else:
                    measured = bench_infinitrain(
                        args.cuda_exe,
                        args.dataset,
                        model,
                        "cuda",
                        bs,
                        args.cuda_steps,
                        args.threads,
                        mode,
                        nproc,
                    )
                results["infinitrain"].setdefault(model, {})[label] = {
                    **measured,
                    "global_bs": bs * nproc,
                    "ratio_vs_pytorch": measured["samples_per_sec"]
                    / reference["samples_per_sec"],
                }
                print(
                    f"{model} {label}: {measured['samples_per_sec']} samples/s",
                    flush=True,
                )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-exe", default="build/cifar10")
    parser.add_argument("--cpu-exe", default="build/cifar-cpu/cifar10")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--cuda-steps", type=int, default=60)
    parser.add_argument("--cpu-steps", type=int, default=12)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--full-cuda",
        action="store_true",
        help="Include AMP, MobileNetV2 bs=256 and two-GPU DDP",
    )
    group.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.cuda_steps, args.cpu_steps) < 1:
        parser.error("Threads and measurement steps must be positive")
    if args.full_cuda and torch.cuda.device_count() < 2:
        parser.error("--full-cuda requires two CUDA devices")
    torch.set_num_threads(args.threads)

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
    if args.cpu_only:
        cuda_configs = []
    if args.full_cuda:
        cuda_configs.append(("mobilenetv2", 256))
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
            model_name, bs, warmup=10, steps=args.cuda_steps, mode="fp32"
        )
        pt_tf32 = bench_pytorch_cuda(
            model_name, bs, warmup=10, steps=args.cuda_steps, mode="tf32"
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

    if args.full_cuda:
        result["amp_and_ddp"] = full_cuda_benchmark(args, cuda_configs, result["cuda"])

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
