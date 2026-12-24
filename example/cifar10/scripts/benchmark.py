"""Reproducible performance benchmark harness: InfiniTrain vs PyTorch on CIFAR-10.

Measures steady-state training performance on identical models (shared
example/cifar10/model_config.json), hyperparameters (FP32, SGD momentum=0.9,
weight_decay=5e-4, constant LR without scheduler overhead, unaugmented
normalized 3x32x32 CIFAR-10), warmup/measurement step window, and end-of-step
scalar loss sync:
  1. ResNet-18 CPU (batch sizes 32 / 64 / 128 / 256)
  2. ResNet-18 CUDA (batch sizes 32 / 64 / 128 / 256)
  3. ResNet-18 1-GPU vs 2-GPU DDP throughput & scaling ratio
  4. MobileNetV2 vs ResNet-18 (batch size 128, CUDA & optional 2-GPU DDP)

Supports --quick for fast smoke testing and full mode for exclusive-GPU
benchmark report generation.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as PyTorchDDP

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    BENCH_SUMMARY_RE,
    binary_uses_openmp,
    infini_run_cmd,
    load_cifar10_train_tensors,
    pick_free_gpus,
    resolve_cpu_bin,
    run_subprocess,
)
from pytorch_models import DEFAULT_CONFIG_PATH, build_model

DATASET_TRAIN_SIZE = 50000


@dataclass
class BenchEntry:
    framework: str
    model: str
    device: str
    ddp_size: int
    local_batch_size: int
    global_batch_size: int
    warmup_steps: int
    measure_steps: int
    step_ms: float
    samples_per_sec: float
    est_epoch_s: float
    peak_used_mb: float
    peak_reserved_mb: float


def get_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def get_gpu_info(gpus: str) -> list[dict[str, str]]:
    indices = [g.strip() for g in gpus.split(",") if g.strip()]
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free,driver_version",
            "--format=csv,noheader",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    info_by_idx: dict[str, dict[str, str]] = {}
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            info_by_idx[parts[0]] = {
                "index": parts[0],
                "name": parts[1],
                "memory_total": parts[2],
                "memory_free": parts[3],
                "driver": parts[4],
            }
    return [info_by_idx[i] for i in indices if i in info_by_idx]


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def bench_infinitrain(
    *,
    binary: Path,
    infini_run_bin: Path | None,
    dataset_dir: Path,
    model_name: str,
    device: str,
    ddp_size: int,
    local_batch_size: int,
    warmup_steps: int,
    measure_steps: int,
    omp_threads: int,
    cuda_visible_devices: str,
    work_dir: Path,
) -> BenchEntry:
    total_steps = warmup_steps + measure_steps
    epochs = max(
        1,
        (total_steps * local_batch_size * ddp_size + DATASET_TRAIN_SIZE - 1)
        // DATASET_TRAIN_SIZE
        + 1,
    )
    flags = [
        f"--model={model_name}",
        f"--model_config={DEFAULT_CONFIG_PATH}",
        f"--dataset={dataset_dir}",
        f"--device={device}",
        f"--batch_size={local_batch_size}",
        f"--epochs={epochs}",
        f"--warmup_steps={warmup_steps}",
        f"--max_steps={total_steps}",
        "--lr=0.1",
        "--momentum=0.9",
        "--weight_decay=5e-4",
        "--lr_decay_style=none",
        "--augment=false",
        "--shuffle=false",
        "--eval_every=0",
        "--log_interval=0",
    ]
    if ddp_size > 1:
        if infini_run_bin is None or not infini_run_bin.exists():
            raise FileNotFoundError(f"Missing infini_run binary: {infini_run_bin}")
        cmd = infini_run_cmd(infini_run_bin, binary, ddp_size, flags)
    else:
        cmd = [str(binary)] + flags

    env_overrides = {"OMP_NUM_THREADS": str(omp_threads)}
    if device == "cuda":
        env_overrides["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices

    proc = run_subprocess(
        cmd,
        cwd=work_dir,
        env_overrides=env_overrides,
        timeout_s=600,
        stderr_tail_chars=2000,
    )

    m = BENCH_SUMMARY_RE.search(proc.stderr)
    if m is None:
        raise RuntimeError(
            f"BENCH_SUMMARY not found in InfiniTrain output:\n{proc.stderr[-2000:]}"
        )
    return BenchEntry(
        framework="InfiniTrain",
        model=m.group(1),
        device=m.group(2),
        ddp_size=int(m.group(3)),
        local_batch_size=int(m.group(4)),
        global_batch_size=int(m.group(5)),
        warmup_steps=int(m.group(6)),
        measure_steps=int(m.group(7)),
        step_ms=float(m.group(10)),
        samples_per_sec=float(m.group(11)),
        est_epoch_s=float(m.group(12)),
        peak_used_mb=float(m.group(13)),
        peak_reserved_mb=float(m.group(14)),
    )


def bench_pytorch_single(
    *,
    imgs_cpu: torch.Tensor,
    lbls_cpu: torch.Tensor,
    model_name: str,
    device_name: str,
    batch_size: int,
    warmup_steps: int,
    measure_steps: int,
    omp_threads: int,
    allow_tf32: bool,
    cudnn_benchmark: bool,
) -> BenchEntry:
    torch.set_num_threads(omp_threads)
    if device_name == "cuda":
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.benchmark = cudnn_benchmark
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    torch.manual_seed(42)
    model = build_model(model_name, config_path=DEFAULT_CONFIG_PATH).to(device)
    model.train()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
    )
    criterion = nn.CrossEntropyLoss()

    n_samples = imgs_cpu.shape[0]
    total_steps = warmup_steps + measure_steps
    cursor = 0
    t0 = 0.0
    measured_samples = 0

    for step in range(1, total_steps + 1):
        if cursor + batch_size > n_samples:
            cursor = 0
        x = imgs_cpu[cursor : cursor + batch_size].to(device)
        y = lbls_cpu[cursor : cursor + batch_size].to(device)
        cursor += batch_size

        optimizer.zero_grad(set_to_none=False)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        # Match InfiniTrain's end-of-step scalar loss read.
        _ = float(loss.item())

        if step == warmup_steps:
            if device_name == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
        elif step > warmup_steps:
            measured_samples += batch_size

    if device_name == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0
    step_ms = (elapsed_s * 1e3) / float(measure_steps)
    sps = float(measured_samples) / elapsed_s if elapsed_s > 0 else 0.0
    est_epoch_s = float(DATASET_TRAIN_SIZE) / sps if sps > 0 else 0.0
    if device_name == "cuda":
        peak_used_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        peak_res_mb = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)
    else:
        peak_used_mb = 0.0
        peak_res_mb = 0.0

    del model, optimizer
    if device_name == "cuda":
        torch.cuda.empty_cache()

    return BenchEntry(
        framework="PyTorch",
        model=model_name,
        device=device_name,
        ddp_size=1,
        local_batch_size=batch_size,
        global_batch_size=batch_size,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
        step_ms=step_ms,
        samples_per_sec=sps,
        est_epoch_s=est_epoch_s,
        peak_used_mb=peak_used_mb,
        peak_reserved_mb=peak_res_mb,
    )


def _run_pytorch_ddp_worker_cli(args: argparse.Namespace) -> int:
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        allow_tf32 = args.tf32 == "on"
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.benchmark = args.cudnn_benchmark
        device = torch.device(f"cuda:{rank}")

        total_steps = args.worker_warmup + args.worker_steps
        needed = min(DATASET_TRAIN_SIZE, max(2048, total_steps * args.worker_local_bs))
        imgs_cpu, lbls_cpu = load_cifar10_train_tensors(args.dataset, needed)

        torch.manual_seed(42)
        base_model = build_model(args.worker_model, config_path=DEFAULT_CONFIG_PATH).to(
            device
        )
        ddp_model = PyTorchDDP(base_model, device_ids=[rank], broadcast_buffers=True)
        ddp_model.train()
        optimizer = torch.optim.SGD(
            ddp_model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
        )
        criterion = nn.CrossEntropyLoss()

        n_samples = imgs_cpu.shape[0]
        local_bs = args.worker_local_bs
        cursor = (rank * local_bs) % max(1, n_samples - local_bs)
        t0 = 0.0
        for step in range(1, total_steps + 1):
            if cursor + local_bs > n_samples:
                cursor = 0
            x = imgs_cpu[cursor : cursor + local_bs].to(device)
            y = lbls_cpu[cursor : cursor + local_bs].to(device)
            cursor += local_bs

            optimizer.zero_grad(set_to_none=False)
            logits = ddp_model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            _ = float(loss.item())

            if step == args.worker_warmup:
                dist.barrier()
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()

        torch.cuda.synchronize(device)
        elapsed_s = time.perf_counter() - t0
        peak_used_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        peak_res_mb = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)

        stats = torch.tensor(
            [elapsed_s, peak_used_mb, peak_res_mb], dtype=torch.float64, device=device
        )
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        if rank == 0:
            max_elapsed_s = float(stats[0].item())
            max_used_mb = float(stats[1].item())
            max_res_mb = float(stats[2].item())
            global_bs = local_bs * world_size
            step_ms = (max_elapsed_s * 1e3) / float(args.worker_steps)
            sps = (
                float(global_bs * args.worker_steps) / max_elapsed_s
                if max_elapsed_s > 0.0
                else 0.0
            )
            est_epoch_s = float(DATASET_TRAIN_SIZE) / sps if sps > 0.0 else 0.0
            entry = BenchEntry(
                framework="PyTorch",
                model=args.worker_model,
                device="cuda",
                ddp_size=world_size,
                local_batch_size=local_bs,
                global_batch_size=global_bs,
                warmup_steps=args.worker_warmup,
                measure_steps=args.worker_steps,
                step_ms=step_ms,
                samples_per_sec=sps,
                est_epoch_s=est_epoch_s,
                peak_used_mb=max_used_mb,
                peak_reserved_mb=max_res_mb,
            )
            args.worker_out.write_text(json.dumps(asdict(entry)), encoding="utf-8")
    finally:
        dist.destroy_process_group()
    return 0


def bench_pytorch_ddp(
    *,
    dataset_dir: Path,
    model_name: str,
    world_size: int,
    local_batch_size: int,
    warmup_steps: int,
    measure_steps: int,
    allow_tf32: bool,
    cudnn_benchmark: bool,
    cuda_visible_devices: str,
    work_dir: Path,
) -> BenchEntry:
    port = find_free_port()
    out_path = work_dir / f"pt_ddp_{model_name}_{local_batch_size}_{port}.json"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_pt-ddp-worker",
        f"--dataset={dataset_dir}",
        f"--worker-model={model_name}",
        f"--worker-local-bs={local_batch_size}",
        f"--worker-warmup={warmup_steps}",
        f"--worker-steps={measure_steps}",
        f"--tf32={'on' if allow_tf32 else 'off'}",
        f"--worker-out={out_path}",
    ]
    if cudnn_benchmark:
        cmd.append("--cudnn-benchmark")

    procs: list[tuple[int, subprocess.Popen[str], Path]] = []
    log_handles = []
    errors: list[str] = []
    try:
        for rank in range(world_size):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
            env["MASTER_ADDR"] = "127.0.0.1"
            env["MASTER_PORT"] = str(port)
            env["RANK"] = str(rank)
            env["LOCAL_RANK"] = str(rank)
            env["WORLD_SIZE"] = str(world_size)
            log_path = (
                work_dir / f"pt_ddp_{model_name}_{local_batch_size}_{port}_r{rank}.log"
            )
            fh = log_path.open("w", encoding="utf-8")
            log_handles.append(fh)
            proc = subprocess.Popen(
                cmd,
                stdout=fh,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            procs.append((rank, proc, log_path))

        for rank, proc, log_path in procs:
            proc.wait(timeout=600)
            if proc.returncode != 0:
                log_tail = log_path.read_text(encoding="utf-8", errors="replace")[
                    -1500:
                ]
                errors.append(f"rank {rank} exited rc={proc.returncode}:\n{log_tail}")
    finally:
        # Ensure no orphaned NCCL GPU workers survive a timeout or rank crash.
        for _, proc, _ in procs:
            if proc.poll() is None:
                proc.terminate()
        for _, proc, _ in procs:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        for fh in log_handles:
            fh.close()
    if errors:
        raise RuntimeError("PyTorch DDP benchmark failed:\n" + "\n".join(errors))
    data = json.loads(out_path.read_text(encoding="utf-8"))
    return BenchEntry(**data)


def format_table(rows: list[tuple[str, BenchEntry, BenchEntry | None]]) -> str:
    header = (
        f"{'Case':<34} | {'IT sps':>9} | {'PT sps':>9} | {'IT/PT':>7} | "
        f"{'IT ms/st':>8} | {'IT ep(s)':>8} | {'IT VRAM(MB)':>11} | {'PT VRAM(MB)':>11}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for label, it, pt in rows:
        if pt is not None:
            ratio = (
                f"{100.0 * it.samples_per_sec / pt.samples_per_sec:6.1f}%"
                if pt.samples_per_sec > 0.0
                else "    N/A"
            )
            pt_sps = f"{pt.samples_per_sec:9.1f}"
            pt_mem = f"{pt.peak_used_mb:5.0f}/{pt.peak_reserved_mb:5.0f}"
        else:
            ratio = "    N/A"
            pt_sps = "      N/A"
            pt_mem = "        N/A"
        it_mem = f"{it.peak_used_mb:5.0f}/{it.peak_reserved_mb:5.0f}"
        lines.append(
            f"{label:<34} | {it.samples_per_sec:9.1f} | {pt_sps} | {ratio} | "
            f"{it.step_ms:8.2f} | {it.est_epoch_s:8.2f} | {it_mem:>11} | {pt_mem:>11}"
        )
    return "\n".join(lines)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="CIFAR-10 performance benchmark: InfiniTrain vs PyTorch."
    )
    parser.add_argument(
        "--cpu-bin",
        type=Path,
        default=None,
        help="Binary for CPU runs (defaults to build/cuda/cifar10 if OMP-enabled, else build/cpu/cifar10)",
    )
    parser.add_argument(
        "--cuda-bin",
        type=Path,
        default=repo_root / "build" / "cuda" / "cifar10",
    )
    parser.add_argument(
        "--infini-run-bin",
        type=Path,
        default=repo_root / "build" / "cuda" / "infini_run",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=repo_root / "data" / "cifar10" / "cifar-10-batches-bin",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="",
        help="Comma-separated GPU indices (2 GPUs for DDP; auto-selected if empty)",
    )
    parser.add_argument(
        "--omp-threads",
        type=int,
        default=int(os.environ.get("OMP_NUM_THREADS", min(16, os.cpu_count() or 1))),
    )
    parser.add_argument(
        "--tf32",
        choices=["off", "on"],
        default="off",
        help="PyTorch TF32 setting (default: off to match InfiniTrain CUBLAS_COMPUTE_32F)",
    )
    parser.add_argument(
        "--cudnn-benchmark",
        action="store_true",
        help="Enable torch.backends.cudnn.benchmark for PyTorch CUDA runs",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke mode (short warmup/steps and compact CPU sweep)",
    )
    parser.add_argument("--cuda-warmup", type=int, default=None)
    parser.add_argument("--cuda-steps", type=int, default=None)
    parser.add_argument("--cpu-warmup", type=int, default=None)
    parser.add_argument("--cpu-steps", type=int, default=None)
    parser.add_argument("--skip-cpu", action="store_true")
    parser.add_argument("--skip-ddp", action="store_true")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path to save structured JSON benchmark results",
    )
    # Internal flags used by subprocess PyTorch DDP workers (avoids /dev/shm locks).
    parser.add_argument("--_pt-ddp-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--worker-model", type=str, default="resnet18", help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--worker-local-bs", type=int, default=64, help=argparse.SUPPRESS
    )
    parser.add_argument("--worker-warmup", type=int, default=3, help=argparse.SUPPRESS)
    parser.add_argument("--worker-steps", type=int, default=8, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    args.dataset = args.dataset.resolve()
    if args._pt_ddp_worker:
        return _run_pytorch_ddp_worker_cli(args)

    args.cuda_bin = args.cuda_bin.resolve()
    args.infini_run_bin = args.infini_run_bin.resolve()
    if args.cpu_bin is not None:
        args.cpu_bin = args.cpu_bin.resolve()

    if not args.dataset.exists():
        raise FileNotFoundError(f"Missing CIFAR-10 dataset directory: {args.dataset}")

    gpus = args.gpus if args.gpus else pick_free_gpus(2, strict=False)
    gpu_list = [g.strip() for g in gpus.split(",") if g.strip()]
    if not gpu_list:
        raise ValueError(f"--gpus must specify at least one GPU index, got '{gpus}'")
    gpu0 = gpu_list[0]
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus

    args.cpu_bin = resolve_cpu_bin(args.cpu_bin, args.cuda_bin, repo_root).resolve()
    cpu_bin_has_omp = args.cpu_bin.exists() and binary_uses_openmp(args.cpu_bin)
    effective_cpu_threads = args.omp_threads if cpu_bin_has_omp else 1

    allow_tf32 = args.tf32 == "on"
    cuda_warmup = (
        args.cuda_warmup if args.cuda_warmup is not None else (3 if args.quick else 10)
    )
    cuda_steps = (
        args.cuda_steps if args.cuda_steps is not None else (8 if args.quick else 50)
    )
    cpu_warmup = (
        args.cpu_warmup if args.cpu_warmup is not None else (1 if args.quick else 2)
    )
    cpu_steps = (
        args.cpu_steps if args.cpu_steps is not None else (2 if args.quick else 5)
    )
    for flag_name, val in (
        ("--cuda-warmup", cuda_warmup),
        ("--cuda-steps", cuda_steps),
        ("--cpu-warmup", cpu_warmup),
        ("--cpu-steps", cpu_steps),
    ):
        if val < 1:
            raise ValueError(f"{flag_name} must be >= 1, got {val}")

    cpu_batch_sizes = [32] if args.quick else [32, 64, 128, 256]
    cuda_batch_sizes = [32, 64, 128, 256]

    gpu_info = get_gpu_info(gpus)
    metadata = {
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "cpu_model": get_cpu_model(),
        "cpu_logical_cores": os.cpu_count(),
        "omp_threads": effective_cpu_threads,
        "cpu_binary": str(args.cpu_bin),
        "cpu_binary_openmp": cpu_bin_has_omp,
        "gpus_selected": gpus,
        "gpu_info": gpu_info,
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "pytorch_allow_tf32": allow_tf32,
        "pytorch_cudnn_benchmark": args.cudnn_benchmark,
        "mode": "quick" if args.quick else "full",
        "cuda_warmup_steps": cuda_warmup,
        "cuda_measure_steps": cuda_steps,
        "cpu_warmup_steps": cpu_warmup,
        "cpu_measure_steps": cpu_steps,
        "timing_method": (
            "Wall-clock over M steady-state steps after W warmup steps with "
            "CUDA synchronize at window boundaries and end-of-step scalar loss "
            "D2H read; est_epoch_s = 50000 / samples_per_sec; peak VRAM is "
            "used/reserved MB from InfiniTrain mempool and PyTorch "
            "max_memory_allocated/max_memory_reserved."
        ),
    }

    print("=== CIFAR-10 Performance Benchmark (InfiniTrain vs PyTorch) ===")
    print(
        f"CPU:            {metadata['cpu_model']} (cores={metadata['cpu_logical_cores']}, "
        f"threads={effective_cpu_threads}, IT_OMP={'ON' if cpu_bin_has_omp else 'OFF'})"
    )
    for g in gpu_info:
        print(
            f"GPU {g['index']}:          {g['name']} | total={g['memory_total']} | "
            f"free={g['memory_free']} | driver={g['driver']}"
        )
    print(
        f"Software:       PyTorch {metadata['pytorch_version']} | CUDA {metadata['cuda_version']} | "
        f"cuDNN {metadata['cudnn_version']}"
    )
    print(
        f"Settings:       mode={metadata['mode']} | TF32={'ON' if allow_tf32 else 'OFF'} | "
        f"cudnn.benchmark={args.cudnn_benchmark} | "
        f"CUDA warmup/steps={cuda_warmup}/{cuda_steps} | "
        f"CPU warmup/steps={cpu_warmup}/{cpu_steps}"
    )
    print()

    max_needed = max(
        (cuda_warmup + cuda_steps) * max(cuda_batch_sizes),
        (cpu_warmup + cpu_steps) * max(cpu_batch_sizes),
    )
    imgs_cpu, lbls_cpu = load_cifar10_train_tensors(
        args.dataset, min(DATASET_TRAIN_SIZE, max_needed)
    )

    rows: list[tuple[str, BenchEntry, BenchEntry | None]] = []
    work_dir = Path(tempfile.mkdtemp(prefix="infinitrain_bench_"))

    def run_pair(
        label: str,
        *,
        model_name: str,
        device: str,
        ddp_size: int,
        local_bs: int,
    ) -> tuple[BenchEntry, BenchEntry]:
        is_cuda = device == "cuda"
        warmup = cuda_warmup if is_cuda else cpu_warmup
        steps = cuda_steps if is_cuda else cpu_steps
        threads = args.omp_threads if is_cuda else effective_cpu_threads
        gpu_env = (
            f"{gpu_list[0]},{gpu_list[1]}"
            if ddp_size > 1
            else (gpu0 if is_cuda else "")
        )
        it_e = bench_infinitrain(
            binary=args.cuda_bin if is_cuda else args.cpu_bin,
            infini_run_bin=args.infini_run_bin if ddp_size > 1 else None,
            dataset_dir=args.dataset,
            model_name=model_name,
            device=device,
            ddp_size=ddp_size,
            local_batch_size=local_bs,
            warmup_steps=warmup,
            measure_steps=steps,
            omp_threads=threads,
            cuda_visible_devices=gpu_env,
            work_dir=work_dir,
        )
        if ddp_size > 1:
            pt_e = bench_pytorch_ddp(
                dataset_dir=args.dataset,
                model_name=model_name,
                world_size=ddp_size,
                local_batch_size=local_bs,
                warmup_steps=warmup,
                measure_steps=steps,
                allow_tf32=allow_tf32,
                cudnn_benchmark=args.cudnn_benchmark,
                cuda_visible_devices=gpu_env,
                work_dir=work_dir,
            )
        else:
            pt_e = bench_pytorch_single(
                imgs_cpu=imgs_cpu,
                lbls_cpu=lbls_cpu,
                model_name=model_name,
                device_name=device,
                batch_size=local_bs,
                warmup_steps=warmup,
                measure_steps=steps,
                omp_threads=threads,
                allow_tf32=allow_tf32,
                cudnn_benchmark=args.cudnn_benchmark,
            )
        rows.append((label, it_e, pt_e))
        return it_e, pt_e

    try:
        # 1. ResNet-18 CPU
        if not args.skip_cpu and args.cpu_bin.exists():
            for bs in cpu_batch_sizes:
                run_pair(
                    f"resnet18/cpu/bs={bs}",
                    model_name="resnet18",
                    device="cpu",
                    ddp_size=1,
                    local_bs=bs,
                )

        # 2. ResNet-18 CUDA batch size sweep (32 / 64 / 128 / 256)
        it_rn_1gpu_128: BenchEntry | None = None
        pt_rn_1gpu_128: BenchEntry | None = None
        it_rn_1gpu_256: BenchEntry | None = None
        if args.cuda_bin.exists() and torch.cuda.is_available():
            for bs in cuda_batch_sizes:
                it_e, pt_e = run_pair(
                    f"resnet18/cuda/1gpu/bs={bs}",
                    model_name="resnet18",
                    device="cuda",
                    ddp_size=1,
                    local_bs=bs,
                )
                if bs == 128:
                    it_rn_1gpu_128, pt_rn_1gpu_128 = it_e, pt_e
                if bs == 256:
                    it_rn_1gpu_256 = it_e

            # 3. ResNet-18 2-GPU DDP (global bs=128 -> local=64; and global bs=256 -> local=128)
            it_rn_2gpu_128: BenchEntry | None = None
            pt_rn_2gpu_128: BenchEntry | None = None
            it_rn_2gpu_256: BenchEntry | None = None
            can_ddp = (
                not args.skip_ddp
                and len(gpu_list) >= 2
                and args.infini_run_bin.exists()
            )
            if can_ddp:
                for local_bs in (64, 128):
                    global_bs = local_bs * 2
                    it_ddp, pt_ddp = run_pair(
                        f"resnet18/cuda/2gpu_ddp/gbs={global_bs}",
                        model_name="resnet18",
                        device="cuda",
                        ddp_size=2,
                        local_bs=local_bs,
                    )
                    if global_bs == 128:
                        it_rn_2gpu_128, pt_rn_2gpu_128 = it_ddp, pt_ddp
                    if global_bs == 256:
                        it_rn_2gpu_256 = it_ddp

            # 4. MobileNetV2 vs ResNet-18 (bs=128)
            it_mn, _ = run_pair(
                "mobilenet_v2/cuda/1gpu/bs=128",
                model_name="mobilenet_v2",
                device="cuda",
                ddp_size=1,
                local_bs=128,
            )
            if can_ddp:
                run_pair(
                    "mobilenet_v2/cuda/2gpu_ddp/gbs=128",
                    model_name="mobilenet_v2",
                    device="cuda",
                    ddp_size=2,
                    local_bs=64,
                )

            print(format_table(rows))
            print()
            if (
                it_rn_1gpu_128
                and it_rn_2gpu_128
                and it_rn_1gpu_128.samples_per_sec > 0.0
            ):
                it_sp_128 = (
                    it_rn_2gpu_128.samples_per_sec / it_rn_1gpu_128.samples_per_sec
                )
                pt_sp_128 = (
                    pt_rn_2gpu_128.samples_per_sec / pt_rn_1gpu_128.samples_per_sec
                    if pt_rn_1gpu_128
                    and pt_rn_2gpu_128
                    and pt_rn_1gpu_128.samples_per_sec > 0.0
                    else 0.0
                )
                print(
                    f"DDP Speedup (ResNet-18, global_bs=128: 2x64 vs 1x128): "
                    f"InfiniTrain={it_sp_128:.2f}x | PyTorch={pt_sp_128:.2f}x"
                )
            if (
                it_rn_1gpu_256
                and it_rn_2gpu_256
                and it_rn_1gpu_256.samples_per_sec > 0.0
            ):
                it_sp_256 = (
                    it_rn_2gpu_256.samples_per_sec / it_rn_1gpu_256.samples_per_sec
                )
                print(
                    f"DDP Speedup (ResNet-18, global_bs=256: 2x128 vs 1x256): "
                    f"InfiniTrain={it_sp_256:.2f}x"
                )
            if it_rn_1gpu_128:
                print(
                    f"MobileNetV2 vs ResNet-18 (CUDA 1-GPU bs=128): "
                    f"MNv2={it_mn.samples_per_sec:.1f} sps ({it_mn.peak_used_mb:.0f} MB used) vs "
                    f"RN18={it_rn_1gpu_128.samples_per_sec:.1f} sps ({it_rn_1gpu_128.peak_used_mb:.0f} MB used)"
                )
        else:
            print(format_table(rows))

        if args.json_out is not None:
            payload = {
                "metadata": metadata,
                "results": [
                    {
                        "case": label,
                        "infinitrain": asdict(it),
                        "pytorch": asdict(pt) if pt is not None else None,
                    }
                    for label, it, pt in rows
                ],
            }
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"\nSaved benchmark JSON to {args.json_out}")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
