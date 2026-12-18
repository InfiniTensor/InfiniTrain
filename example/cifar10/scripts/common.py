"""Shared utilities for CIFAR-10 alignment, DDP verification, and benchmark scripts.

Dependency DAG (strictly acyclic):
    pytorch_models <- export_weights
    pytorch_models <- common <- {align_pytorch, verify_ddp, benchmark, profile_ops, bench_conv2d_ablation}
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from pytorch_models import DEFAULT_CONFIG_PATH, load_model_configs

BENCH_SUMMARY_RE = re.compile(
    r"BENCH_SUMMARY\s+\|\s+model=(\S+)\s+\|\s+device=(\S+)\s+\|\s+ddp=(\d+)\s+\|\s+"
    r"local_bs=(\d+)\s+\|\s+global_bs=(\d+)\s+\|\s+warmup=(\d+)\s+\|\s+"
    r"steps=(\d+)\s+\|\s+samples=(\d+)\s+\|\s+total_ms=([\d.]+)\s+\|\s+"
    r"step_ms=([\d.]+)\s+\|\s+samples_per_sec=([\d.]+)\s+\|\s+"
    r"est_epoch_s=([\d.]+)\s+\|\s+peak_used_mb=(\d+)\s+\|\s+"
    r"peak_reserved_mb=(\d+)(?:\s+\|\s+dtype=(\S+)\s+\|\s+"
    r"final_loss=(\S+)\s+\|\s+skipped_steps=(\d+))?"
)


@dataclass
class ErrorStats:
    max_abs: float
    mean_abs: float
    p95: float
    p99: float
    rel_l2: float


def compute_error_stats(a: torch.Tensor, b: torch.Tensor) -> ErrorStats:
    a_np = a.detach().cpu().to(torch.float64).numpy().reshape(-1)
    b_np = b.detach().cpu().to(torch.float64).numpy().reshape(-1)
    if a_np.shape != b_np.shape:
        raise ValueError(f"Shape mismatch: {a_np.shape} vs {b_np.shape}")
    diff = np.abs(a_np - b_np)
    l2_err = float(np.linalg.norm(a_np - b_np))
    l2_ref = float(np.linalg.norm(b_np))
    return ErrorStats(
        max_abs=float(np.max(diff)),
        mean_abs=float(np.mean(diff)),
        p95=float(np.percentile(diff, 95)),
        p99=float(np.percentile(diff, 99)),
        rel_l2=l2_err / (l2_ref + 1e-12),
    )


def compute_dict_error_stats(
    actual: dict[str, torch.Tensor],
    expected: dict[str, torch.Tensor],
    keys: list[str],
) -> ErrorStats:
    a_parts = [actual[k].detach().cpu().to(torch.float64).reshape(-1) for k in keys]
    b_parts = [expected[k].detach().cpu().to(torch.float64).reshape(-1) for k in keys]
    return compute_error_stats(torch.cat(a_parts), torch.cat(b_parts))


def populate_nontrivial_bn_stats(model: nn.Module, seed: int) -> None:
    """Sets non-trivial BN running stats & int64 count to exercise eval/sync paths."""
    gen = torch.Generator().manual_seed(seed + 1000)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.copy_(torch.randn(m.num_features, generator=gen) * 0.25)
                m.running_var.copy_(
                    0.5 + torch.rand(m.num_features, generator=gen) * 1.5
                )
                m.num_batches_tracked.fill_(7)


def pick_free_gpus(count: int = 2, *, strict: bool = False) -> str:
    """Selects up to `count` GPUs with the largest free VRAM via nvidia-smi."""
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        if strict:
            raise RuntimeError(
                f"nvidia-smi failed while selecting {count} GPUs: {proc.stderr.strip()}"
            )
        return ",".join(str(i) for i in range(count))
    rows: list[tuple[int, int]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            rows.append((int(parts[1]), int(parts[0])))
    rows.sort(reverse=True)
    if strict and len(rows) < count:
        raise RuntimeError(f"Need at least {count} GPUs, found {rows}")
    if not rows:
        return "0"
    selected = [str(idx) for _, idx in rows[:count]]
    return ",".join(selected)


def load_cifar10_train_tensors(
    dataset_dir: Path,
    max_samples: int,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Loads real CIFAR-10 binary training images & labels into normalized FP32 tensors."""
    bin_dir = (
        dataset_dir
        if (dataset_dir / "data_batch_1.bin").exists()
        else dataset_dir / "cifar-10-batches-bin"
    )
    if not (bin_dir / "data_batch_1.bin").exists():
        raise FileNotFoundError(
            f"CIFAR-10 binary batch files not found under {dataset_dir}"
        )

    dataset_cfg = load_model_configs(config_path)["dataset"]
    mean = torch.tensor(dataset_cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(dataset_cfg["std"], dtype=torch.float32).view(1, 3, 1, 1)

    imgs_list: list[np.ndarray] = []
    lbls_list: list[np.ndarray] = []
    loaded = 0
    for i in range(1, 6):
        if loaded >= max_samples:
            break
        raw = np.fromfile(bin_dir / f"data_batch_{i}.bin", dtype=np.uint8).reshape(
            10000, 3073
        )
        take = min(10000, max_samples - loaded)
        lbls_list.append(raw[:take, 0].astype(np.int64))
        imgs_list.append(
            raw[:take, 1:].reshape(take, 3, 32, 32).astype(np.float32) / 255.0
        )
        loaded += take
    imgs = torch.from_numpy(np.concatenate(imgs_list, axis=0))
    lbls = torch.from_numpy(np.concatenate(lbls_list, axis=0))
    imgs = ((imgs - mean) / std).contiguous()
    return imgs, lbls


def binary_uses_openmp(binary: Path) -> bool:
    """Returns True when `binary` links against an OpenMP runtime (libgomp/libomp)."""
    proc = subprocess.run(
        ["ldd", str(binary)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and (
        "libgomp" in proc.stdout or "libomp" in proc.stdout
    )


def resolve_cpu_bin(cpu_bin: Path | None, cuda_bin: Path, repo_root: Path) -> Path:
    """Resolves the CPU binary, preferring an OpenMP-linked cuda_bin when unspecified."""
    if cpu_bin is not None:
        return cpu_bin
    if cuda_bin.exists() and binary_uses_openmp(cuda_bin):
        return cuda_bin
    return repo_root / "build" / "cpu" / "cifar10"


def infini_run_cmd(
    infini_run_bin: Path,
    binary: Path,
    nproc_per_node: int,
    flags: list[str],
) -> list[str]:
    """Builds a single-node multi-process `infini_run` command line."""
    return [
        str(infini_run_bin),
        "--nnodes=1",
        f"--nproc_per_node={nproc_per_node}",
        str(binary),
    ] + flags


def run_subprocess(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env_overrides: dict[str, str] | None = None,
    timeout_s: int = 600,
    stderr_tail_chars: int = 3000,
) -> subprocess.CompletedProcess[str]:
    """Runs a subprocess with timeout enforcement and tail-capped error reporting."""
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}):\n"
            f"  cmd: {' '.join(cmd)}\n"
            f"  stdout:\n{proc.stdout[-stderr_tail_chars:]}\n"
            f"  stderr:\n{proc.stderr[-stderr_tail_chars:]}"
        )
    return proc
