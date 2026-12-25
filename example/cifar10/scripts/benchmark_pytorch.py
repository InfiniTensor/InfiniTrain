"""PyTorch reference throughput & peak-memory benchmark matching `cifar10 --mode=bench`.

Implements the B1 unified measurement protocol:
  - Strict FP32 explicitly disables both matmul and cuDNN TF32 unless `--allow-tf32`.
  - FP16 on CUDA enables `torch.amp.GradScaler` by default (matching InfiniTrain's
    `--grad_scaler=true`, `init_scale=65536`, `growth_interval=2000`) unless
    `--no-grad-scaler` is passed, and records `updated_steps`, `skipped_steps`,
    and final `grad_scale`.
  - Supports both `--input-mode constant` (legacy parity with 0.25 fill) and
    `--input-mode random` (deterministic seeded inputs with SHA-256 provenance).
  - Verifies post-run loss/parameter finiteness and parameter update occurrence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from export_pytorch_ref import compute_state_dict_sha256
from model_configs import build_model, load_model_config, save_infinitrain_state_dict


def parse_dtype(dtype_str: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if dtype_str not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_str}")
    return mapping[dtype_str]


def _tensor_pair_sha256(x: torch.Tensor, y: torch.Tensor) -> str:
    h = hashlib.sha256()
    for t in (x.detach().cpu().contiguous(), y.detach().cpu().contiguous()):
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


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
    grad_scaler: bool | None = None,
    grad_scaler_init_scale: float = 65536.0,
    grad_scaler_growth_interval: int = 2000,
    input_mode: str = "constant",
    seed: int = 42,
    export_bench_dir: Path | None = None,
) -> dict[str, Any]:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if image_size <= 0:
        raise ValueError(f"image_size must be > 0, got {image_size}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if bench_steps <= 0:
        raise ValueError(f"bench_steps must be > 0, got {bench_steps}")
    if input_mode not in ("constant", "random"):
        raise ValueError(f"Unsupported input_mode: {input_mode!r}")

    tf32_matmul_allowed = False
    tf32_cudnn_allowed = False
    cudnn_version: int | None = None
    if device_str == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
        torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
        tf32_matmul_allowed = bool(torch.backends.cuda.matmul.allow_tf32)
        tf32_cudnn_allowed = bool(torch.backends.cudnn.allow_tf32)
        cudnn_version = torch.backends.cudnn.version()

    torch.manual_seed(seed)
    if device_str == "cuda":
        torch.cuda.manual_seed_all(seed)

    device = torch.device(device_str)
    amp_dtype = parse_dtype(dtype_str)
    use_amp = amp_dtype != torch.float32
    use_scaler = (
        (device_str == "cuda" and amp_dtype == torch.float16)
        if grad_scaler is None
        else (bool(grad_scaler) and device_str == "cuda" and amp_dtype == torch.float16)
    )

    cfg = load_model_config()
    num_classes = int(cfg["dataset"]["num_classes"])
    model = build_model(model_name, cfg).to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )

    step_counter = [0]
    hook_handle = optimizer.register_step_post_hook(
        lambda _opt, _args, _kwargs: step_counter.__setitem__(0, step_counter[0] + 1)
    )

    scaler = (
        torch.amp.GradScaler(
            "cuda",
            init_scale=grad_scaler_init_scale,
            growth_factor=2.0,
            backoff_factor=0.5,
            growth_interval=grad_scaler_growth_interval,
            enabled=True,
        )
        if use_scaler
        else None
    )

    if input_mode == "constant":
        x_cpu = torch.full(
            (batch_size, 3, image_size, image_size),
            0.25,
            dtype=torch.float32,
        )
        y_cpu = torch.ones((batch_size,), dtype=torch.int64)
    else:
        gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
        x_cpu = torch.randn(
            (batch_size, 3, image_size, image_size),
            generator=gen,
            dtype=torch.float32,
        )
        y_cpu = torch.randint(0, num_classes, (batch_size,), generator=gen)

    input_sha256 = _tensor_pair_sha256(x_cpu, y_cpu)
    weights_sha256 = None
    if export_bench_dir is not None:
        state = model.state_dict()
        weights_sha256 = compute_state_dict_sha256(state)
        save_infinitrain_state_dict(export_bench_dir / "init_weights.bin", state)
        save_infinitrain_state_dict(
            export_bench_dir / "inputs.bin",
            {"step_0.input": x_cpu, "step_0.target": y_cpu},
        )
    x = x_cpu.to(device)
    y = y_cpu.to(device)

    first_param = next(model.parameters())
    param_snapshot_before_bench: torch.Tensor | None = None
    last_loss: torch.Tensor | None = None

    def step() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast(device_type=device_str, dtype=amp_dtype):
                logits = model(x)
                loss = criterion(logits, y)
        else:
            logits = model(x)
            loss = criterion(logits, y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        return loss

    try:
        for _ in range(warmup_steps):
            last_loss = step()

        if device_str == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        param_snapshot_before_bench = first_param.detach().clone()
        steps_before = step_counter[0]

        t0 = time.perf_counter()
        for _ in range(bench_steps):
            last_loss = step()
        if device_str == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        updated_steps = step_counter[0] - steps_before
        skipped_steps = bench_steps - updated_steps
    finally:
        hook_handle.remove()

    last_loss_val = (
        float(last_loss.detach().cpu().item())
        if last_loss is not None
        else float("nan")
    )
    params_finite = all(
        bool(torch.isfinite(p.detach()).all()) for p in model.parameters()
    )
    finite_ok = math.isfinite(last_loss_val) and params_finite
    param_updated = bool(
        param_snapshot_before_bench is not None
        and not torch.equal(first_param.detach(), param_snapshot_before_bench)
    )

    ms_per_step = elapsed_ms / bench_steps
    images_per_sec = batch_size / (ms_per_step / 1000.0)
    peak_used_mb = 0
    peak_reserved_mb = 0
    memory_scope = "cpu_untracked"
    if device_str == "cpu" and sys.platform.startswith("linux"):
        import resource

        peak_used_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
        memory_scope = "process_peak_rss"
    if device_str == "cuda":
        peak_used_mb = int(torch.cuda.max_memory_allocated(device) // (1024 * 1024))
        peak_reserved_mb = int(torch.cuda.max_memory_reserved(device) // (1024 * 1024))
        memory_scope = "pytorch_cuda_allocator"

    return {
        "framework": "pytorch",
        "mode": "bench",
        "model": model_name,
        "device": device_str,
        "dtype": dtype_str,
        "batch_size": batch_size,
        "world_size": 1,
        "image_size": image_size,
        "warmup_steps": warmup_steps,
        "bench_steps": bench_steps,
        "updated_steps": updated_steps,
        "skipped_steps": skipped_steps,
        "grad_scaler": use_scaler,
        "grad_scale": float(scaler.get_scale()) if scaler is not None else 1.0,
        "allow_tf32": bool(allow_tf32) if device_str == "cuda" else False,
        "tf32_matmul_allowed": tf32_matmul_allowed,
        "tf32_cudnn_allowed": tf32_cudnn_allowed,
        "cudnn_benchmark": bool(cudnn_benchmark) if device_str == "cuda" else False,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "input_mode": input_mode,
        "seed": seed,
        "input_sha256": input_sha256,
        "init_weights_sha256": weights_sha256,
        "last_loss": round(last_loss_val, 6) if math.isfinite(last_loss_val) else None,
        "finite_ok": finite_ok,
        "param_updated": param_updated,
        "ms_per_step": round(ms_per_step, 4),
        "images_per_sec": round(images_per_sec, 2),
        "peak_used_mb": peak_used_mb,
        "peak_reserved_mb": peak_reserved_mb,
        "memory_scope": memory_scope,
        "torch_version": torch.__version__,
        "cudnn_version": cudnn_version,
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
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Require deterministic algorithms (set CUBLAS_WORKSPACE_CONFIG=:4096:8 on CUDA).",
    )
    parser.add_argument(
        "--no-grad-scaler",
        action="store_true",
        help="Disable torch.amp.GradScaler for CUDA float16 (enabled by default).",
    )
    parser.add_argument("--grad-scaler-init-scale", type=float, default=65536.0)
    parser.add_argument("--grad-scaler-growth-interval", type=int, default=2000)
    parser.add_argument(
        "--input-mode",
        choices=("constant", "random"),
        default="constant",
        help="Synthetic input mode: constant (0.25 fill) or seeded random.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-bench-dir", type=Path)
    parser.add_argument("--metrics-jsonl", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    grad_scaler_opt: bool | None = False if args.no_grad_scaler else None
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
        grad_scaler=grad_scaler_opt,
        grad_scaler_init_scale=args.grad_scaler_init_scale,
        grad_scaler_growth_interval=args.grad_scaler_growth_interval,
        input_mode=args.input_mode,
        seed=args.seed,
        export_bench_dir=args.export_bench_dir,
    )
    print(
        f"[PYTORCH BENCH] model={record['model']} device={record['device']} "
        f"dtype={record['dtype']} bs={record['batch_size']} img={record['image_size']} "
        f"tf32={int(record['allow_tf32'])} scaler={int(record['grad_scaler'])} "
        f"upd={record['updated_steps']}/{record['bench_steps']} "
        f"skip={record['skipped_steps']} | "
        f"{record['ms_per_step']:.2f} ms/step | {record['images_per_sec']:.1f} img/s | "
        f"peak used: {record['peak_used_mb']} MB | peak reserved: {record['peak_reserved_mb']} MB"
    )
    if args.metrics_jsonl is not None:
        args.metrics_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.metrics_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    if not record["finite_ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
