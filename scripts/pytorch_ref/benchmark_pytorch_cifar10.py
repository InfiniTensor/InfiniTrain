#!/usr/bin/env python3
"""PyTorch FP32 CIFAR-10 throughput matrix benchmark & 20-epoch reference trainer.

Covers ALL mandatory PyTorch baseline metrics required by Feishu Wiki Section 四.5 & 六:
  1. Hardware & Software Provenance Header:
     GPU model, CPU model, CUDA & cuDNN versions, PyTorch version, CPU thread count,
     warmup steps, measured steps, and statistical aggregation method.
  2. Performance Benchmark Matrix (`--benchmark-only`, `--batch-sweep 32 64 128 256`, `--both-devices`):
     - `ResNet-18` & `MobileNetV2` on CUDA (and CPU)
     - Single-step latency (`mean_ms`, `p50_ms`, `p95_ms`), estimated 50k-image epoch time (`epoch_sec`),
       throughput (`images/sec`), peak GPU memory (`MB`)
     - Exact InfiniTrain acceptance thresholds (`>= 60%` cuDNN route, `>= 25%` custom CUDA kernel route)
  3. Full 20-Epoch CIFAR-10 Reference Training (`--train-epochs 20`):
     - `batch_size=128`, `epochs=20`, FP32, `SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)`, `CosineAnnealingLR`
     - Logs `epoch`, `step`, `lr`, `train_loss`, `test_loss`, `test_acc`, `throughput (img/s)`, `peak_gpu_mem_mb`
     - Checks official 20-epoch accuracy gates (`ResNet-18 >= 80%/75%`, `MobileNetV2 >= 70%/65%`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

try:
    from .models_ref import CIFAR10_MEAN, CIFAR10_STD, build_model
except ImportError:
    from models_ref import CIFAR10_MEAN, CIFAR10_STD, build_model  # type: ignore

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore

try:
    import torchvision  # type: ignore
    import torchvision.transforms as T  # type: ignore
except ImportError:
    torchvision = None  # type: ignore
    T = None  # type: ignore


ACCURACY_GATES: Dict[Tuple[str, bool], float] = {
    ("resnet18", True): 80.0,
    ("resnet18", False): 75.0,
    ("mobilenetv2", True): 70.0,
    ("mobilenetv2", False): 65.0,
}

CIFAR10_TRAIN_IMAGES = 50_000


def configure_precision(
    allow_tf32: bool = False,
    cudnn_benchmark: bool = True,
    cpu_threads: int | None = None,
) -> None:
    if cpu_threads is not None and cpu_threads > 0:
        torch.set_num_threads(cpu_threads)
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.backends.cudnn.benchmark = cudnn_benchmark


def collect_provenance(
    allow_tf32: bool, warmup_steps: int, measure_steps: int
) -> Dict[str, Any]:
    cuda_avail = bool(torch.cuda.is_available())
    cudnn_ver = (
        int(torch.backends.cudnn.version())
        if (cuda_avail and torch.backends.cudnn.is_available())
        else None
    )
    return {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": cudnn_ver,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_avail else None,
        "gpu_count": int(torch.cuda.device_count()) if cuda_avail else 0,
        "cpu_platform": platform.processor() or platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu_num_threads": int(torch.get_num_threads()),
        "allow_tf32": allow_tf32,
        "warmup_steps": warmup_steps,
        "measure_steps": measure_steps,
        "statistics_method": "per-step CUDA Event / perf_counter timing -> mean, p50, p95",
    }


def benchmark_synthetic_throughput(
    model_name: str,
    device: "torch.device",
    *,
    batch_size: int = 128,
    warmup_steps: int = 20,
    measure_steps: int = 100,
) -> Dict[str, Any]:
    model = build_model(model_name, num_classes=10).to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
    )

    x = torch.randn(batch_size, 3, 32, 32, device=device, dtype=torch.float32)
    y = torch.randint(0, 10, (batch_size,), device=device, dtype=torch.int64)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    for _ in range(warmup_steps):
        optimizer.zero_grad(set_to_none=True)
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

    step_ms_list: List[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        start_events = [
            torch.cuda.Event(enable_timing=True) for _ in range(measure_steps)
        ]
        end_events = [
            torch.cuda.Event(enable_timing=True) for _ in range(measure_steps)
        ]
        for i in range(measure_steps):
            start_events[i].record()
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            end_events[i].record()
        torch.cuda.synchronize(device)
        step_ms_list = [
            float(s.elapsed_time(e)) for s, e in zip(start_events, end_events)
        ]
        peak_mem_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    else:
        for _ in range(measure_steps):
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            step_ms_list.append((time.perf_counter() - t0) * 1000.0)
        peak_mem_mb = 0.0

    arr_ms = np.asarray(step_ms_list, dtype=np.float64)
    mean_ms = float(np.mean(arr_ms))
    p50_ms, p95_ms = np.quantile(arr_ms, [0.50, 0.95])
    imgs_per_sec = (batch_size * 1000.0) / max(mean_ms, 1e-9)
    steps_per_epoch = math.ceil(CIFAR10_TRAIN_IMAGES / batch_size)
    est_epoch_sec = (steps_per_epoch * mean_ms) / 1000.0
    gpu_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else f"CPU({torch.get_num_threads()}T)"
    )

    return {
        "model": model_name,
        "device": str(device),
        "hw_name": gpu_name,
        "batch_size": batch_size,
        "mean_ms_per_step": round(mean_ms, 4),
        "p50_ms_per_step": round(float(p50_ms), 4),
        "p95_ms_per_step": round(float(p95_ms), 4),
        "est_epoch_sec": round(est_epoch_sec, 2),
        "images_per_sec": round(imgs_per_sec, 2),
        "target_60pct_cudnn_img_s": round(imgs_per_sec * 0.60, 2),
        "target_25pct_custom_img_s": round(imgs_per_sec * 0.25, 2),
        "peak_cuda_mem_mb": round(peak_mem_mb, 2),
    }


def train_cifar10_reference(
    model_name: str,
    device: "torch.device",
    *,
    data_dir: Path,
    epochs: int = 20,
    batch_size: int = 128,
    augment: bool = True,
    num_workers: int = 2,
    seed: int = 2026,
) -> Dict[str, Any]:
    if torchvision is None or T is None:
        raise RuntimeError(
            "`torchvision` is required for `--train-epochs` CIFAR-10 download/loading."
        )

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    train_tfms: List[Any] = []
    if augment:
        train_tfms.extend([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(p=0.5)])
    train_tfms.extend([T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
    test_tfms = T.Compose([T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)])

    train_set = torchvision.datasets.CIFAR10(
        root=str(data_dir), train=True, download=True, transform=T.Compose(train_tfms)
    )
    test_set = torchvision.datasets.CIFAR10(
        root=str(data_dir), train=False, download=True, transform=test_tfms
    )

    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=256,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(model_name, num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=0.0
    )

    history: List[Dict[str, Any]] = []
    best_acc = 0.0
    global_step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        cur_lr = float(optimizer.param_groups[0]["lr"])
        t0 = time.perf_counter()
        running_loss = 0.0
        correct = 0
        total = 0

        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            global_step += 1
            bs = by.size(0)
            running_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == by).sum().item())
            total += bs

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_mem_mb = float(torch.cuda.max_memory_allocated(device)) / (
                1024.0 * 1024.0
            )
        else:
            peak_mem_mb = 0.0
        train_sec = time.perf_counter() - t0
        scheduler.step()

        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for tx, ty in test_loader:
                tx = tx.to(device, non_blocking=True)
                ty = ty.to(device, non_blocking=True)
                t_logits = model(tx)
                t_loss = criterion(t_logits, ty)
                bs = ty.size(0)
                test_loss += float(t_loss.item()) * bs
                test_correct += int((t_logits.argmax(dim=1) == ty).sum().item())
                test_total += bs

        train_acc = 100.0 * correct / max(total, 1)
        test_acc = 100.0 * test_correct / max(test_total, 1)
        best_acc = max(best_acc, test_acc)
        rec = {
            "epoch": epoch,
            "step": global_step,
            "lr": round(cur_lr, 6),
            "train_loss": round(running_loss / max(total, 1), 4),
            "train_acc_pct": round(train_acc, 2),
            "test_loss": round(test_loss / max(test_total, 1), 4),
            "test_acc_pct": round(test_acc, 2),
            "epoch_sec": round(train_sec, 2),
            "train_img_per_sec": round(total / max(train_sec, 1e-9), 2),
            "peak_cuda_mem_mb": round(peak_mem_mb, 2),
        }
        history.append(rec)
        print(
            f"[{model_name}][Epoch {epoch:02d}/{epochs:02d} | step={global_step}] lr={rec['lr']:.5f} "
            f"train_loss={rec['train_loss']:.4f} test_loss={rec['test_loss']:.4f} "
            f"test_acc={rec['test_acc_pct']:.2f}% throughput={rec['train_img_per_sec']:.1f} img/s "
            f"peak_mem={rec['peak_cuda_mem_mb']:.1f} MB"
        )

    gate = ACCURACY_GATES[(model_name, augment)]
    return {
        "model": model_name,
        "augment": augment,
        "epochs": epochs,
        "final_test_acc_pct": history[-1]["test_acc_pct"] if history else 0.0,
        "best_test_acc_pct": round(best_acc, 2),
        "official_gate_pct": gate,
        "gate_passed": bool((history[-1]["test_acc_pct"] if history else 0.0) >= gate),
        "history": history,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="PyTorch FP32 CIFAR-10 benchmark matrix & 20-epoch reference trainer."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["resnet18", "mobilenetv2"],
        choices=["resnet18", "mobilenetv2"],
    )
    parser.add_argument(
        "--device", default="cuda", help="Primary target device ('cuda' or 'cpu')."
    )
    parser.add_argument(
        "--both-devices",
        action="store_true",
        help="Benchmark both CUDA and CPU (per Section 四.5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Default mini-batch size (official=128).",
    )
    parser.add_argument(
        "--batch-sweep",
        type=int,
        nargs="*",
        default=None,
        help="Optional batch sizes sweep, e.g. `--batch-sweep 32 64 128 256`.",
    )
    parser.add_argument(
        "--cpu-threads", type=int, default=None, help="Explicit torch CPU thread count."
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=20,
        help="Warmup steps for synthetic benchmark.",
    )
    parser.add_argument(
        "--measure-steps",
        type=int,
        default=100,
        help="Timed steps for synthetic benchmark.",
    )
    parser.add_argument(
        "--benchmark-only",
        action="store_true",
        help="Run synthetic throughput benchmark only.",
    )
    parser.add_argument(
        "--train-epochs",
        type=int,
        default=0,
        help="If > 0, run CIFAR-10 reference training.",
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable RandomCrop + RandomHorizontalFlip.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("./data/cifar10"),
        help="CIFAR-10 cache directory.",
    )
    parser.add_argument(
        "--allow-tf32",
        action="store_true",
        help="Allow TF32 on Ampere+/Blackwell (default: False).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save JSON benchmark report.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Reproducible model, input and label sampling.",
    )
    args = parser.parse_args(argv)

    if torch is None:
        print(
            "[SKIP] PyTorch is not installed in the current Python environment; "
            "run `benchmark_pytorch_cifar10.py` on Colab/Linux GPU.",
            file=sys.stderr,
        )
        return 2

    configure_precision(
        allow_tf32=args.allow_tf32, cudnn_benchmark=True, cpu_threads=args.cpu_threads
    )
    prov = collect_provenance(args.allow_tf32, args.warmup_steps, args.measure_steps)

    prov["seed"] = args.seed
    devices: List[torch.device] = []
    if args.both_devices:
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        devices.append(torch.device("cpu"))
    else:
        dev_str = args.device
        if dev_str == "cuda" and not torch.cuda.is_available():
            print("[WARN] CUDA not available; falling back to CPU.", file=sys.stderr)
            dev_str = "cpu"
        devices.append(torch.device(dev_str))

    batch_sizes = args.batch_sweep if args.batch_sweep else [args.batch_size]
    full_report: Dict[str, Any] = {"provenance": prov, "benchmarks": [], "training": []}

    for dev in devices:
        # Use fewer steps automatically on CPU so bs=256 CPU sweep finishes promptly unless overridden
        w_steps = min(args.warmup_steps, 3) if dev.type == "cpu" else args.warmup_steps
        m_steps = (
            min(args.measure_steps, 10) if dev.type == "cpu" else args.measure_steps
        )
        for mname in args.models:
            for bs in batch_sizes:
                torch.manual_seed(args.seed)
                bench = benchmark_synthetic_throughput(
                    mname,
                    dev,
                    batch_size=bs,
                    warmup_steps=w_steps,
                    measure_steps=m_steps,
                )
                full_report["benchmarks"].append(bench)
                print(
                    f"[BENCH] {mname:12s} | {bench['hw_name']:22s} | bs={bs:3d} | "
                    f"mean={bench['mean_ms_per_step']:7.2f} ms (p50={bench['p50_ms_per_step']:.2f}, p95={bench['p95_ms_per_step']:.2f}) | "
                    f"epoch~={bench['est_epoch_sec']:6.1f}s | {bench['images_per_sec']:8.1f} img/s | "
                    f"mem={bench['peak_cuda_mem_mb']:6.1f} MB | 60%>={bench['target_60pct_cudnn_img_s']:.1f}"
                )

    if not args.benchmark_only and args.train_epochs > 0:
        primary_dev = devices[0]
        for mname in args.models:
            tr = train_cifar10_reference(
                mname,
                primary_dev,
                data_dir=args.data_dir,
                epochs=args.train_epochs,
                batch_size=args.batch_size,
                augment=(not args.no_augment),
                seed=args.seed,
            )
            full_report["training"].append(tr)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())
