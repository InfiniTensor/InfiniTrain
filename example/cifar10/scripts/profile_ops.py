"""Operator-level profiling, bottleneck analysis, and compatibility matrix runner.

Supports two modes (or both via --all):
  1. --profile: Runs build/cuda_profile/cifar10 (compiled with PROFILE_MODE=ON)
     on ResNet-18 and MobileNetV2, parses per-kernel host/device timings from the
     steady-state window, aggregates into operator families, and emits a
     comparative bottleneck breakdown.
  2. --matrix: Runs the full compatibility matrix across
     models ({resnet18, mobilenet_v2}) x batch sizes ({1, 32, 64, 128, 256}) x
     resolutions ({32, 64, 128}) x backends ({cpu, cuda, 2gpu_ddp}) x
     dtypes ({float32, bfloat16, float16}) = 270 configurations, verifying clean
     exit, BENCH_SUMMARY emission, and finite training loss.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    BENCH_SUMMARY_RE,
    infini_run_cmd,
    pick_free_gpus,
    resolve_cpu_bin,
    run_subprocess,
)
from pytorch_models import DEFAULT_CONFIG_PATH

PEAK_MEM_RE = re.compile(r"Peak Device Memory Usage:\s*(\d+)\s*MB")

KERNEL_ROW_RE = re.compile(
    r"^\s*(\S+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s*$"
)

OPERATOR_FAMILY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Conv2d", ("Conv2d",)),
    ("BatchNorm2d", ("BatchNorm2d",)),
    ("ReLU/ReLU6", ("ReLU", "Clamp")),
    ("Pooling", ("MaxPool2d", "AdaptiveAvgPool2d", "AvgPool2d")),
    ("Linear", ("Linear", "Gemm")),
    ("CrossEntropy", ("CrossEntropy",)),
    ("SGD", ("SGDAccumulateGrad", "AdamAccumulateGrad")),
    (
        "Elementwise/Add",
        ("Add", "Sub", "Mul", "Div", "AccumulateGrad", "AmpUnscale"),
    ),
    ("Cast/Fill/Copy", ("Cast", "Fill", "NoOp")),
]


@dataclass
class KernelStat:
    name: str
    count: int
    host_total_us: int
    host_pct: float
    device_total_us: int
    device_pct: float
    avg_host_us: int
    avg_device_us: int
    family: str


@dataclass
class FamilyStat:
    family: str
    calls: int
    host_total_us: int
    host_pct: float
    device_total_us: int
    device_pct: float


@dataclass
class ProfileSummary:
    model: str
    dtype: str
    batch_size: int
    warmup_steps: int
    measure_steps: int
    peak_mem_mb: int
    total_device_us: int
    total_host_us: int
    total_calls: int
    step_ms: float
    samples_per_sec: float
    kernels: list[KernelStat]
    families: list[FamilyStat]


@dataclass
class MatrixEntry:
    model: str
    backend: str
    dtype: str
    resolution: int
    batch_size: int
    status: str
    step_ms: float
    samples_per_sec: float
    peak_used_mb: int
    peak_reserved_mb: int
    final_loss: float | None
    skipped_steps: int
    elapsed_s: float
    error: str = ""


def classify_operator_family(kernel_name: str) -> str:
    for family, prefixes in OPERATOR_FAMILY_RULES:
        for prefix in prefixes:
            if kernel_name.startswith(prefix):
                return family
    return "Other"


def parse_profiler_report(
    report_text: str, tag: str = "Train_SteadyState"
) -> tuple[int, list[KernelStat]]:
    in_tag = False
    peak_mem_mb = 0
    kernels: list[KernelStat] = []

    for line in report_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Tag:"):
            current_tag = stripped.split(":", 1)[1].strip()
            in_tag = current_tag == tag
            continue
        if not in_tag:
            continue
        if stripped.startswith("=== Profiler Report"):
            break
        m_mem = PEAK_MEM_RE.search(line)
        if m_mem:
            peak_mem_mb = int(m_mem.group(1))
            continue
        m_row = KERNEL_ROW_RE.match(line)
        if m_row:
            name = m_row.group(1)
            kernels.append(
                KernelStat(
                    name=name,
                    count=int(m_row.group(2)),
                    host_total_us=int(m_row.group(3)),
                    host_pct=float(m_row.group(4)),
                    device_total_us=int(m_row.group(5)),
                    device_pct=float(m_row.group(6)),
                    avg_host_us=int(m_row.group(7)),
                    avg_device_us=int(m_row.group(8)),
                    family=classify_operator_family(name),
                )
            )
    return peak_mem_mb, kernels


def aggregate_families(kernels: list[KernelStat]) -> list[FamilyStat]:
    total_host = sum(k.host_total_us for k in kernels)
    total_dev = sum(k.device_total_us for k in kernels)
    by_family: dict[str, list[int]] = {}
    for k in kernels:
        slot = by_family.setdefault(k.family, [0, 0, 0])
        slot[0] += k.count
        slot[1] += k.host_total_us
        slot[2] += k.device_total_us

    families: list[FamilyStat] = []
    for fam, (calls, host_us, dev_us) in by_family.items():
        families.append(
            FamilyStat(
                family=fam,
                calls=calls,
                host_total_us=host_us,
                host_pct=(100.0 * host_us / total_host) if total_host > 0 else 0.0,
                device_total_us=dev_us,
                device_pct=(100.0 * dev_us / total_dev) if total_dev > 0 else 0.0,
            )
        )
    families.sort(key=lambda f: f.device_total_us, reverse=True)
    return families


def run_profile_case(
    *,
    profile_bin: Path,
    dataset_dir: Path,
    model: str,
    dtype: str,
    batch_size: int,
    warmup_steps: int,
    measure_steps: int,
    gpu: str,
    work_dir: Path,
) -> ProfileSummary:
    total_steps = warmup_steps + measure_steps
    report_prefix = work_dir / f"profile_{model}_{dtype}_bs{batch_size}"
    flags = [
        f"--model={model}",
        f"--model_config={DEFAULT_CONFIG_PATH}",
        f"--dataset={dataset_dir}",
        "--device=cuda",
        f"--dtype={dtype}",
        f"--batch_size={batch_size}",
        "--epochs=1",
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
        f"--profile_report_path={report_prefix}",
    ]
    proc = run_subprocess(
        [str(profile_bin)] + flags,
        cwd=work_dir,
        env_overrides={"CUDA_VISIBLE_DEVICES": gpu},
        timeout_s=600,
    )

    m_bench = BENCH_SUMMARY_RE.search(proc.stderr)
    step_ms = float(m_bench.group(10)) if m_bench else 0.0
    sps = float(m_bench.group(11)) if m_bench else 0.0

    rank_files = sorted(work_dir.glob(f"{report_prefix.name}.rank*"))
    if not rank_files:
        raise RuntimeError(
            f"No profiler report files found matching {report_prefix}.rank* "
            f"(is {profile_bin} built with -DPROFILE_MODE=ON?)"
        )
    report_text = rank_files[0].read_text(encoding="utf-8")
    peak_mem_mb, kernels = parse_profiler_report(report_text, tag="Train_SteadyState")
    if not kernels:
        raise RuntimeError(
            f"Empty Train_SteadyState profiler table in {rank_files[0]}:\n{report_text[:1000]}"
        )

    families = aggregate_families(kernels)
    return ProfileSummary(
        model=model,
        dtype=dtype,
        batch_size=batch_size,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
        peak_mem_mb=peak_mem_mb,
        total_device_us=sum(k.device_total_us for k in kernels),
        total_host_us=sum(k.host_total_us for k in kernels),
        total_calls=sum(k.count for k in kernels),
        step_ms=step_ms,
        samples_per_sec=sps,
        kernels=kernels,
        families=families,
    )


def format_profile_markdown(summaries: list[ProfileSummary]) -> str:
    lines: list[str] = ["## Operator-Level Profiling & Bottleneck Analysis", ""]
    for s in summaries:
        lines.append(
            f"### {s.model} (`dtype={s.dtype}`, `bs={s.batch_size}`, "
            f"`warmup={s.warmup_steps}`, `steps={s.measure_steps}`, "
            f"`peak_mem={s.peak_mem_mb} MB`)"
        )
        lines.append("")
        lines.append(
            f"- Steady-state profiled window: **{s.total_device_us / 1e3:.2f} ms** "
            f"device kernel time, **{s.total_host_us / 1e3:.2f} ms** host time, "
            f"**{s.total_calls}** kernel invocations "
            f"({s.total_calls / max(1, s.measure_steps):.1f} kernels/step)."
        )
        lines.append("")
        lines.append("#### Operator-Family Breakdown")
        lines.append("")
        lines.append(
            "| Operator Family | Calls | Calls/Step | Device Total (ms) | Device % | "
            "Host Total (ms) | Host % |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for fam in s.families:
            lines.append(
                f"| {fam.family} | {fam.calls} | "
                f"{fam.calls / max(1, s.measure_steps):.1f} | "
                f"{fam.device_total_us / 1e3:.2f} | {fam.device_pct:.2f}% | "
                f"{fam.host_total_us / 1e3:.2f} | {fam.host_pct:.2f}% |"
            )
        lines.append("")
        lines.append("#### Per-Kernel Breakdown (Sorted by Device %)")
        lines.append("")
        lines.append(
            "| Kernel | Family | Count | Device Total (ms) | Device % | "
            "Avg Device (us) | Host Total (ms) | Host % |"
        )
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for k in s.kernels:
            lines.append(
                f"| `{k.name}` | {k.family} | {k.count} | "
                f"{k.device_total_us / 1e3:.2f} | {k.device_pct:.2f}% | "
                f"{k.avg_device_us} | {k.host_total_us / 1e3:.2f} | "
                f"{k.host_pct:.2f}% |"
            )
        lines.append("")

    # Automated ResNet-18 vs MobileNetV2 bottleneck comparison when both exist.
    by_key = {(s.model, s.dtype): s for s in summaries}
    dtypes_seen = sorted({s.dtype for s in summaries})
    for dt in dtypes_seen:
        rn = by_key.get(("resnet18", dt))
        mn = by_key.get(("mobilenet_v2", dt))
        if rn is None or mn is None:
            continue

        def fam_pct(summary: ProfileSummary, name: str) -> float:
            for f in summary.families:
                if f.family == name:
                    return f.device_pct
            return 0.0

        rn_conv = fam_pct(rn, "Conv2d")
        rn_bn = fam_pct(rn, "BatchNorm2d")
        rn_act = fam_pct(rn, "ReLU/ReLU6")
        rn_sgd = fam_pct(rn, "SGD")
        mn_conv = fam_pct(mn, "Conv2d")
        mn_bn = fam_pct(mn, "BatchNorm2d")
        mn_act = fam_pct(mn, "ReLU/ReLU6")
        mn_sgd = fam_pct(mn, "SGD")
        lines.append(f"### Bottleneck Comparison (`dtype={dt}`)")
        lines.append("")
        lines.append(
            f"- **ResNet-18** (`{rn.total_calls / max(1, rn.measure_steps):.0f}` kernels/step): "
            f"compute-dense 3x3 convolutions dominate at **{rn_conv:.2f}%** of device time, "
            f"with BatchNorm2d at **{rn_bn:.2f}%**, ReLU at **{rn_act:.2f}%**, "
            f"and multi-tensor SGD at **{rn_sgd:.2f}%**."
        )
        lines.append(
            f"- **MobileNetV2** (`{mn.total_calls / max(1, mn.measure_steps):.0f}` kernels/step): "
            f"lightweight inverted residual blocks shift a larger share to memory-bandwidth-bound "
            f"BatchNorm2d (**{mn_bn:.2f}%**) and ReLU6 (**{mn_act:.2f}%**), while Conv2d "
            f"(1x1 pointwise + 3x3 depthwise) accounts for **{mn_conv:.2f}%** and SGD **{mn_sgd:.2f}%**."
        )
        lines.append("")
    return "\n".join(lines)


def run_matrix_cell(
    *,
    cpu_bin: Path,
    cuda_bin: Path,
    infini_run_bin: Path,
    model: str,
    backend: str,
    dtype: str,
    resolution: int,
    batch_size: int,
    gpus: str,
    omp_threads: int,
    work_dir: Path,
) -> MatrixEntry:
    t0 = time.perf_counter()
    if backend == "cpu":
        device_flag = "cpu"
        ddp_size = 1
        binary = cpu_bin
        if resolution == 32 and batch_size <= 32:
            warmup_steps, max_steps = 1, 2
        else:
            warmup_steps, max_steps = 0, 1
        env_overrides = {"OMP_NUM_THREADS": str(omp_threads)}
    elif backend == "cuda":
        device_flag = "cuda"
        ddp_size = 1
        binary = cuda_bin
        warmup_steps, max_steps = 1, 3
        gpu0 = gpus.split(",")[0].strip()
        env_overrides = {
            "CUDA_VISIBLE_DEVICES": gpu0,
            "OMP_NUM_THREADS": str(min(4, omp_threads)),
        }
    elif backend == "2gpu_ddp":
        device_flag = "cuda"
        ddp_size = 2
        binary = cuda_bin
        warmup_steps, max_steps = 1, 3
        env_overrides = {
            "CUDA_VISIBLE_DEVICES": gpus,
            "OMP_NUM_THREADS": str(min(4, omp_threads)),
        }
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    flags = [
        f"--model={model}",
        f"--model_config={DEFAULT_CONFIG_PATH}",
        f"--device={device_flag}",
        f"--dtype={dtype}",
        f"--batch_size={batch_size}",
        f"--image_size={resolution}",
        "--synthetic_data=true",
        "--epochs=1",
        f"--warmup_steps={warmup_steps}",
        f"--max_steps={max_steps}",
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
        cmd = infini_run_cmd(infini_run_bin, binary, ddp_size, flags)
    else:
        cmd = [str(binary)] + flags

    try:
        proc = run_subprocess(
            cmd,
            cwd=work_dir,
            env_overrides=env_overrides,
            timeout_s=900 if backend == "cpu" else 300,
            stderr_tail_chars=1500,
        )
        elapsed_s = time.perf_counter() - t0
        m = BENCH_SUMMARY_RE.search(proc.stderr)
        if m is None:
            return MatrixEntry(
                model=model,
                backend=backend,
                dtype=dtype,
                resolution=resolution,
                batch_size=batch_size,
                status="FAIL",
                step_ms=0.0,
                samples_per_sec=0.0,
                peak_used_mb=0,
                peak_reserved_mb=0,
                final_loss=None,
                skipped_steps=0,
                elapsed_s=elapsed_s,
                error="Missing BENCH_SUMMARY in stderr",
            )
        step_ms = float(m.group(10))
        sps = float(m.group(11))
        peak_used = int(m.group(13))
        peak_res = int(m.group(14))
        loss_str = m.group(16)
        skipped_str = m.group(17)
        final_loss = float(loss_str) if loss_str is not None else float("nan")
        skipped_steps = int(skipped_str) if skipped_str is not None else 0
        if not math.isfinite(final_loss):
            return MatrixEntry(
                model=model,
                backend=backend,
                dtype=dtype,
                resolution=resolution,
                batch_size=batch_size,
                status="FAIL",
                step_ms=step_ms,
                samples_per_sec=sps,
                peak_used_mb=peak_used,
                peak_reserved_mb=peak_res,
                final_loss=None,
                skipped_steps=skipped_steps,
                elapsed_s=elapsed_s,
                error=f"Non-finite final_loss={loss_str}",
            )
        return MatrixEntry(
            model=model,
            backend=backend,
            dtype=dtype,
            resolution=resolution,
            batch_size=batch_size,
            status="PASS",
            step_ms=step_ms,
            samples_per_sec=sps,
            peak_used_mb=peak_used,
            peak_reserved_mb=peak_res,
            final_loss=final_loss,
            skipped_steps=skipped_steps,
            elapsed_s=elapsed_s,
        )
    except Exception as exc:  # noqa: BLE001
        elapsed_s = time.perf_counter() - t0
        return MatrixEntry(
            model=model,
            backend=backend,
            dtype=dtype,
            resolution=resolution,
            batch_size=batch_size,
            status="FAIL",
            step_ms=0.0,
            samples_per_sec=0.0,
            peak_used_mb=0,
            peak_reserved_mb=0,
            final_loss=None,
            skipped_steps=0,
            elapsed_s=elapsed_s,
            error=str(exc)[-400:],
        )


def format_matrix_markdown(
    entries: list[MatrixEntry],
    models: list[str],
    backends: list[str],
    dtypes: list[str],
    resolutions: list[int],
    batch_sizes: list[int],
) -> str:
    passed = sum(1 for e in entries if e.status == "PASS")
    total = len(entries)
    by_key = {
        (e.model, e.backend, e.dtype, e.resolution, e.batch_size): e for e in entries
    }

    lines: list[str] = [
        "## Compatibility Matrix",
        "",
        f"Overall: **{passed}/{total} PASS**",
        "",
        "| Model | Backend | Dtype | Resolution | "
        + " | ".join(f"bs={bs}" for bs in batch_sizes)
        + " |",
        "| --- | --- | --- | ---: | " + " | ".join("---:" for _ in batch_sizes) + " |",
    ]
    for model in models:
        for backend in backends:
            for dtype in dtypes:
                for res in resolutions:
                    cells: list[str] = []
                    for bs in batch_sizes:
                        e = by_key.get((model, backend, dtype, res, bs))
                        if e is None:
                            cells.append("N/A")
                        elif e.status == "PASS":
                            if backend == "cpu":
                                cells.append(f"PASS ({e.step_ms:.0f}ms)")
                            else:
                                cells.append(
                                    f"PASS ({e.step_ms:.1f}ms, {e.peak_used_mb}MB)"
                                )
                        else:
                            cells.append("FAIL")
                    lines.append(
                        f"| {model} | {backend} | {dtype} | {res}x{res} | "
                        + " | ".join(cells)
                        + " |"
                    )
    lines.append("")
    failures = [e for e in entries if e.status != "PASS"]
    if failures:
        lines.append("### Failures")
        lines.append("")
        for f in failures:
            lines.append(
                f"- `{f.model}/{f.backend}/{f.dtype}/res={f.resolution}/bs={f.batch_size}`: "
                f"{f.error}"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Operator-level profiler analysis and compatibility matrix runner."
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Run operator-level CUDA profiling on ResNet-18 & MobileNetV2",
    )
    parser.add_argument(
        "--matrix",
        action="store_true",
        help="Run the full 270-cell compatibility matrix",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run both --profile and --matrix",
    )
    parser.add_argument(
        "--profile-bin",
        type=Path,
        default=repo_root / "build" / "cuda_profile" / "cifar10",
    )
    parser.add_argument(
        "--cuda-bin",
        type=Path,
        default=repo_root / "build" / "cuda" / "cifar10",
    )
    parser.add_argument(
        "--cpu-bin",
        type=Path,
        default=None,
        help="Binary for CPU matrix cells (defaults to build/cuda/cifar10 if OMP-enabled, else build/cpu/cifar10)",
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
        help="Comma-separated GPU indices (2 GPUs needed for 2gpu_ddp; auto-selected if empty)",
    )
    parser.add_argument(
        "--omp-threads",
        type=int,
        default=int(os.environ.get("OMP_NUM_THREADS", min(16, os.cpu_count() or 1))),
    )
    parser.add_argument(
        "--cpu-workers",
        type=int,
        default=1,
        help="Concurrent worker processes for CPU matrix cells (>1 splits host cores)",
    )
    parser.add_argument(
        "--profile-dtypes",
        type=str,
        default="float32",
        help="Comma-separated dtypes to profile in --profile mode",
    )
    parser.add_argument("--profile-batch-size", type=int, default=128)
    parser.add_argument("--profile-warmup", type=int, default=5)
    parser.add_argument("--profile-steps", type=int, default=20)
    parser.add_argument("--models", type=str, default="resnet18,mobilenet_v2")
    parser.add_argument("--batch-sizes", type=str, default="1,32,64,128,256")
    parser.add_argument("--resolutions", type=str, default="32,64,128")
    parser.add_argument("--backends", type=str, default="cpu,cuda,2gpu_ddp")
    parser.add_argument("--dtypes", type=str, default="float32,bfloat16,float16")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args()

    run_profile = args.profile or args.all
    run_matrix = args.matrix or args.all
    if not run_profile and not run_matrix:
        parser.error("Specify at least one of --profile, --matrix, or --all.")

    models = [x.strip() for x in args.models.split(",") if x.strip()]
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    resolutions = [int(x.strip()) for x in args.resolutions.split(",") if x.strip()]
    backends = [x.strip() for x in args.backends.split(",") if x.strip()]
    dtypes = [x.strip() for x in args.dtypes.split(",") if x.strip()]
    profile_dtypes = [x.strip() for x in args.profile_dtypes.split(",") if x.strip()]

    need_two_gpus = run_matrix and "2gpu_ddp" in backends
    gpus = (
        args.gpus
        if args.gpus
        else pick_free_gpus(2 if need_two_gpus else 1, strict=False)
    )
    gpu_list = [g.strip() for g in gpus.split(",") if g.strip()]
    if need_two_gpus and len(gpu_list) < 2:
        raise ValueError(
            f"2gpu_ddp backend requires 2 GPU indices in --gpus, got '{gpus}'"
        )
    gpu0 = gpu_list[0] if gpu_list else "0"

    args.cpu_bin = resolve_cpu_bin(args.cpu_bin, args.cuda_bin, repo_root)

    args.profile_bin = args.profile_bin.resolve()
    args.cuda_bin = args.cuda_bin.resolve()
    args.cpu_bin = args.cpu_bin.resolve()
    args.infini_run_bin = args.infini_run_bin.resolve()
    args.dataset = args.dataset.resolve()

    work_dir = Path(tempfile.mkdtemp(prefix="infinitrain_profile_ops_"))
    profile_summaries: list[ProfileSummary] = []
    matrix_entries: list[MatrixEntry] = []
    md_sections: list[str] = []

    try:
        if run_profile:
            if not args.profile_bin.exists():
                raise FileNotFoundError(
                    f"Missing PROFILE_MODE binary: {args.profile_bin}"
                )
            if not args.dataset.exists():
                raise FileNotFoundError(
                    f"Missing CIFAR-10 dataset directory: {args.dataset}"
                )
            print("=== Operator-Level Profiling (PROFILE_MODE=ON) ===")
            print(f"Binary: {args.profile_bin} | GPU: {gpu0}")
            for dt in profile_dtypes:
                for model in models:
                    print(
                        f"Profiling {model} (dtype={dt}, bs={args.profile_batch_size}, "
                        f"warmup={args.profile_warmup}, steps={args.profile_steps})..."
                    )
                    summary = run_profile_case(
                        profile_bin=args.profile_bin,
                        dataset_dir=args.dataset,
                        model=model,
                        dtype=dt,
                        batch_size=args.profile_batch_size,
                        warmup_steps=args.profile_warmup,
                        measure_steps=args.profile_steps,
                        gpu=gpu0,
                        work_dir=work_dir,
                    )
                    profile_summaries.append(summary)
                    top_fam = ", ".join(
                        f"{f.family}={f.device_pct:.1f}%" for f in summary.families[:5]
                    )
                    print(
                        f"  -> {summary.total_calls} kernel calls, "
                        f"{summary.total_device_us / 1e3:.2f} ms dev, "
                        f"peak={summary.peak_mem_mb} MB | {top_fam}"
                    )
            profile_md = format_profile_markdown(profile_summaries)
            md_sections.append(profile_md)
            print()
            print(profile_md)

        if run_matrix:
            total_cells = (
                len(models)
                * len(backends)
                * len(dtypes)
                * len(resolutions)
                * len(batch_sizes)
            )
            print(f"=== Compatibility Matrix ({total_cells} configurations) ===")
            print(
                f"Models={models} | Backends={backends} | Dtypes={dtypes} | "
                f"Res={resolutions} | BS={batch_sizes} | GPUs={gpus} | "
                f"OMP={args.omp_threads} | CPU_WORKERS={args.cpu_workers}",
                flush=True,
            )
            t_matrix_start = time.perf_counter()
            cpu_specs: list[tuple[int, str, str, str, int, int]] = []
            gpu_specs: list[tuple[int, str, str, str, int, int]] = []
            order_idx = 0
            for model in models:
                for backend in backends:
                    for dtype in dtypes:
                        for res in resolutions:
                            for bs in batch_sizes:
                                spec = (order_idx, model, backend, dtype, res, bs)
                                order_idx += 1
                                if backend == "cpu":
                                    cpu_specs.append(spec)
                                else:
                                    gpu_specs.append(spec)

            # Schedule heaviest CPU cells first (largest res^2 * bs) to avoid
            # tail-latency stragglers when running with --cpu-workers > 1.
            cpu_specs.sort(key=lambda s: (s[4] * s[4] * s[5]), reverse=True)

            results_by_order: dict[int, MatrixEntry] = {}
            completed = 0

            def log_entry(entry: MatrixEntry) -> None:
                nonlocal completed
                completed += 1
                loss_desc = (
                    f"{entry.final_loss:.4f}" if entry.final_loss is not None else "N/A"
                )
                print(
                    f"[{completed:3d}/{total_cells}] [{entry.status}] "
                    f"{entry.model:<12} | {entry.backend:<8} | {entry.dtype:<8} | "
                    f"{entry.resolution:3d}x{entry.resolution:<3d} | "
                    f"bs={entry.batch_size:<3d} | step={entry.step_ms:7.2f}ms | "
                    f"loss={loss_desc} | "
                    f"mem={entry.peak_used_mb}/{entry.peak_reserved_mb}MB"
                    + (f" | err={entry.error}" if entry.error else ""),
                    flush=True,
                )

            def exec_spec(
                spec: tuple[int, str, str, str, int, int],
            ) -> tuple[int, MatrixEntry]:
                ord_i, model, backend, dtype, res, bs = spec
                entry = run_matrix_cell(
                    cpu_bin=args.cpu_bin,
                    cuda_bin=args.cuda_bin,
                    infini_run_bin=args.infini_run_bin,
                    model=model,
                    backend=backend,
                    dtype=dtype,
                    resolution=res,
                    batch_size=bs,
                    gpus=gpus,
                    omp_threads=args.omp_threads,
                    work_dir=work_dir,
                )
                return ord_i, entry

            # Run GPU/DDP cells before launching CPU workers so host CPU
            # saturation does not skew GPU matrix step timings.
            for spec in gpu_specs:
                ord_i, entry = exec_spec(spec)
                results_by_order[ord_i] = entry
                log_entry(entry)

            cpu_workers = max(1, args.cpu_workers)
            if cpu_specs:
                with ThreadPoolExecutor(max_workers=cpu_workers) as cpu_pool:
                    cpu_futures = [cpu_pool.submit(exec_spec, s) for s in cpu_specs]
                    for fut in as_completed(cpu_futures):
                        ord_i, entry = fut.result()
                        results_by_order[ord_i] = entry
                        log_entry(entry)

            matrix_entries = [results_by_order[i] for i in range(total_cells)]
            elapsed_total = time.perf_counter() - t_matrix_start
            passed = sum(1 for e in matrix_entries if e.status == "PASS")
            print(
                f"\nMatrix completed in {elapsed_total:.1f}s: {passed}/{total_cells} PASS",
                flush=True,
            )
            matrix_md = format_matrix_markdown(
                matrix_entries, models, backends, dtypes, resolutions, batch_sizes
            )
            md_sections.append(matrix_md)
            print()
            print(matrix_md)

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "profile": [asdict(s) for s in profile_summaries],
                "matrix": [asdict(e) for e in matrix_entries],
            }
            args.json_out.write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
            print(f"Saved JSON report to {args.json_out}")

        if args.md_out is not None:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text("\n".join(md_sections) + "\n", encoding="utf-8")
            print(f"Saved Markdown report to {args.md_out}")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    failed = [e for e in matrix_entries if e.status != "PASS"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
