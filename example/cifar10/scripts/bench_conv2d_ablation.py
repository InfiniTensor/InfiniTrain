"""Conv2d CUDA ablation benchmark: Naive Direct CUDA vs InfiniTrain Optimized vs PyTorch cuDNN.

Runs the standalone `cifar10_conv_bench` binary across ResNet-18 3x3,
MobileNetV2 3x3 Depthwise, and MobileNetV2 1x1 Pointwise shapes, verifies
numerical equivalence (rel_L2 <= 1e-5) between Naive Direct and InfiniTrain
Optimized CUDA kernels, and optionally benchmarks the identical shapes in
PyTorch cuDNN (allow_tf32=False) with CUDA events.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import pick_free_gpus, run_subprocess


def _time_cuda_fn(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    stop.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(stop)) / float(iters)


def bench_pytorch_shapes(
    shapes: list[dict],
    *,
    warmup: int,
    iters: int,
    allow_tf32: bool,
    cudnn_benchmark: bool,
) -> dict[str, dict[str, float]]:
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.benchmark = cudnn_benchmark
    device = torch.device("cuda:0")

    out: dict[str, dict[str, float]] = {}
    for s in shapes:
        bs = int(s["batch_size"])
        c_in = int(s["c_in"])
        c_out = int(s["c_out"])
        h_in = int(s["h_in"])
        w_in = int(s["w_in"])
        h_out = int(s["h_out"])
        w_out = int(s["w_out"])
        k = int(s["k"])
        stride = int(s["stride"])
        pad = int(s["pad"])
        groups = int(s["groups"])

        x = torch.randn((bs, c_in, h_in, w_in), device=device, dtype=torch.float32)
        w = torch.randn(
            (c_out, c_in // groups, k, k), device=device, dtype=torch.float32
        )
        dy = torch.randn((bs, c_out, h_out, w_out), device=device, dtype=torch.float32)

        fwd_ms = _time_cuda_fn(
            lambda: F.conv2d(x, w, None, stride=stride, padding=pad, groups=groups),
            warmup,
            iters,
        )
        bwd_x_ms = _time_cuda_fn(
            lambda: torch.nn.grad.conv2d_input(
                x.shape, w, dy, stride=stride, padding=pad, groups=groups
            ),
            warmup,
            iters,
        )
        bwd_w_ms = _time_cuda_fn(
            lambda: torch.nn.grad.conv2d_weight(
                x, w.shape, dy, stride=stride, padding=pad, groups=groups
            ),
            warmup,
            iters,
        )
        out[s["name"]] = {
            "pt_fwd_ms": fwd_ms,
            "pt_bwd_x_ms": bwd_x_ms,
            "pt_bwd_w_ms": bwd_w_ms,
        }
    return out


def format_ablation_table(
    results: list[dict],
    pt_by_name: dict[str, dict[str, float]] | None,
) -> str:
    has_pt = pt_by_name is not None
    if has_pt:
        header = (
            f"{'Shape':<31} | {'Naive(ms)':>9} | {'Opt(ms)':>8} | {'Opt/Nve':>7} | "
            f"{'PT(ms)':>8} | {'PT/Opt':>6} | {'Fwd/dX/dW Spd':>19} | {'MaxRelL2':>8}"
        )
    else:
        header = (
            f"{'Shape':<31} | {'Naive(ms)':>9} | {'Opt(ms)':>8} | {'Opt/Nve':>7} | "
            f"{'Fwd/dX/dW Spd':>19} | {'MaxRelL2':>8}"
        )
    sep = "-" * len(header)
    lines = [header, sep]

    cat_totals: dict[str, list[float]] = {}
    grand_naive = 0.0
    grand_opt = 0.0
    grand_pt = 0.0

    for r in results:
        naive_tot = r["naive_fwd_ms"] + r["naive_bwd_x_ms"] + r["naive_bwd_w_ms"]
        opt_tot = r["opt_fwd_ms"] + r["opt_bwd_x_ms"] + r["opt_bwd_w_ms"]
        spd = naive_tot / max(opt_tot, 1e-12)
        f_spd = r["naive_fwd_ms"] / max(r["opt_fwd_ms"], 1e-12)
        x_spd = r["naive_bwd_x_ms"] / max(r["opt_bwd_x_ms"], 1e-12)
        w_spd = r["naive_bwd_w_ms"] / max(r["opt_bwd_w_ms"], 1e-12)
        spd_str = f"{f_spd:5.1f}/{x_spd:5.1f}/{w_spd:5.1f}x"
        max_err = max(r["rel_l2_fwd"], r["rel_l2_bwd_x"], r["rel_l2_bwd_w"])

        cat = r["category"]
        if cat not in cat_totals:
            cat_totals[cat] = [0.0, 0.0, 0.0]
        cat_totals[cat][0] += naive_tot
        cat_totals[cat][1] += opt_tot
        grand_naive += naive_tot
        grand_opt += opt_tot

        if has_pt:
            pt = pt_by_name[r["name"]]
            pt_tot = pt["pt_fwd_ms"] + pt["pt_bwd_x_ms"] + pt["pt_bwd_w_ms"]
            cat_totals[cat][2] += pt_tot
            grand_pt += pt_tot
            pt_ratio = 100.0 * pt_tot / max(opt_tot, 1e-12)
            lines.append(
                f"{r['name']:<31} | {naive_tot:9.3f} | {opt_tot:8.3f} | {spd:6.1f}x | "
                f"{pt_tot:8.3f} | {pt_ratio:5.1f}% | {spd_str:>19} | {max_err:8.2e}"
            )
        else:
            lines.append(
                f"{r['name']:<31} | {naive_tot:9.3f} | {opt_tot:8.3f} | {spd:6.1f}x | "
                f"{spd_str:>19} | {max_err:8.2e}"
            )

    lines.append(sep)
    for cat, (n_ms, o_ms, p_ms) in cat_totals.items():
        spd = n_ms / max(o_ms, 1e-12)
        if has_pt:
            pt_ratio = 100.0 * p_ms / max(o_ms, 1e-12)
            lines.append(
                f"{'SUBTOTAL ' + cat:<31} | {n_ms:9.3f} | {o_ms:8.3f} | {spd:6.1f}x | "
                f"{p_ms:8.3f} | {pt_ratio:5.1f}% |"
            )
        else:
            lines.append(
                f"{'SUBTOTAL ' + cat:<31} | {n_ms:9.3f} | {o_ms:8.3f} | {spd:6.1f}x |"
            )

    lines.append(sep)
    grand_spd = grand_naive / max(grand_opt, 1e-12)
    if has_pt:
        grand_pt_ratio = 100.0 * grand_pt / max(grand_opt, 1e-12)
        lines.append(
            f"{'TOTAL (all shapes)':<31} | {grand_naive:9.3f} | {grand_opt:8.3f} | "
            f"{grand_spd:6.1f}x | {grand_pt:8.3f} | {grand_pt_ratio:5.1f}% |"
        )
    else:
        lines.append(
            f"{'TOTAL (all shapes)':<31} | {grand_naive:9.3f} | {grand_opt:8.3f} | "
            f"{grand_spd:6.1f}x |"
        )
    return "\n".join(lines)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Naive Direct CUDA vs InfiniTrain Optimized vs PyTorch cuDNN Conv2d ablation."
    )
    parser.add_argument(
        "--bench-bin",
        type=Path,
        default=repo_root / "build" / "cuda" / "cifar10_conv_bench",
        help="Path to cifar10_conv_bench binary",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--verify-tol", type=float, default=1e-5)
    parser.add_argument(
        "--gpu",
        type=str,
        default="",
        help="Single CUDA GPU index (auto-selected if empty)",
    )
    parser.add_argument(
        "--skip-pytorch",
        action="store_true",
        help="Skip PyTorch cuDNN comparison",
    )
    parser.add_argument(
        "--tf32",
        choices=["off", "on"],
        default="off",
        help="PyTorch TF32 setting (default: off to match InfiniTrain FP32)",
    )
    parser.add_argument(
        "--cudnn-benchmark",
        action="store_true",
        help="Enable torch.backends.cudnn.benchmark for PyTorch",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path to save merged JSON results",
    )
    args = parser.parse_args()
    args.bench_bin = args.bench_bin.resolve()

    if not args.bench_bin.exists():
        raise FileNotFoundError(
            f"Missing cifar10_conv_bench binary: {args.bench_bin}. "
            "Build build/cuda with -DUSE_CUDA=ON first."
        )

    gpu = args.gpu.strip() if args.gpu.strip() else pick_free_gpus(1, strict=False)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu

    with tempfile.TemporaryDirectory(prefix="infinitrain_conv_ablation_") as tmpdir:
        raw_json = Path(tmpdir) / "cpp_bench.json"
        cmd = [
            str(args.bench_bin),
            f"--batch_size={args.batch_size}",
            f"--warmup={args.warmup}",
            f"--iters={args.iters}",
            f"--verify_tol={args.verify_tol}",
            f"--json_out={raw_json}",
        ]
        run_subprocess(cmd, env_overrides={"CUDA_VISIBLE_DEVICES": gpu}, timeout_s=600)
        payload = json.loads(raw_json.read_text(encoding="utf-8"))

    results = payload["results"]
    pt_by_name: dict[str, dict[str, float]] | None = None
    if not args.skip_pytorch and torch.cuda.is_available():
        pt_by_name = bench_pytorch_shapes(
            results,
            warmup=args.warmup,
            iters=args.iters,
            allow_tf32=(args.tf32 == "on"),
            cudnn_benchmark=args.cudnn_benchmark,
        )
        for r in results:
            r.update(pt_by_name[r["name"]])

    print(
        f"=== CUDA Conv2d Ablation (GPU {gpu}: {payload['gpu_name']} | "
        f"bs={args.batch_size} | warmup={args.warmup} | iters={args.iters} | "
        f"PT TF32={args.tf32}) ==="
    )
    print(format_ablation_table(results, pt_by_name))

    if args.json_out is not None:
        payload["gpu_index"] = gpu
        payload["pytorch_compared"] = pt_by_name is not None
        payload["pytorch_allow_tf32"] = args.tf32 == "on"
        payload["pytorch_cudnn_benchmark"] = args.cudnn_benchmark
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved merged JSON to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
