"""Compare synchronized CPU training steps on identical resident FP32 batches."""

import argparse
import csv
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ARCHES = ("resnet18", "mobilenetv2")


def torch_bench(args):
    import torch
    from torch.nn.functional import cross_entropy

    from verify_resnet18_step import CifarMobileNetV2, CifarResNet18

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    batch = args.worker_batch
    model = CifarResNet18() if args.worker_arch == "resnet18" else CifarMobileNetV2()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim == 1:
                param.fill_(0 if name.endswith(".bias") else 1)
            else:
                values = (torch.arange(param.numel()) % 29 - 14) / 512
                param.copy_(values.reshape(param.shape))
    x = ((torch.arange(batch * 3 * 32 * 32) % 251 - 125) / 128).reshape(
        batch, 3, 32, 32
    )
    y = torch.arange(batch) % 10
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, foreach=False)
    print(f"torch_version={torch.__version__}", flush=True)
    for i in range(args.warmup + args.steps):
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        elapsed = perf_counter() - start
        if not math.isfinite(loss.item()):
            raise ValueError("non-finite loss")
        if i >= args.warmup:
            print(f"step_seconds={elapsed:.9g}", flush=True)


def run_case(cmd, log_path, steps, env):
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"{cmd!r}\n")
        log.flush()
        proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        return [], f"exit_{proc.returncode}"
    times = [
        float(v)
        for v in re.findall(r"^step_seconds=(\S+)$", log_path.read_text(), re.MULTILINE)
    ]
    if len(times) != steps or any(not math.isfinite(t) or t <= 0 for t in times):
        return [], "invalid_timings"
    return times, "ok"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batches", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--worker-arch", choices=ARCHES, help=argparse.SUPPRESS)
    parser.add_argument("--worker-batch", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.threads, args.warmup, args.steps) < 1 or min(args.batches) < 2:
        parser.error(
            "threads, warmup, and steps must be positive; batches must be >= 2"
        )
    if args.worker_arch:
        torch_bench(args)
        return
    args.output_dir.mkdir()
    env = {
        **os.environ,
        "OMP_NUM_THREADS": str(args.threads),
        "MKL_NUM_THREADS": str(args.threads),
        "OPENBLAS_NUM_THREADS": str(args.threads),
        "OMP_DYNAMIC": "FALSE",
        "MKL_DYNAMIC": "FALSE",
    }
    columns = (
        "arch",
        "batch",
        "backend",
        "threads",
        "warmup",
        "steps",
        "train_step_median_ms",
        "images_per_second",
        "status",
    )
    with (args.output_dir / "summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as report:
        writer = csv.writer(report)
        writer.writerow(columns)
        for arch in ARCHES:
            for batch in args.batches:
                infini = [
                    str(args.executable.resolve()),
                    f"--arch={arch}",
                    f"--batch_size={batch}",
                    f"--warmup={args.warmup}",
                    f"--steps={args.steps}",
                ]
                torch = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    str(args.executable),
                    str(args.output_dir),
                    f"--worker-arch={arch}",
                    f"--worker-batch={batch}",
                    f"--threads={args.threads}",
                    f"--warmup={args.warmup}",
                    f"--steps={args.steps}",
                ]
                for backend, cmd in (("infinitrain", infini), ("pytorch", torch)):
                    log = args.output_dir / f"{arch}-{batch}-{backend}.log"
                    times, status = run_case(cmd, log, args.steps, env)
                    median = f"{1000 * statistics.median(times):.3f}" if times else ""
                    throughput = (
                        f"{batch * len(times) / sum(times):.3f}" if times else ""
                    )
                    writer.writerow(
                        (
                            arch,
                            batch,
                            backend,
                            args.threads,
                            args.warmup,
                            args.steps,
                            median,
                            throughput,
                            status,
                        )
                    )
                    report.flush()
                    print(arch, batch, backend, median, throughput, status, flush=True)


if __name__ == "__main__":
    main()
