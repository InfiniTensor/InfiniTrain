"""Reproduce or summarize the four-thread CIFAR-10 CPU throughput matrix."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

MODELS = ("resnet18", "mobilenetv2")
BATCHES = (32, 64, 128, 256)
THREADS = 4
SEED = 2026
WARMUP = 2
MEASURE = 5


def run(exe, out):
    """Run the two executables serially. No CIFAR-10 dataset is needed."""
    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(THREADS),
        MKL_NUM_THREADS=str(THREADS),
        OPENBLAS_NUM_THREADS="1",
    )
    out.mkdir(parents=True, exist_ok=False)
    for batch in BATCHES:
        for model in MODELS:
            with (out / f"{model}_{batch}.log").open("w") as f:
                subprocess.run(
                    [
                        str(exe.resolve()),
                        "--mode=benchmark",
                        "--device=cpu",
                        f"--model={model}",
                        f"--bench_batch_sizes={batch}",
                        f"--seed={SEED}",
                        f"--warmup_iters={WARMUP}",
                        f"--bench_iters={MEASURE}",
                    ],
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
    with (out / "torch.log").open("w") as f:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("benchmark_pytorch_cifar10.py")),
                "--benchmark-only",
                "--device",
                "cpu",
                "--cpu-threads",
                str(THREADS),
                "--seed",
                str(SEED),
                "--batch-sweep",
                *map(str, BATCHES),
                "--warmup-steps",
                str(WARMUP),
                "--measure-steps",
                str(MEASURE),
                "--json-out",
                str(out / "torch.json"),
            ],
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )


def summarize(out):
    report = json.loads((out / "torch.json").read_text(encoding="utf-8"))
    expected = {
        "seed": SEED,
        "warmup_steps": WARMUP,
        "measure_steps": MEASURE,
        "cpu_num_threads": THREADS,
        "allow_tf32": False,
    }
    for key, value in expected.items():
        if report["provenance"].get(key) != value:
            raise ValueError(f"Unexpected PyTorch setting: {key}")
    seen = set()
    for row in report["benchmarks"]:
        model = row["model"]
        batch = row["batch_size"]
        if (
            model not in MODELS
            or batch not in BATCHES
            or row["device"] != "cpu"
            or (model, batch) in seen
        ):
            raise ValueError(f"Invalid CPU benchmark: {model} {batch}")
        seen.add((model, batch))
        log = (out / f"{model}_{batch}.log").read_text(encoding="utf-8-sig")
        lines = [line for line in log.splitlines() if "[BENCHMARK]" in line]
        if len(lines) != 1:
            raise ValueError(f"Expected exactly one native result for {model} {batch}")
        fields = dict(re.findall(r"(\w+)=([^ ]+)", lines[0].split("[BENCHMARK]")[1]))
        if (
            fields["model"] != model
            or int(fields["batch_size"]) != batch
            or fields["dtype"] != "float32"
            or fields["conv_backend"] != "auto"
            or fields["cudnn_available"] != "false"
            or float(fields["peak_gpu_mem_mb"]) != 0
        ):
            raise ValueError(f"Native settings mismatch: {model} {batch}")
        ms = float(fields["step_latency_ms"])
        rate = float(fields["throughput"])
        if (
            not all(
                math.isfinite(v) and v > 0
                for v in (ms, rate, row["images_per_sec"], row["mean_ms_per_step"])
            )
            or abs(rate - batch * 1000 / ms) > 0.051
            or row["peak_cuda_mem_mb"] != 0
            or abs(row["images_per_sec"] - batch * 1000 / row["mean_ms_per_step"])
            > 0.006
        ):
            raise ValueError(f"Invalid measured timing: {model} {batch}")
        row["native"] = {
            "mean_ms_per_step": ms,
            "images_per_sec": rate,
            "peak_gpu_mem_mb": 0.0,
            "backend": fields["conv_backend"],
        }
        row["throughput_ratio"] = rate / row["images_per_sec"]
    if len(seen) != len(MODELS) * len(BATCHES):
        raise ValueError("Incomplete CPU sweep")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exe", type=Path, help="Without this option, only parse existing logs."
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.exe:
        run(args.exe, args.out)
    result = summarize(args.out)
    print(json.dumps(result, indent=2, allow_nan=False))
