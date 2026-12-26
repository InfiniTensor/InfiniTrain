"""Compare CUDA training steps across precisions with identical CIFAR input and weights."""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

import torch

import state_dict
from torch_reference import MODELS, batch, records


def digest(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def sample_process(command, env, interval_ms):
    """Measure both runtimes with the same driver-level sampler on Linux."""
    monitor = [
        "stdbuf",
        "-oL",
        "nvidia-smi",
        "--query-compute-apps=pid,used_gpu_memory",
        "--format=csv,noheader,nounits",
        f"--loop-ms={interval_ms}",
    ]
    with tempfile.TemporaryFile(mode="w+") as samples:
        with subprocess.Popen(monitor, stdout=samples, env=env) as watcher:
            try:
                with subprocess.Popen(
                    command, env=env, stdout=subprocess.PIPE, text=True
                ) as proc:
                    output, _ = proc.communicate()
                    if proc.returncode:
                        raise subprocess.CalledProcessError(
                            proc.returncode, command, output
                        )
            finally:
                watcher.terminate()
        samples.seek(0)
        values = []
        for row in csv.reader(samples, skipinitialspace=True):
            if len(row) == 2 and row[0] == str(proc.pid) and row[1].isdigit():
                values.append(int(row[1]))
        if not values:
            raise RuntimeError(
                "No driver memory samples. Check nvidia-smi and PID namespace."
            )
    return output, dict(samples=len(values), peak_mib=max(values))


def run(command, env, model, precision, size, steps, interval_ms):
    if interval_ms:
        output, driver = sample_process(command, env, interval_ms)
    else:
        output = subprocess.check_output(command, env=env, text=True)
        driver = None
    events = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    (result,) = [item for item in events if item.get("event") == "benchmark"]
    expected = (model, precision, size, steps, 1)
    actual = tuple(result[key] for key in ("model", "amp", "batch", "steps", "world"))
    if expected != actual:
        raise RuntimeError(f"unexpected benchmark output {result}")
    if not (0 < result["images_s"] < math.inf) or not math.isfinite(
        result.get("last_loss", 0)
    ):
        raise RuntimeError(f"invalid benchmark result {result}")
    if driver:
        result["driver_memory"] = driver
    return result


def measure(args, env, model, precision, size, weights, inputs):
    common = [
        "--device=cuda",
        f"--model={model}",
        f"--batch={size}",
        f"--amp={precision}",
        f"--steps={args.steps}",
        f"--seed={args.seed}",
        f"--weights={weights}",
        f"--input={inputs}",
    ]
    warm = f"--warmup={args.warmup}"
    reference = [
        sys.executable,
        Path(__file__).with_name("torch_reference.py"),
        "benchmark",
        *common,
    ]
    commands = {}
    if args.baseline:
        commands["baseline"] = [
            args.baseline,
            "--mode=benchmark",
            "--cuda_graph=true",
            warm,
            *common,
        ]
    commands["native"] = [
        args.binary,
        "--mode=benchmark",
        "--cuda_graph=true",
        warm,
        *common,
    ]
    # Both graph implementations warm up eagerly, capture once and replay one
    # unmeasured step. Match the number of steps in the eager comparison.
    if "eager" in args.reference:
        commands["eager"] = [*reference, f"--warmup={args.warmup+1}"]
    if "graph" in args.reference:
        commands["graph"] = [*reference, warm, "--cuda-graph"]
    trials = []
    for i in range(args.repeat):
        order = list(commands)
        if i % 2:
            order.reverse()
        trial = {}
        for key in order:
            trial[key] = run(
                commands[key],
                env,
                model,
                precision,
                size,
                args.steps,
                args.sample_memory_ms,
            )
            print(
                model,
                precision,
                size,
                i + 1,
                key,
                round(trial[key]["images_s"], 1),
                flush=True,
            )
        trials.append(trial)
    rates = {k: median(t[k]["images_s"] for t in trials) for k in commands}
    peak = {k: max(t[k]["rank0_peak_device_mib"] for t in trials) for k in commands}
    summary = dict(
        model=model,
        amp=precision,
        batch=size,
        median_images_s=rates,
        peak_mib=peak,
        speedup={k: rates["native"] / v for k, v in rates.items() if k != "native"},
        trials=trials,
    )
    if args.sample_memory_ms:
        summary["driver_peak_mib"] = {
            k: max(t[k]["driver_memory"]["peak_mib"] for t in trials) for k in commands
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/cifar-10-batches-bin"))
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    precisions = ("fp32", "bf16", "fp16")
    parser.add_argument(
        "--precisions", choices=precisions, nargs="+", default=precisions
    )
    parser.add_argument("--batches", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument(
        "--reference", choices=("eager", "graph"), nargs="*", default=["eager", "graph"]
    )
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--sample-memory-ms",
        type=int,
        default=0,
        help="optionally sample GPU process memory with nvidia-smi on Linux (0 disables)",
    )
    args = parser.parse_args()
    if args.sample_memory_ms < 0 or (
        args.sample_memory_ms
        and not all(shutil.which(cmd) for cmd in ("nvidia-smi", "stdbuf"))
    ):
        parser.error("memory sampling needs a positive interval, nvidia-smi and stdbuf")
    if (
        min(args.repeat, args.steps, args.warmup, *args.batches) < 1
        or max(args.batches) > 50000
    ):
        parser.error("select positive repeat, warmup, steps, and batches up to 50000")
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NVIDIA_TF32_OVERRIDE="0",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    for name in (
        "TORCH_CUDNN_V8_API_DISABLED",
        "DISABLE_ADDMM_CUDA_LT",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "RANK",
    ):
        env.pop(name, None)
    root = Path(__file__).resolve().parents[1] / "weights"
    root.mkdir(exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        device=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        tf32=False,
        timing="resident CIFAR-10, forward + CE + backward + SGD, no loading/augmentation",
        peak="max per run in MiB (native pool vs. PyTorch live allocator)",
        driver_sample_ms=args.sample_memory_ms,
        driver_measurement=(
            "nvidia-smi high sample for the child PID including initialization, autotuning and capture"
            if args.sample_memory_ms
            else None
        ),
        reference="PyTorch eager NCHW with dynamic FP16 scaler. PyTorch graph uses fused SGD, channels-last AMP and fixed FP16 loss scale 128.",
        warmup=args.warmup,
        untimed_replays=1,
        steps=args.steps,
        repeat=args.repeat,
        seed=args.seed,
        sha256={"native": digest(args.binary)},
        results=[],
    )
    if args.baseline:
        report["sha256"]["baseline"] = digest(args.baseline)
    rows = records(args.data, True, max(args.batches))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for size in args.batches:
            x, y = batch(rows, list(range(size)), False, args.seed, 0)
            inputs = Path(tmp) / f"input-{size}.bin"
            state_dict.write(inputs, dict(x=x, y=y))
            report["sha256"][inputs.name] = digest(inputs)
        for model in args.models:
            weights = Path(tmp) / f"{model}.bin"
            subprocess.run(
                [
                    args.binary,
                    "--mode=init",
                    "--device=cuda",
                    f"--seed={args.seed}",
                    f"--model={model}",
                    f"--output={weights}",
                ],
                env=env,
                check=True,
            )
            report["sha256"][weights.name] = digest(weights)
            for size in args.batches:
                for precision in args.precisions:
                    row = measure(
                        args,
                        env,
                        model,
                        precision,
                        size,
                        weights,
                        Path(tmp) / f"input-{size}.bin",
                    )
                    report["results"].append(row)
                    temporary = args.output.with_suffix(".tmp")
                    temporary.write_text(
                        json.dumps(report, indent=2, allow_nan=False) + "\n"
                    )
                    temporary.replace(args.output)


if __name__ == "__main__":
    main()
