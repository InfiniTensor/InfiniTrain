"""Reproduce a native CIFAR-10 parity failure with the stock checkers.

Run from the repo root. A mismatch returns 1 after completing all requested
cases. Tool errors and stale or incompatible artifacts are fatal.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def settings(device, model):
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", NVIDIA_TF32_OVERRIDE="0")
    if device == "cpu":
        switches = {"BATCHNORM_FUSED": 1, "CONV2D_EIGEN": 1}
    else:
        resnet = model == "resnet18"
        switches = {
            "CONV2D_CUDNN": 0,
            "BATCHNORM_CUDNN": 0,
            "CONV2D_GEMM": 1,
            "CONV2D_BATCH_WGRAD": 1,
            "CONV2D_DIRECT_WGRAD_PACK": 1,
            "BATCHNORM_FUSED": 1,
            "BATCHNORM_CHANNEL_MEAN": 1,
            "CONV2D_COLUMNS3X3": 1,
            "CONV2D_WORKSPACE_MIB": 72 if resnet else 64,
            "MERGE_GEMM": 1,
            "DEPTHWISE_REDUCE": 1,
            "WINOGRAD": int(resnet),
        }
    env.update(
        {f"INFINI_TRAIN_{device.upper()}_{k}": str(v) for k, v in switches.items()}
    )
    return env


def run_case(args, model, batch, repeat):
    device = args.device
    home = args.out / f"{model}-b{batch}-r{repeat}"
    home.mkdir(parents=True)
    env = settings(device, model)
    native = [
        str(args.binary),
        f"--device={device}",
        f"--model={model}",
        f"--dataset={args.dataset}",
        f"--batch_size={batch}",
        "--lr=0.01",
        "--seed=42",
    ]
    if device == "cuda":
        native.append(f"--cuda_pool_mib={4096 if model == 'mobilenet_v2' else 2048}")
    meta = {
        "settings": {
            k: v
            for k, v in env.items()
            if k.startswith(
                ("INFINI_TRAIN_", "OMP_", "MKL_", "NVIDIA_TF32", "CUDA_VISIBLE_DEVICES")
            )
        },
        "binary_sha256": file_hash(args.binary),
        "commands": [],
    }

    def execute(command, log, report=None):
        with (home / log).open("w") as f:
            proc = subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT)
        meta["commands"].append([command, proc.returncode])
        if report is None:
            proc.check_returncode()
            return
        if proc.returncode not in (0, 1) or not report.is_file():
            raise RuntimeError(f"Checker failed. See {home/log}")
        record = json.loads(report.read_text())
        if proc.returncode != int(not record["passed"]):
            raise RuntimeError("Checker exit status disagrees with JSON")
        return record

    single, trace = home / "single", home / "trace"
    execute(native + ["--steps=1", f"--parity_dir={single}"], "native.log")
    here = Path(__file__).parent
    result = execute(
        [
            sys.executable,
            str(here / "torch_parity.py"),
            str(single),
            f"--model={model}",
            f"--infinitrain-device={device}",
            f"--reference-device={device}",
            "--lr=0.01",
        ],
        "parity.log",
        single / "parity-report.json",
    )
    execute(
        native
        + [
            f"--benchmark_dir={trace}",
            "--benchmark_warmup=0",
            "--benchmark_steps=5",
            "--benchmark_repeats=1",
            "--benchmark_loss_trace",
            "--momentum=0.9",
            "--weight_decay=0.0005",
        ],
        "train.log",
    )
    check = execute(
        [
            sys.executable,
            str(here / "benchmark_torch.py"),
            str(trace),
            f"--model={model}",
            f"--device={device}",
            "--warmup=0",
            "--steps=5",
            "--repeats=1",
            "--check-loss",
        ],
        "loss.log",
        trace / "loss-parity.json",
    )
    meta["hashes"] = {
        str(path.relative_to(home)): file_hash(path) for path in home.glob("*/*.bin")
    }
    for name in ("before.bin", "batch.bin"):
        if meta["hashes"][f"single/{name}"] != meta["hashes"][f"trace/{name}"]:
            raise ValueError(
                f"Single and multi-step initial data differ in {home}/{name}"
            )
    steps = check["steps"]
    if [s["step"] for s in steps] != list(range(1, 6)):
        raise ValueError("Incomplete loss trace")

    def signs(key):
        return [(a[key] < b[key]) - (a[key] > b[key]) for a, b in zip(steps, steps[1:])]

    meta["direction_match"] = signs("infinitrain_loss") == signs("pytorch_loss")
    meta["passed"] = result["passed"] and check["passed"] and meta["direction_match"]
    (home / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        home,
        [k for k, v in result["groups"].items() if not v["passed"]],
        "max_loss_delta",
        check["max_relative"],
        "trend",
        meta["direction_match"],
        flush=True,
    )
    return meta["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--model", choices=("mobilenet_v2", "resnet18"), default="mobilenet_v2"
    )
    parser.add_argument("--batch", type=int, choices=(1, 8, 128), default=1)
    parser.add_argument(
        "--matrix",
        action="store_true",
        help="All six cases plus two additional MobileNetV2 batch-8 trials",
    )
    parser.add_argument("--binary", type=Path)
    parser.add_argument(
        "--dataset", type=Path, default=Path("data/cifar-10-batches-bin")
    )
    args = parser.parse_args()
    if not args.binary:
        args.binary = Path(f"build-baseline-{args.device}-gcc13/cifar10_resnet18")
    cases = [(args.model, args.batch, 1)]
    if args.matrix:
        cases = [
            (model, batch, rep)
            for batch in (1, 8, 128)
            for model in ("mobilenet_v2", "resnet18")
            for rep in range(1, 4 if (batch == 8 and model == "mobilenet_v2") else 2)
        ]
    passed = True
    for case in cases:
        passed &= run_case(args, *case)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
