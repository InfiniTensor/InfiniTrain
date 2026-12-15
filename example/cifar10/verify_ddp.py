#!/usr/bin/env python3
"""Run and record CIFAR-10 single- and dual-GPU acceptance checks."""

import argparse
import hashlib
import json
import math
import re
import shlex
import statistics
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("example/cifar10/weights/ddp_verify")
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("resnet18", "mobilenetv2"),
        default=["resnet18", "mobilenetv2"],
    )
    parser.add_argument(
        "--tests",
        nargs="+",
        choices=("all", "sharding", "grad", "speedup", "checkpoint"),
        default=["all"],
    )
    parser.add_argument("--grad-tol", type=float, default=1e-5)
    parser.add_argument(
        "--grad-single-bs",
        type=int,
        default=8,
        help="Single-GPU gradient batch size; each DDP rank uses half (even, >= 2)",
    )
    parser.add_argument("--min-speedup", type=float, default=1.5)
    args = parser.parse_args()
    if args.grad_single_bs < 2 or args.grad_single_bs % 2:
        parser.error("--grad-single-bs must be even and >= 2")
    if not math.isfinite(args.grad_tol) or args.grad_tol < 0:
        parser.error("--grad-tol must be finite and nonnegative")
    if not math.isfinite(args.min_speedup) or args.min_speedup <= 0:
        parser.error("--min-speedup must be finite and positive")
    if "all" in args.tests and len(args.tests) != 1:
        parser.error("--tests all cannot be combined with other tests")
    if len(set(args.models)) != len(args.models) or len(set(args.tests)) != len(
        args.tests
    ):
        parser.error("duplicate models or tests are not supported")
    args.binary = args.binary.resolve()
    args.dataset = args.dataset.resolve()
    args.output_dir = args.output_dir.resolve()
    return args


class Verification:
    def __init__(self, args):
        self.args = args
        self.output = args.output_dir
        self.commands = []

    def run(self, name, model, flags):
        command = [
            str(self.args.binary),
            f"--dataset={self.args.dataset}",
            f"--model={model}",
            "--device=cuda",
            *flags,
        ]
        stdout_path = self.output / f"{name}.stdout.log"
        stderr_path = self.output / f"{name}.stderr.log"
        record = {
            "name": name,
            "command": command,
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
            "returncode": None,
        }
        self.commands.append(record)
        print("RUN", shlex.join(command), flush=True)
        with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
            "w", encoding="utf-8"
        ) as stderr:
            try:
                result = subprocess.run(
                    command, stdout=stdout, stderr=stderr, check=False
                )
            except OSError as error:
                record["error"] = str(error)
                raise RuntimeError(f"{name}: failed to start: {error}") from error
        record["returncode"] = result.returncode
        if result.returncode != 0:
            raise RuntimeError(
                f"{name}: exit code {result.returncode}; see {stderr_path}"
            )
        return stdout_path.read_text(encoding="utf-8", errors="replace")

    def sharding(self):
        directory = self.output / "sharding"
        self.run(
            "sharding",
            "resnet18",
            [
                "--nthread_per_process=2",
                "--bs=100",
                "--num_epoch=1",
                "--seed=42",
                "--augment=0",
                "--train_limit=50000",
                "--test_limit=512",
                f"--dump_sample_indices_dir={directory}",
            ],
        )
        ranks = [
            [
                int(line)
                for line in (directory / f"rank_{rank}_epoch_0.txt")
                .read_text()
                .splitlines()
            ]
            for rank in range(2)
        ]
        sets = [set(rank) for rank in ranks]
        result = {
            "counts": list(map(len, ranks)),
            "unique_counts": list(map(len, sets)),
            "intersection": len(sets[0] & sets[1]),
            "union": len(sets[0] | sets[1]),
        }
        if (
            result["counts"] != [25000, 25000]
            or result["unique_counts"] != [25000, 25000]
            or result["intersection"] != 0
            or sets[0] | sets[1] != set(range(50000))
        ):
            raise AssertionError(f"sharding failed: {result}")
        return result

    def grad(self, model):
        import numpy as np

        directory = self.output / f"grad_{model}"
        common = [
            "--num_epoch=1",
            "--max_steps=1",
            "--seed=42",
            "--augment=0",
            "--freeze_bn_stats=1",
            "--train_limit=64",
            "--test_limit=64",
        ]
        for name, threads, batch in (
            ("single", 1, self.args.grad_single_bs),
            ("ddp", 2, self.args.grad_single_bs // 2),
        ):
            self.run(
                f"grad_{model}_{name}",
                model,
                [
                    f"--nthread_per_process={threads}",
                    f"--bs={batch}",
                    *common,
                    f"--dump_first_step_grads_dir={directory / name}",
                ],
            )

        def read_manifest(name):
            data = json.loads(
                (directory / name / "manifest.json").read_text(encoding="utf-8")
            )["parameters"]
            mapping = {item["name"]: item for item in data}
            if len(mapping) != len(data) or not mapping:
                raise AssertionError(f"{name}: duplicate or empty gradient manifest")
            return mapping

        single, ddp = read_manifest("single"), read_manifest("ddp")
        if single.keys() != ddp.keys():
            raise AssertionError("gradient parameter name sets differ")
        parameters = {}
        for name in sorted(single):
            left, right = single[name], ddp[name]
            if left["shape"] != right["shape"] or left["numel"] != right["numel"]:
                raise AssertionError(f"gradient shape or count mismatch: {name}")
            if math.prod(left["shape"]) != left["numel"]:
                raise AssertionError(f"invalid gradient shape: {name}")
            arrays = [
                np.fromfile(directory / side / item["file"], dtype=np.float32)
                for side, item in (("single", left), ("ddp", right))
            ]
            if any(
                array.size != left["numel"] or not np.isfinite(array).all()
                for array in arrays
            ):
                raise AssertionError(f"invalid gradient data: {name}")
            error = np.abs(arrays[0].astype(np.float64) - arrays[1].astype(np.float64))
            parameters[name] = {
                "shape": left["shape"],
                "max_abs_err": float(error.max(initial=0)),
                "mean_abs_err": float(error.mean()) if error.size else 0.0,
            }
        maximum = max(item["max_abs_err"] for item in parameters.values())
        result = {
            "single_bs": self.args.grad_single_bs,
            "ddp_local_bs": self.args.grad_single_bs // 2,
            "freeze_bn_stats": True,
            "protocol": "BN running statistics frozen for both runs",
            "global_max_abs_err": maximum,
            "tolerance": self.args.grad_tol,
            "parameters": parameters,
        }
        return result

    def speedup(self, model):
        common = [
            "--num_epoch=3",
            "--train_limit=8192",
            "--test_limit=512",
            "--seed=42",
        ]
        rates = {}
        for name, threads, batch in (
            ("single_bs128", 1, 128),
            ("single_bs256", 1, 256),
            ("ddp_bs128", 2, 128),
        ):
            log = self.run(
                f"speed_{model}_{name}",
                model,
                [f"--nthread_per_process={threads}", f"--bs={batch}", *common],
            )
            metrics = epoch_metrics(log)
            rates[name] = statistics.median(
                [metrics[epoch]["train_samples_per_second"] for epoch in (2, 3)]
            )
            if not math.isfinite(rates[name]) or rates[name] <= 0:
                raise AssertionError(f"invalid throughput for {name}")
        weak = rates["ddp_bs128"] / rates["single_bs128"]
        result = {
            "median_samples_per_second": rates,
            "speedup_weak": weak,
            "speedup_strong": rates["ddp_bs128"] / rates["single_bs256"],
            "needs_nsys_attribution": model == "resnet18"
            and weak < self.args.min_speedup,
        }
        if result["needs_nsys_attribution"]:
            command = [
                "nsys",
                "profile",
                "-o",
                str(self.output / f"nsys_{model}"),
                str(self.args.binary),
                f"--dataset={self.args.dataset}",
                f"--model={model}",
                "--device=cuda",
                "--nthread_per_process=2",
                "--bs=128",
                *common,
            ]
            result["nsys_command"] = shlex.join(command)
            print("NSYS", result["nsys_command"], flush=True)
        return result

    def checkpoint(self, model):
        directory = self.output / f"ckpt_{model}"
        common = [
            "--nthread_per_process=2",
            "--bs=64",
            "--train_limit=1024",
            "--test_limit=256",
            "--seed=42",
        ]
        continuous = self.run(
            f"checkpoint_{model}_continuous",
            model,
            [*common, "--num_epoch=2", f"--checkpoint_dir={directory / 'cont'}"],
        )
        self.run(
            f"checkpoint_{model}_epoch1",
            model,
            [*common, "--num_epoch=1", f"--checkpoint_dir={directory / 'ep1'}"],
        )
        resumed = self.run(
            f"checkpoint_{model}_resumed",
            model,
            [
                *common,
                "--num_epoch=2",
                f"--resume={directory / 'ep1'}",
                f"--checkpoint_dir={directory / 'resumed'}",
            ],
        )
        left, right = epoch_metrics(continuous)[2], epoch_metrics(resumed)[2]
        metrics = {
            name: {
                "continuous": left[name],
                "resumed": right[name],
                "abs_diff": abs(left[name] - right[name]),
            }
            for name in ("train_loss", "test_loss", "test_accuracy")
        }
        paths = (
            "metadata.json",
            "trainer_state.json",
            "rank_000000/model.ckpt",
            "rank_000000/optimizer.ckpt",
        )
        hashes = {}
        for path in paths:
            first = hashlib.sha256((directory / "cont" / path).read_bytes()).hexdigest()
            second = hashlib.sha256(
                (directory / "resumed" / path).read_bytes()
            ).hexdigest()
            hashes[path] = {
                "continuous": first,
                "resumed": second,
                "equal": first == second,
            }
        return {
            "epoch2_metrics": metrics,
            "sha256": hashes,
            "metric_tolerance": 1e-5,
            "schedule_note": "Both runs use the same epoch-0 learning rate, and epoch 1 runs with num_epoch=2.",
        }


def epoch_metrics(log):
    result = {}
    for line in log.splitlines():
        if "train_seconds=" not in line:
            continue
        fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
        if "epoch" not in fields:
            continue
        metrics = {
            key: float(value)
            for key, value in fields.items()
            if key
            in {"train_loss", "test_loss", "test_accuracy", "train_samples_per_second"}
        }
        if not all(math.isfinite(value) for value in metrics.values()):
            raise ValueError("non-finite epoch metric")
        result[int(fields["epoch"])] = metrics
    return result


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tests = (
        ["sharding", "grad", "speedup", "checkpoint"]
        if args.tests == ["all"]
        else args.tests
    )
    selected = set(tests)
    tests = [
        name
        for name in ("sharding", "grad", "speedup", "checkpoint")
        if name in selected
    ]
    targets = (["sharding"] if "sharding" in tests else []) + [
        f"{test}_{model}" if test != "checkpoint" else f"ckpt_{model}"
        for test in tests
        if test != "sharding"
        for model in args.models
    ]
    occupied = [
        str(args.output_dir / target)
        for target in targets
        if (args.output_dir / target).exists()
    ]
    if occupied:
        error = "Refusing to reuse existing result directories: " + ", ".join(occupied)
        print(error, file=sys.stderr)
        (args.output_dir / "ddp_verification_summary.json").write_text(
            json.dumps(
                {"passed": False, "error": error, "commands": [], "tests": {}}, indent=2
            )
            + "\n",
            encoding="utf-8",
        )
        return 2
    verifier = Verification(args)
    summary = {"tests": {}, "commands": verifier.commands, "passed": True}
    for test in tests:
        for model in ([None] if test == "sharding" else args.models):
            key = test if model is None else f"{test}_{model}"
            try:
                result = (
                    verifier.sharding()
                    if model is None
                    else getattr(verifier, test)(model)
                )
                passed = True
                if test == "grad" and result["global_max_abs_err"] > args.grad_tol:
                    passed = False
                if test == "speedup" and result["needs_nsys_attribution"]:
                    passed = False
                if test == "checkpoint":
                    passed = all(
                        item["abs_diff"] <= result["metric_tolerance"]
                        for item in result["epoch2_metrics"].values()
                    )
                summary["tests"][key] = {"passed": passed, "result": result}
                summary["passed"] &= passed
            except (
                AssertionError,
                OSError,
                RuntimeError,
                ValueError,
                KeyError,
                ImportError,
                json.JSONDecodeError,
            ) as error:
                summary["tests"][key] = {"passed": False, "error": str(error)}
                summary["passed"] = False
    path = args.output_dir / "ddp_verification_summary.json"
    path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"summary={path} passed={summary['passed']}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
