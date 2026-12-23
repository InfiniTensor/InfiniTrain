"""Build and run the complete FP32 CIFAR-10 acceptance pipeline."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def run(command, log=None):
    print("+", *(str(s) for s in command), flush=True)
    if log is None:
        subprocess.run(command, check=True)
    else:
        with log.open("w") as out:
            subprocess.run(command, stdout=out, check=True)


def main():
    scripts = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--single-gpu", action="store_true", help="run the CUDA pipeline on one GPU"
    )
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--output", type=Path, help="new directory for this run")
    parser.add_argument(
        "--train-epochs", type=int, choices=range(1, 21), metavar="1..20"
    )
    parser.add_argument(
        "--training-dir",
        type=Path,
        help="reuse full-data JSONL and checkpoint pairs and re-evaluate them",
    )
    parser.add_argument(
        "--font", type=Path, help="optional Chinese TrueType font for the PDF"
    )
    args = parser.parse_args()
    if args.binary is None:
        args.binary = Path("build") / args.device / "cifar10"
    gpu = args.device == "cuda"
    if args.single_gpu:
        if not gpu:
            parser.error("--single-gpu requires --device cuda")
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get(
            "CUDA_VISIBLE_DEVICES", "0"
        ).split(",")[0]
    shell = scripts.parent / ("gpu.sh" if gpu else "cpu.sh")
    if args.train_epochs is None:
        args.train_epochs = 20 if gpu else 1
    if args.output is None:
        parent = Path("build/runs")
        parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=f"cifar10-{args.device}-", dir=parent))
    else:
        out = args.output
        out.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {out.resolve()}", flush=True)
    run([shell, "build"], out / "build.log")
    run([shell, "data"], out / "dataset.log")
    ctest_filter = ["-E", r"^ContextParallelCUDA\."] if args.single_gpu else []
    run(
        [shell, "regression", "-j2" if gpu else "-j6", *ctest_filter], out / "ctest.log"
    )
    run(
        [
            sys.executable,
            scripts / "export_fixture.py",
            "--device",
            args.device,
            "--binary",
            args.binary,
            "--full-weights",
            out / "initial",
            "--fixtures",
            out / "weights",
        ]
    )
    scope = ["--single-gpu"] if args.single_gpu else []
    run([shell, "verify", "--full", *scope, "--output", out / "validation.json"])
    if not args.single_gpu:
        run(
            [shell, "shards", "--batch=128", "--world=2", f"--indices={out / 'shards'}"]
        )

    recipes = [
        ("resnet18", "ResNet-18", "resnet18", True, 1, 0.80),
        ("mobilenetv2", "MobileNetV2", "mobilenetv2", True, 1, 0.70),
    ]
    if gpu:
        recipes.extend(
            [
                ("resnet18-noaug", "ResNet-18", "resnet18", False, 1, 0.75),
                ("mobilenetv2-noaug", "MobileNetV2", "mobilenetv2", False, 1, 0.65),
            ]
        )
        if not args.single_gpu:
            recipes.append(("resnet18-ddp", "ResNet-18 DDP", "resnet18", True, 2, None))
    plot_runs = []
    summaries = {}
    for key, title, model, augment, world, threshold in recipes:
        ckpt, log = out / f"{key}.ckpt", out / f"{key}.jsonl"
        config = [
            f"--model={model}",
            f"--augment={str(augment).lower()}",
            f"--world={world}",
            "--batch=128",
            "--epochs=20",
            f"--stop_after={391*args.train_epochs}",
        ]
        if args.training_dir:
            # A previous multi-rank run may have included NCCL diagnostics on stdout.
            with (args.training_dir / log.name).open() as src, log.open("w") as dst:
                for line in src:
                    if line.startswith("{"):
                        dst.write(line)
            shutil.copyfile(args.training_dir / ckpt.name, ckpt)
            # The trainer checks the saved optimizer, scheduler and sampler recipe.
            run([shell, "train", *config, f"--resume={ckpt}"])
        else:
            run([shell, "train", *config, f"--checkpoint={ckpt}"], log)
        rows = [
            json.loads(s) for s in log.read_text().splitlines() if s.startswith("{")
        ]
        steps = [r for r in rows if r["event"] == "step"]
        evals = [r for r in rows if r["event"] == "eval"]
        if (
            len(steps) != 391 * args.train_epochs
            or len(evals) != args.train_epochs
            or sum(r["samples"] for r in steps) != 50000 * args.train_epochs
            or any(
                r["step"] != i + 1 or not math.isfinite(r["loss"])
                for i, r in enumerate(steps)
            )
            or any(
                r["samples"] != 10000 or r["epoch"] != i + 1
                for i, r in enumerate(evals)
            )
        ):
            raise ValueError(f"Incomplete full-data training run for {title}")
        reload_log = out / f"{key}.reload.jsonl"
        run([shell, "eval", f"--model={model}", f"--resume={ckpt}"], reload_log)
        repeat = json.loads(reload_log.read_text())
        if any(
            repeat[k] != evals[-1][k] for k in ("epoch", "samples", "loss", "accuracy")
        ):
            raise ValueError(f"Reloaded evaluation differs for {title}")
        summaries[key] = {
            "epochs": args.train_epochs,
            "optimizer_steps": len(steps),
            "train_samples": sum(r["samples"] for r in steps),
            "eval": repeat,
            "checkpoint_reloaded": True,
            "augmentation": augment,
            "world": world,
            "accuracy_target": threshold,
            "accuracy_target_met": (
                repeat["accuracy"] >= threshold
                if threshold is not None and args.train_epochs == 20
                else None
            ),
        }
        if augment and world == 1:
            plot_runs.extend(["--run", f"{title}={log}"])

    timing = ["--warmup", "10", "--steps", "30"] if gpu else []
    if args.single_gpu:
        timing.extend(["--pair-batch", "0"])
    run([shell, "benchmark", *timing, "--output", out / "benchmark.json"])
    run(
        [
            sys.executable,
            scripts / "plot_training.py",
            *plot_runs,
            "--output",
            out / "training.png",
        ]
    )
    if gpu:
        import torch

        summary = dict(
            device=torch.cuda.get_device_name(),
            precision="FP32",
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            pytorch=str(torch.__version__),
            training=summaries,
        )
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    else:
        (out / "summary.json").write_text(
            json.dumps(
                {"device": "cpu", "precision": "FP32", "training": summaries}, indent=2
            )
            + "\n"
        )
    print(f"Completed: {out.resolve()}")


if __name__ == "__main__":
    main()
